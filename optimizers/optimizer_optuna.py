#!/usr/bin/env python3
"""Driver unificado sobre Optuna: el metodo de busqueda es el SAMPLER.

Un solo bucle ask/tell sirve a todos. Lo unico que cambia entre metodos es
que sampler se construye y con que codificacion se le presenta la secuencia
de capacidad (ver optimizers/space_encoding.py). El objetivo que ve el algoritmo
es siempre objective_fn(sequence) -> float a MAXIMIZAR, con CachedEvaluator
para no evaluar dos veces la misma secuencia.

    --sampler   clase            codificacion
    random      RandomSampler    index          muestreo uniforme
    tpe         TPESampler       conditional    Bergstra et al. (2011)
    gp          GPSampler        flat           nativo de Optuna, necesita torch
    smac        SMACSampler      flat           SMAC3, via OptunaHub

Las decisiones de diseno y las mediciones que las respaldan estan en
docs/optuna_driver.md: por que cada sampler usa la codificacion que usa,
por que al sampler se le informa el valor dividido por TELL_SCALE, por que
--trials cuenta secuencias distintas y no rondas, como se fija la version
del SMACSampler de OptunaHub, y por que no esta BruteForceSampler.

Uso:
    python3 optimizers/optimizer_optuna.py --sampler smac --trials 20 --seed 0
    python3 optimizers/optimizer_optuna.py --sampler tpe  --trials 50 --scenarios 50
"""
import hashlib
import importlib.util
import inspect
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp
import space_encoding as enc

optuna.logging.set_verbosity(optuna.logging.WARNING)

# SMAC3 loguea a INFO cada incumbente y cada diseno inicial. En una tanda de
# cientos de evaluaciones eso entierra la salida del optimizador en el log,
# que es lo unico que queda para leer la corrida despues. Se baja a WARNING:
# los errores siguen pasando.
logging.getLogger("smac").setLevel(logging.WARNING)

#: Tope de rondas ask/tell por cada secuencia distinta pedida, cuando no se
#: pasa --max-rounds. Ver "El presupuesto" en docs/optuna_driver.md.
ROUNDS_PER_TRIAL_CAP = 50

#: Divisor del valor que se le informa al sampler. Sin esto SMAC se cae segun
#: la semilla. Ver "La escala del valor..." en docs/optuna_driver.md.
TELL_SCALE = 1e6

#: Paquete de OptunaHub que trae el wrapper de SMAC3 sobre Optuna.
SMAC_HUB_PACKAGE = "samplers/smac_sampler"


# ============================================================================
# SMACSampler, que no viene en optuna ni en optuna-integration.
# ============================================================================

def load_smac_sampler_class(optunahub_ref: str = "main"):
    """Carga SMACSampler de OptunaHub y devuelve (clase, sha256 del codigo).

    El sha256 va a los metadatos de la corrida: el registro apunta por
    defecto a la rama "main", que puede cambiar entre corridas."""
    try:
        import optunahub
    except ImportError as error:
        raise RuntimeError(
            "Falta optunahub, que es de donde sale el SMACSampler de Optuna.\n"
            "  pip install optunahub"
        ) from error

    try:
        module = optunahub.load_module(SMAC_HUB_PACKAGE, ref=optunahub_ref)
    except Exception as error:
        raise RuntimeError(
            f"No se pudo cargar '{SMAC_HUB_PACKAGE}' de OptunaHub (ref={optunahub_ref!r}): {error}\n"
            "La PRIMERA carga necesita red; despues queda en ~/.cache/optunahub."
        ) from error

    sampler_class = module.SMACSampler
    try:
        digest = hashlib.sha256(Path(inspect.getfile(sampler_class)).read_bytes()).hexdigest()
    except Exception:
        digest = None
    return sampler_class, digest


# ============================================================================
# Registro de samplers: nombre -> (titulo, codificacion, constructor).
# ============================================================================

@dataclass(frozen=True)
class SamplerContext:
    """Todo lo que puede necesitar el constructor de un sampler."""
    seed: int
    trials: int
    n0: int
    encoding: "enc.Encoding"
    output_directory: Path
    optunahub_ref: str


@dataclass(frozen=True)
class SamplerSpec:
    title: str
    encoding: str                                   # uno de enc.NAMES
    build: Callable[[SamplerContext], "optuna.samplers.BaseSampler"]


def _build_random(ctx: SamplerContext):
    return optuna.samplers.RandomSampler(seed=ctx.seed)


def _build_tpe(ctx: SamplerContext):
    return optuna.samplers.TPESampler(seed=ctx.seed)


def _build_gp(ctx: SamplerContext):
    # La dependencia se comprueba ANTES de arrancar: GPSampler construye sin
    # torch y recien lo importa al ajustar el GP, o sea despues de n0
    # corridas reales de mineplan. Ver docs/optuna_driver.md.
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "El GPSampler de Optuna necesita PyTorch, que no esta instalado.\n"
            "  pip install torch\n"
            "Si no quieres esa dependencia, optimizers/optimizer_bo_gp.py hace BO con\n"
            "proceso gaussiano sobre scikit-learn, sin torch."
        )
    return optuna.samplers.GPSampler(
        seed=ctx.seed,
        n_startup_trials=ctx.n0,          # mismo papel que --n0 en bo_gp
        deterministic_objective=True,     # mineplan es determinista a escenarios fijos
    )


def _build_smac(ctx: SamplerContext):
    sampler_class, _digest = load_smac_sampler_class(ctx.optunahub_ref)
    # n_trials dimensiona el diseno inicial de SMAC (init_design_max_ratio lo
    # acota a 25% de n_trials), asi que se le pasa el presupuesto de corridas
    # REALES, no el tope de rondas ask/tell.
    return sampler_class(
        ctx.encoding.search_space(),
        n_trials=ctx.trials,
        seed=ctx.seed,
        output_directory=str(ctx.output_directory),
    )


SAMPLERS: "dict[str, SamplerSpec]" = {
    "random": SamplerSpec("Random/Optuna", "index",       _build_random),
    "tpe":    SamplerSpec("TPE/Optuna",    "conditional", _build_tpe),
    "gp":     SamplerSpec("GP/Optuna",     "flat",        _build_gp),
    "smac":   SamplerSpec("SMAC3/Optuna",  "flat",        _build_smac),
}


# ============================================================================
# El bucle, uno solo para todos.
# ============================================================================

def run_optuna(
    sampler_name: str,
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    trials: int,
    seed: int,
    n0: int = 5,
    max_rounds: "int | None" = None,
    tell_scale: float = TELL_SCALE,
    output_directory: "Path | None" = None,
    optunahub_ref: str = "main",
    sampler: "optuna.samplers.BaseSampler | None" = None,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Corre rondas ask/tell del sampler pedido hasta evaluar `trials`
    secuencias DISTINTAS (o agotar `max_rounds`).

    Algoritmo puro: solo ve objective_fn(sequence) -> float a MAXIMIZAR.
    `sampler` permite inyectar uno ya construido (lo usan las pruebas).
    `tell_scale` divide el valor que se le informa al sampler, no el que se
    guarda ni el que se devuelve.

    Devuelve (secuencias_evaluadas_en_orden, valores, best_sequence,
    best_value)."""
    if sampler_name not in SAMPLERS:
        raise ValueError(
            f"Sampler desconocido {sampler_name!r}. Opciones: {', '.join(SAMPLERS)}"
        )
    spec = SAMPLERS[sampler_name]
    encoding = enc.build_encoding(spec.encoding, eligible_ids, values, h_base_value, T)

    if sampler is None:
        sampler = spec.build(SamplerContext(
            seed=seed, trials=trials, n0=n0, encoding=encoding,
            output_directory=output_directory or (cp.PROJECT_DIR / "smac3_output"),
            optunahub_ref=optunahub_ref,
        ))

    study = optuna.create_study(direction="maximize", sampler=sampler)
    evaluator = cp.CachedEvaluator(objective_fn)
    if max_rounds is None:
        max_rounds = trials * ROUNDS_PER_TRIAL_CAP

    rounds = 0
    while evaluator.n_real_evaluations < trials and rounds < max_rounds:
        rounds += 1
        trial = study.ask()
        sequence = encoding.suggest(trial)

        # La secuencia REALMENTE evaluada, que con la codificacion flat no es
        # la propuesta: los parametros del trial se dejan tal como los propuso
        # el sampler, porque su modelo depende de eso.
        trial.set_user_attr("sequence", list(sequence))

        value = float(evaluator.evaluate(sequence))
        # Al sampler se le informa el valor escalado; el que se guarda en la
        # cache (y el que se compara mas abajo) es el NPV real.
        study.tell(trial, value / tell_scale)

    evaluated = evaluator.evaluated()
    if not evaluated:
        raise RuntimeError(
            f"{spec.title} no completo ninguna evaluacion en {rounds} rondas ask/tell."
        )
    objective_values = [evaluator.cache[s] for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


# ============================================================================
# CLI.
# ============================================================================

def build_parser():
    parser = cp.cli_parser("Optimizadores sobre Optuna (el metodo es el sampler).")
    parser.add_argument(
        "--sampler", required=True, choices=sorted(SAMPLERS),
        help="Sampler de Optuna que hace de metodo de busqueda.",
    )
    parser.add_argument(
        "--n0", type=int, default=5,
        help="Diseno inicial aleatorio antes de ajustar el modelo (solo --sampler gp; default: %(default)s).",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=None,
        help=f"Tope de rondas ask/tell (default: --trials x {ROUNDS_PER_TRIAL_CAP}).",
    )
    parser.add_argument(
        "--tell-scale", type=float, default=TELL_SCALE,
        help="Divisor del valor que se le informa al sampler, para que la aritmetica "
             "interna de SMAC no se pierda en float64 (default: %(default)s). No afecta "
             "el NPV que se reporta ni el del CSV.",
    )
    parser.add_argument(
        "--optunahub-ref", type=str, default="main",
        help="Rama o commit del registro de OptunaHub para SMACSampler (default: %(default)s).",
    )
    parser.add_argument(
        "--name", type=str, default=None,
        help="Nombre para los CSV/metadatos (default: el del sampler).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    spec = SAMPLERS[args.sampler]
    name = args.name or args.sampler
    max_rounds = args.max_rounds if args.max_rounds is not None else args.trials * ROUNDS_PER_TRIAL_CAP

    # El sha256 del SMACSampler se resuelve ANTES de abrir la corrida: si
    # OptunaHub no esta disponible, mejor fallar sin haber tocado
    # configuration.txt ni escrito un CSV a medias.
    smac_digest = None
    if args.sampler == "smac":
        _cls, smac_digest = load_smac_sampler_class(args.optunahub_ref)

    with cp.RealRun(name, args, title=spec.title) as run:
        run.extra["sampler"] = args.sampler
        run.extra["encoding"] = spec.encoding
        run.extra["max_rounds"] = max_rounds
        run.extra["tell_scale"] = args.tell_scale
        if smac_digest:
            run.extra["smac_sampler_sha256"] = smac_digest
            run.extra["optunahub_package"] = SMAC_HUB_PACKAGE

        evaluated, _objective_values, best_sequence, best_npv = run_optuna(
            sampler_name=args.sampler,
            eligible_ids=run.eligible_ids,
            values=run.values,
            h_base_value=run.h_base_value,
            T=run.T,
            objective_fn=run.objective_fn,
            trials=args.trials,
            seed=args.seed,
            n0=args.n0,
            max_rounds=max_rounds,
            tell_scale=args.tell_scale,
            output_directory=cp.PROJECT_DIR / "smac3_output",
            optunahub_ref=args.optunahub_ref,
        )

        if len(evaluated) < args.trials:
            print(
                f"Advertencia: se pidieron {args.trials} secuencias distintas pero "
                f"{spec.title} solo alcanzo {len(evaluated)} dentro del tope de "
                f"{max_rounds} rondas ask/tell.",
                file=sys.stderr,
            )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
