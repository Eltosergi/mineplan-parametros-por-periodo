#!/usr/bin/env python3
"""TPE / Bayesian Optimization via Optuna.

Bergstra, Bardenet, Bengio & Kegl (2011), "Algorithms for Hyper-Parameter
Optimization", con el sampler TPE de Optuna (la implementacion de
referencia de los mismos autores) en modo ask/tell. Solo propone
secuencias validas por construccion, comparando por VALOR de h: nada que
reparar ni descartar.

Como se logra con Optuna: su espacio define-by-run exige que una misma
clave de parametro tenga siempre el mismo conjunto de opciones entre
trials ("CategoricalDistribution does not support dynamic value space").
Por eso el contexto (el ID elegido en el periodo anterior) se codifica en
el NOMBRE del parametro, f"period_{t}_after_{previous_id}": para una
clave concreta las opciones nunca cambian, y el dominio ofrecido ya esta
restringido a los IDs con h >= h del periodo anterior. Es el patron
documentado por Optuna para espacios condicionales.

DISENO INICIAL
--------------
Se le siembran las mismas secuencias que usan bo_gp, combo y smac
(cp.initial_design), con study.enqueue_trial(), y n_startup_trials se baja a
ese mismo n0.

Sin esto la comparacion con los otros tres estaba sesgada a favor de TPE por
dos motivos que se midieron sobre el experimento de 5 escenas x 10 semillas:

  - TPE gastaba 10 de 20 trials en arranque aleatorio (el default de
    TPESampler) contra 5 de los demas.
  - Ese arranque sorteaba del espacio condicional, cuyo sesgo hacia capacidad
    alta es de 22.000x, y los optimos de las cinco escenas estan justo en
    capacidad alta (indice medio 9,4-10,8 de 11). En el trial 5, con TPE
    todavia en puro azar, ya iba +272.582 sobre COMBO (p=0,0017): el 85% de
    su ventaja final existia antes de que su modelo decidiera nada.

run_tpe() es el algoritmo puro: solo ve objective_fn(sequence) -> float
a MAXIMIZAR, y nunca evalua dos veces la misma secuencia (CachedEvaluator).

Uso:
    python3 optimizers/optimizer_tpe.py --trials 20 --seed 0
"""
import sys
from pathlib import Path
from typing import Callable, Sequence

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp

optuna.logging.set_verbosity(optuna.logging.WARNING)

#: Tope de rondas ask/tell por cada secuencia distinta pedida. TPE repropone
#: secuencias ya evaluadas (que la cache sirve sin gastar mineplan), asi que
#: hacen falta mas rondas que evaluaciones; el tope evita girar para siempre
#: si el sampler se estanca.
ROUNDS_PER_TRIAL_CAP = 50


def params_condicionales(sequence: Sequence[str]) -> "dict[str, str]":
    """Los parametros de Optuna que corresponden a una secuencia, con los
    nombres de la codificacion condicional. Sirve para sembrar el diseno
    inicial con study.enqueue_trial()."""
    params = {"period_0": sequence[0]}
    for t in range(1, len(sequence)):
        params[f"period_{t}_after_{sequence[t - 1]}"] = sequence[t]
    return params


def run_tpe(
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    trials: int,
    seed: int,
    n0: int = 5,
    initial_sequences: "Sequence[Sequence[str]] | None" = None,
    max_rounds: "int | None" = None,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Corre rondas ask/tell de Optuna/TPE con un espacio condicional (cada
    periodo restringido por valor al ID del periodo anterior) hasta evaluar
    `trials` secuencias DISTINTAS.

    `trials` cuenta secuencias distintas, no rondas: TPE repropone seguido
    una secuencia ya evaluada, y esas las sirve la cache sin gastar una
    corrida real. Contar rondas haria que pedir 50 diera solo ~19
    evaluaciones reales, es decir un presupuesto menor que el de los otros
    optimizadores y una comparacion injusta.

    `max_rounds` acota el total de rondas por si el sampler se queda
    reproponiendo lo mismo (default: trials * ROUNDS_PER_TRIAL_CAP).

    Devuelve (secuencias_evaluadas_en_orden, valores, best_sequence,
    best_value)."""
    # n_startup_trials = n0, no el default 10: con 20 trials, arrancar con 10
    # al azar es gastar medio presupuesto, y el doble que los otros metodos.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=n0),
    )
    # El MISMO diseno inicial que bo_gp, combo y smac.
    for s in (initial_sequences or []):
        study.enqueue_trial(params_condicionales(s))

    evaluator = cp.CachedEvaluator(objective_fn)
    if max_rounds is None:
        max_rounds = trials * ROUNDS_PER_TRIAL_CAP

    rounds = 0
    while evaluator.n_real_evaluations < trials and rounds < max_rounds:
        rounds += 1
        trial = study.ask()

        sequence_list: list[str] = []
        h_min = h_base_value
        previous_id = None
        for t in range(T):
            options = [id_ for id_ in eligible_ids if values[id_] >= h_min]
            # El contexto (ID del periodo anterior) va DENTRO del nombre del
            # parametro: para una clave concreta las opciones nunca cambian
            # entre trials (ver docstring del modulo).
            name = "period_0" if t == 0 else f"period_{t}_after_{previous_id}"
            chosen = trial.suggest_categorical(name, options)
            sequence_list.append(chosen)
            h_min = values[chosen]
            previous_id = chosen
        sequence = tuple(sequence_list)

        value = float(evaluator.evaluate(sequence))
        study.tell(trial, value)

    evaluated = evaluator.evaluated()
    objective_values = [evaluator.cache[s] for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


def main() -> int:
    parser = cp.cli_parser("TPE/Optuna (solo secuencias validas) sobre la secuencia de capacidad.")
    parser.add_argument("--n0", type=int, default=5,
                        help="Diseno inicial, el mismo que usan bo_gp, combo y smac "
                             "(default: %(default)s).")
    args = parser.parse_args()

    if args.n0 > args.trials:
        print(f"Error: --n0 ({args.n0}) no puede ser mayor que --trials ({args.trials})",
              file=sys.stderr)
        return 1

    with cp.RealRun("tpe", args, title="TPE") as run:
        evaluated, _objective_values, best_sequence, best_npv = run_tpe(
            eligible_ids=run.eligible_ids,
            values=run.values,
            h_base_value=run.h_base_value,
            T=run.T,
            objective_fn=run.objective_fn,
            trials=args.trials,
            seed=args.seed,
            n0=args.n0,
            initial_sequences=cp.initial_design(run.valid_sequences(), args.n0, args.seed),
        )

        if len(evaluated) < args.trials:
            print(
                f"Advertencia: se pidieron {args.trials} secuencias distintas pero "
                f"TPE solo alcanzo {len(evaluated)} dentro del tope de "
                f"{args.trials * ROUNDS_PER_TRIAL_CAP} rondas ask/tell.",
                file=sys.stderr,
            )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
