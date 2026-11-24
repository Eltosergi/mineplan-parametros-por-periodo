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


def run_tpe(
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    trials: int,
    seed: int,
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
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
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
    args = cp.cli_parser("TPE/Optuna (solo secuencias validas) sobre la secuencia de capacidad.").parse_args()

    with cp.RealRun("tpe", args, title="TPE") as run:
        evaluated, _objective_values, best_sequence, best_npv = run_tpe(
            eligible_ids=run.eligible_ids,
            values=run.values,
            h_base_value=run.h_base_value,
            T=run.T,
            objective_fn=run.objective_fn,
            trials=args.trials,
            seed=args.seed,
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
