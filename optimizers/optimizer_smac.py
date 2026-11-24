#!/usr/bin/env python3
"""SMAC (Sequential Model-Based Algorithm Configuration).

Hutter, Hoos & Leyton-Brown (2011), "Sequential Model-Based Optimization
for General Algorithm Configuration", con SMAC3 (la implementacion de
referencia de los mismos autores) en modo ask/tell. Solo propone
secuencias validas por construccion, comparando por VALOR de h: nada que
reparar ni descartar.

Como se logra con ConfigSpace: cada par de periodos ADYACENTES (t, t+1)
lleva clausulas ForbiddenAndConjunction(period_t=idA, period_t+1=idB)
para todo par con h(idB) < h(idA); basta con los pares adyacentes porque
"no decreciente" es transitiva. ConfigurationSpace muestrea por rechazo
respetando esas clausulas (diseno inicial, surrogate y busqueda de
vecinos), asi que smac.ask() nunca entrega una secuencia invalida.

run_smac() es el algoritmo puro: solo ve objective_fn(sequence) -> float
a MAXIMIZAR, y nunca evalua dos veces la misma secuencia (CachedEvaluator).
SMAC minimiza, asi que se le informa -value/1e6 como costo (escalado que
evita el underflow de epsilon en float64; ver commit 3d66772).

Uso:
    python3 optimizers/optimizer_smac.py --trials 20 --seed 0
"""
import sys
from pathlib import Path
from typing import Callable, Sequence

from ConfigSpace import Categorical, ConfigurationSpace, ForbiddenAndConjunction, ForbiddenEqualsClause
from smac import HyperparameterOptimizationFacade, Scenario
from smac.runhistory.dataclasses import TrialValue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp


def _build_configspace(eligible_ids: Sequence[str], values: "dict[str, object]", T: int, seed: int) -> ConfigurationSpace:
    configspace = ConfigurationSpace(seed=seed)
    for t in range(T):
        configspace.add(Categorical(f"period_{t}", list(eligible_ids)))

    for t in range(T - 1):
        for id_a in eligible_ids:
            for id_b in eligible_ids:
                if values[id_b] < values[id_a]:
                    configspace.add(
                        ForbiddenAndConjunction(
                            ForbiddenEqualsClause(configspace[f"period_{t}"], id_a),
                            ForbiddenEqualsClause(configspace[f"period_{t + 1}"], id_b),
                        )
                    )
    return configspace


def run_smac(
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    trials: int,
    seed: int,
    output_directory,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Corre `trials` rondas ask/tell de SMAC sobre el configspace con
    forbidden clauses. Devuelve (secuencias_evaluadas_en_orden, valores,
    best_sequence, best_value)."""
    configspace = _build_configspace(eligible_ids, values, T, seed)
    scenario = Scenario(configspace, output_directory=output_directory, deterministic=True, n_trials=trials, seed=seed)
    smac = HyperparameterOptimizationFacade(scenario, target_function=None, overwrite=True)

    evaluator = cp.CachedEvaluator(objective_fn)

    for _ in range(trials):
        info = smac.ask()
        sequence = tuple(info.config[f"period_{t}"] for t in range(T))
        value = float(evaluator.evaluate(sequence))
        smac.tell(info, TrialValue(cost=-value / 1_000_000, time=0.0))

    evaluated = evaluator.evaluated()
    objective_values = [evaluator.cache[s] for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


def main() -> int:
    args = cp.cli_parser("SMAC (solo secuencias validas) sobre la secuencia de capacidad.").parse_args()

    with cp.RealRun("smac", args, title="SMAC") as run:
        evaluated, _objective_values, best_sequence, best_npv = run_smac(
            eligible_ids=run.eligible_ids,
            values=run.values,
            T=run.T,
            objective_fn=run.objective_fn,
            trials=args.trials,
            seed=args.seed,
            output_directory=cp.PROJECT_DIR / "smac3_output",
        )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
