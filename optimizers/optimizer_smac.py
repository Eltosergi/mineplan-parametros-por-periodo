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

DISENO INICIAL
--------------
SMAC3 no puede armarlo solo en este espacio. Su SobolInitialDesign genera N
puntos y DESCARTA los que violan una forbidden clause, sin reponerlos
(smac/utils/configspace.py::transform_continuous_designs). Con 220 clausulas
y solo el 1,86% del espacio valido, pedir 5 deja 0 en el 91% de las corridas
-- medido sobre 200 semillas, y el log lo dice en cada corrida:

    WARNING: No initial configurations were sampled.

Sin diseno inicial SMAC saca UNA configuracion al azar y entrena el random
forest con n=1; con retrain_after=8 (el default del facade) los trials 2..9,
el 40% del presupuesto, salen de ese modelo de un punto.

Por eso el diseno inicial se le pasa hecho, con las secuencias de
cp.initial_design(), que es ademas el MISMO que usan bo_gp y combo. No basta
con muestrear uniforme el conjunto valido: hay 1001 secuencias validas que
empiezan en ID1 y solo 1 que empieza en ID11, asi que el muestreo uniforme
pone el periodo 0 en ID1 un 33% de las veces y nunca en ID10 ni ID11 (medido:
0 de 1500). cp.initial_design() estratifica por el ID del primer periodo y
cubre los 11 pareja.

CANDIDATAS DE LA ADQUISICION
----------------------------
El default del facade son 10.000, que sobre este configspace se muestrean por
rechazo: 15 s por reajuste, para elegir entre 3003 secuencias validas en
total. CHALLENGERS las baja a unas pocas cientos.

run_smac() es el algoritmo puro: solo ve objective_fn(sequence) -> float
a MAXIMIZAR, y nunca evalua dos veces la misma secuencia (CachedEvaluator).
SMAC minimiza, asi que se le informa -value/1e6 como costo (escalado que
evita el underflow de epsilon en float64; ver commit 3d66772).

Uso:
    python3 optimizers/optimizer_smac.py --trials 20 --seed 0
"""
import random
import sys
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from ConfigSpace import (
    Categorical, Configuration, ConfigurationSpace, ForbiddenAndConjunction,
    ForbiddenEqualsClause,
)
from smac import HyperparameterOptimizationFacade, Scenario
from smac.initial_design.random_design import RandomInitialDesign
from smac.runhistory.dataclasses import TrialValue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp

#: Candidatas que muestrea el maximizador de la adquisicion. El default del
#: facade (10.000) cuesta 15 s por reajuste con muestreo por rechazo, para un
#: espacio de solo 3003 secuencias validas.
CHALLENGERS = 300

#: Tope de rondas ask/tell por cada secuencia distinta pedida. Evita girar sin
#: fin si SMAC se estanca reproponiendo lo mismo.
ROUNDS_PER_TRIAL_CAP = 50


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
    n0: int = 5,
    initial_sequences: "Sequence[Sequence[str]] | None" = None,
    challengers: int = CHALLENGERS,
    max_rounds: "int | None" = None,
    output_directory=None,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Corre `trials` rondas ask/tell de SMAC sobre el configspace con
    forbidden clauses. Devuelve (secuencias_evaluadas_en_orden, valores,
    best_sequence, best_value).

    `initial_sequences` son las secuencias del diseno inicial. Pasarle las de
    cp.initial_design() pone a SMAC a partir de los MISMOS puntos que BO-GP y
    COMBO (ver DISENO INICIAL en el docstring del modulo). Si no se pasan, se
    cae a RandomInitialDesign, que al menos entrega algo.

    Se siembran numpy y random ademas del seed propio de SMAC para garantizar
    reproducibilidad: algunas versiones de SMAC3 usan np.random internamente
    sin respetar el seed del Scenario (bug conocido en la rama 2.x)."""
    random.seed(seed)
    np.random.seed(seed)

    configspace = _build_configspace(eligible_ids, values, T, seed)
    evaluator = cp.CachedEvaluator(objective_fn)

    # Directorio temporal unico por corrida: evita que el estado en disco de
    # una corrida anterior contamine la siguiente incluso con overwrite=True.
    with tempfile.TemporaryDirectory() as tmp_dir:
        scenario = Scenario(configspace, output_directory=tmp_dir, deterministic=True, n_trials=trials, seed=seed)

        if initial_sequences:
            # n_configs=0 y las secuencias como additional_configs: el diseno
            # inicial queda exactamente en los puntos que se le pasan.
            diseno = RandomInitialDesign(
                scenario=scenario, n_configs=0,
                additional_configs=[
                    Configuration(configspace,
                                  values={f"period_{t}": s[t] for t in range(T)})
                    for s in initial_sequences
                ],
            )
        else:
            diseno = RandomInitialDesign(scenario=scenario, n_configs=n0)

        smac = HyperparameterOptimizationFacade(
            scenario, target_function=None, overwrite=True,
            initial_design=diseno,
            acquisition_maximizer=HyperparameterOptimizationFacade.get_acquisition_maximizer(
                scenario, challengers=challengers),
        )

        # El presupuesto cuenta secuencias DISTINTAS, no rondas ask/tell, igual
        # que en bo_gp, combo y tpe: si SMAC repropone algo ya evaluado la
        # cache lo sirve sin gastar una corrida real, y contar rondas le daria
        # menos evaluaciones que al resto.
        if max_rounds is None:
            max_rounds = trials * ROUNDS_PER_TRIAL_CAP
        rondas = 0
        while evaluator.n_real_evaluations < trials and rondas < max_rounds:
            rondas += 1
            info = smac.ask()
            sequence = tuple(info.config[f"period_{t}"] for t in range(T))
            value = float(evaluator.evaluate(sequence))
            smac.tell(info, TrialValue(cost=-value / 1_000_000, time=0.0))

    evaluated = evaluator.evaluated()
    objective_values = [evaluator.cache[s] for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


def main() -> int:
    parser = cp.cli_parser("SMAC (solo secuencias validas) sobre la secuencia de capacidad.")
    parser.add_argument("--n0", type=int, default=5,
                        help="Tamano del diseno inicial, el mismo que usan bo_gp y combo "
                             "(default: %(default)s).")
    parser.add_argument("--challengers", type=int, default=CHALLENGERS,
                        help="Candidatas que muestrea el maximizador de la adquisicion "
                             "(default: %(default)s).")
    args = parser.parse_args()

    if args.n0 > args.trials:
        print(f"Error: --n0 ({args.n0}) no puede ser mayor que --trials ({args.trials})",
              file=sys.stderr)
        return 1

    with cp.RealRun("smac", args, title="SMAC") as run:
        evaluated, _objective_values, best_sequence, best_npv = run_smac(
            eligible_ids=run.eligible_ids,
            values=run.values,
            T=run.T,
            objective_fn=run.objective_fn,
            trials=args.trials,
            seed=args.seed,
            n0=args.n0,
            # El MISMO diseno inicial que bo_gp y combo: sin esto, parte de la
            # diferencia entre los tres es el punto de partida, no el algoritmo.
            initial_sequences=cp.initial_design(run.valid_sequences(), args.n0, args.seed),
            challengers=args.challengers,
        )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
