#!/usr/bin/env python3
"""MCS (Multilevel Coordinate Search), adaptado a discreto.

Huyer & Neumaier (1999), "Global Optimization by Multilevel Coordinate
Search". El paper trabaja sobre cajas continuas con trisection e
interpolacion cuadratica; aqui el dominio ya es discreto (cada dimension
es un indice entero en [0, m-1] dentro del pool de IDs ordenado por h),
asi que se simplifica a bisection sobre el entero. La idea central del
paper se conserva: cada caja tiene un nivel por dimension, se divide la
caja con MENOR suma de niveles (la menos explorada, empate por mejor
valor) por su dimension de menor nivel.

MCS no garantiza propuestas no decrecientes, asi que cada propuesta se
repara antes de evaluar (maximo acumulado de indices: "si propone bajar,
se queda en lo que ya se tenia"). Como el pool viene ordenado por h,
indices no decrecientes equivalen a una secuencia valida por valor.

run_mcs() es el algoritmo puro (solo ve objective_fn(x_idx) -> costo a
minimizar), probable con funciones sinteticas sin correr mineplan.

Uso:
    python3 optimizers/optimizer_mcs.py --trials 50
"""
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp


@dataclass
class _Box:
    lower: list[int]
    upper: list[int]
    x_idx: list[int]
    levels: list[int]
    cost: float


def run_mcs(n: int, m: int, budget: int, objective_fn, cache: "dict | None" = None) -> "tuple[float, list[int], int]":
    """Busca el x_idx (vector de n enteros en [0, m-1]) que minimiza
    objective_fn, gastando a lo sumo `budget` evaluaciones NUEVAS (los
    puntos repetidos se resuelven con `cache` sin gastar presupuesto).

    Devuelve (best_cost, best_x_idx, evaluaciones_reales_usadas)."""
    if cache is None:
        cache = {}
    evaluations = 0

    def evaluate(x_idx: list[int]) -> float:
        nonlocal evaluations
        key = tuple(x_idx)
        if key in cache:
            return cache[key]
        cost = objective_fn(x_idx)
        cache[key] = cost
        evaluations += 1
        return cost

    lower0 = [0] * n
    upper0 = [m - 1] * n
    x0 = [(lo + hi) // 2 for lo, hi in zip(lower0, upper0)]
    cost0 = evaluate(x0)

    best_cost = cost0
    best_x = x0[:]

    boxes = [_Box(lower0, upper0, x0, [0] * n, cost0)]

    while evaluations < budget and boxes:
        boxes.sort(key=lambda b: (sum(b.levels), b.cost))
        box = boxes.pop(0)

        splittable = [i for i in range(n) if box.upper[i] > box.lower[i]]
        if not splittable:
            continue  # ya es un punto unico, no se puede seguir dividiendo
        dim = min(splittable, key=lambda i: box.levels[i])

        lo, hi = box.lower[dim], box.upper[dim]
        mid = (lo + hi) // 2

        for new_lo, new_hi in ((lo, mid), (mid + 1, hi)):
            if evaluations >= budget:
                break
            new_lower = box.lower[:]
            new_upper = box.upper[:]
            new_lower[dim], new_upper[dim] = new_lo, new_hi
            new_x = box.x_idx[:]
            new_x[dim] = (new_lo + new_hi) // 2
            new_levels = box.levels[:]
            new_levels[dim] += 1

            cost = evaluate(new_x)
            if cost < best_cost:
                best_cost = cost
                best_x = new_x[:]
            boxes.append(_Box(new_lower, new_upper, new_x, new_levels, cost))

    return best_cost, best_x, evaluations


def _repair_non_decreasing(x_idx: "list[int]", pool: "list[str]") -> list[str]:
    """Maximo acumulado de indices -> IDs. Valido por valor porque el pool
    esta ordenado por h."""
    ids = []
    maximum = 0
    for idx in x_idx:
        maximum = max(maximum, idx)
        ids.append(pool[maximum])
    return ids


class _BudgetReached(Exception):
    """Senal interna para cortar run_mcs cuando ya se gastaron las `--trials`
    corridas reales. MCS no tiene estado externo que limpiar, asi que
    interrumpirlo con una excepcion es seguro."""


#: Tope de iteraciones internas de MCS por cada corrida real pedida. La
#: reparacion a no-decreciente hace que muchos vectores de indices distintos
#: caigan en la misma secuencia; esas repeticiones ahora se resuelven con la
#: cache (sin gastar mineplan), pero hay que acotar el total para que la
#: busqueda no quede girando si el arbol de cajas deja de dar secuencias
#: nuevas.
_INTERNAL_ITERATIONS_PER_TRIAL = 200


def _cli_main() -> int:
    parser = cp.cli_parser("MCS (adaptado a discreto) sobre la secuencia de capacidad.", trials_default=50)
    args = parser.parse_args()  # --seed no se usa: MCS es determinista.

    with cp.RealRun("mcs", args, title="MCS") as run:
        pool = run.pool

        # Dedupe por la secuencia YA REPARADA, no por el vector de indices:
        # la reparacion (maximo acumulado) colapsa muchos indices distintos a
        # la misma secuencia, y antes cada uno gastaba una corrida real de
        # mineplan. Con esto, --trials cuenta secuencias DISTINTAS evaluadas,
        # igual que en TPE y SMAC.
        evaluator = cp.CachedEvaluator(run.objective_fn)

        def objective_fn(x_idx: "list[int]") -> float:
            sequence = tuple(_repair_non_decreasing(x_idx, pool))
            if sequence not in evaluator.cache and evaluator.n_real_evaluations >= args.trials:
                raise _BudgetReached
            # MCS minimiza; nosotros maximizamos NPV.
            return -float(evaluator.evaluate(sequence))

        try:
            run_mcs(run.T, len(pool), args.trials * _INTERNAL_ITERATIONS_PER_TRIAL, objective_fn)
        except _BudgetReached:
            pass

        evaluated = evaluator.evaluated()
        if not evaluated:
            print("MCS no alcanzo a evaluar ninguna secuencia.", file=sys.stderr)
            return 1
        values = [evaluator.cache[s] for s in evaluated]
        best_idx = max(range(len(values)), key=lambda i: values[i])

        # Si el arbol de cajas dejo de producir secuencias nuevas antes de
        # gastar el presupuesto, hay que decirlo: en una tanda desatendida,
        # si no, solo se notaria comparando numeros a mano.
        if len(evaluated) < args.trials:
            print(
                f"Advertencia: se pidieron {args.trials} corridas pero MCS solo "
                f"encontro {len(evaluated)} secuencias distintas (el arbol de "
                f"cajas se agoto o se alcanzo el tope interno de "
                f"{args.trials * _INTERNAL_ITERATIONS_PER_TRIAL} iteraciones).",
                file=sys.stderr,
            )

        run.report(evaluated[best_idx], values[best_idx], n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
