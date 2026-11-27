#!/usr/bin/env python3
"""Grid Search (rejilla factorial), la version de libro.

El metodo mas antiguo y simple de los siete: se fija una RESOLUCION de
`k` niveles por dimension, se arma el producto cartesiano completo de
esos niveles sobre los T periodos, y se evalua. Nada mas. No hay azar
(no usa --seed), no hay modelo sustituto, y sobre todo no hay
adaptacion: el plan completo de evaluaciones queda determinado ANTES de
la primera corrida de mineplan, y ningun resultado cambia cual es la
siguiente secuencia a probar. Es la linea base determinista, en
contraste con `random_search`, que es la linea base estocastica.

Niveles: los `k` IDs equiespaciados del pool ordenado por h, siempre
incluyendo el extremo inferior (pool[0]) y el superior (pool[-1]). Esa
es la rejilla de libro sobre una dimension ordinal: k puntos repartidos
parejo a lo largo del rango, extremos incluidos. Con k = len(pool) la
rejilla es el espacio entero.

Restriccion: se enumera el producto cartesiano COMPLETO y se descartan
las secuencias que violan la monotonia de h. Se filtra, no se repara
(MCS repara porque su arbol de cajas no sabe de la restriccion; una
rejilla si puede simplemente no visitar los puntos infactibles). Si los
k niveles tienen h DISTINTOS, las que sobreviven son las no
decrecientes en indice: C(k+T-1, T) de las k^T. Con h empatados hay
mas, porque entre dos IDs de igual h la secuencia puede ir y volver
sin violar la monotonia; por eso el tamano se cuenta enumerando
(grid_size) y no con la formula, que daria de menos.

Sobre el presupuesto: una rejilla no se ajusta a un `--trials`
cualquiera, porque su tamano solo toma los valores que da la formula de
arriba y nada entremedio. El default elige la rejilla MAS FINA que cabe
en `--trials`, y si sobra presupuesto, sobra: esa rigidez es una
propiedad real del metodo, no un defecto de esta implementacion, y
taparla refinando de a poco lo convertiria en otro algoritmo (una
busqueda multiresolucion, que ya no es Grid Search). Caso real (9 IDs,
T=5) con --trials 50: k=3 da C(7,5)=21 y k=4 da C(8,5)=56, asi que
corre con k=3 y deja 29 corridas sin usar. Se avisa por stderr.

`--levels` permite fijar k a mano; es el parametro propio del metodo.

run_gridsearch() es el algoritmo puro (solo ve objective_fn(sequence)
-> float a MAXIMIZAR), probable con funciones sinteticas sin correr
mineplan.

Uso:
    python3 optimizers/optimizer_gridsearch.py --trials 50
    python3 optimizers/optimizer_gridsearch.py --levels 4
"""
import sys
from itertools import product
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp


def pool_by_h(pool: Sequence[str], values: "dict[str, object]") -> "list[str]":
    """El pool reordenado de menor a mayor h, que es el orden que
    grid_levels() necesita. cp.eligible_pool() devuelve orden canonico (por
    nombre del ID como texto), y ahi "ID10" e "ID11" caen entre "ID1" e
    "ID2": tomar posiciones equiespaciadas sobre ese orden daria niveles que
    no estan repartidos en capacidad y que dejan fuera los h mas altos
    (k=4 daba ID1,ID2,ID6,ID9 en vez de ID1,ID4,ID8,ID11). El desempate por
    nombre mantiene el resultado estable con h empatados.
    """
    return sorted(pool, key=lambda id_: (values[id_], id_))


def grid_levels(pool: Sequence[str], k: int) -> "list[str]":
    """Los `k` niveles de la rejilla: IDs equiespaciados de `pool`, con los
    dos extremos siempre dentro. k=1 devuelve solo el extremo inferior, que
    es el analogo de una rejilla de un punto.

    `pool` TIENE que venir ordenado de menor a mayor h: pasalo por
    pool_by_h(). El orden que devuelve cp.eligible_pool() no sirve."""
    m = len(pool)
    if not 1 <= k <= m:
        raise ValueError(f"k debe estar entre 1 y {m} (pool de {m} IDs), no {k}")
    if k == 1:
        return [pool[0]]
    # Posiciones 0 .. m-1 repartidas parejo, redondeando al entero mas cercano.
    indices = sorted({round(i * (m - 1) / (k - 1)) for i in range(k)})
    return [pool[i] for i in indices]


def grid_points(levels: Sequence[str], values: "dict[str, object]", h_base_value, T: int) -> "list[tuple[str, ...]]":
    """Producto cartesiano completo de `levels` sobre T periodos, filtrado
    a las secuencias validas. Se escribe como el producto entero y no como
    combinations_with_replacement (que daria lo mismo mas rapido) porque el
    producto ES la definicion de la rejilla; el filtro es la restriccion
    del problema, y conviene que se vean como dos cosas separadas.

    El producto es k^T: con el caso real (k<=9, T=5) son a lo sumo 59.049
    tuplas en memoria, microsegundos y sin una sola corrida de mineplan."""
    return [
        candidate
        for candidate in product(levels, repeat=T)
        if cp.is_valid_sequence(candidate, values, h_base_value)
    ]


def grid_size(pool: Sequence[str], values: "dict[str, object]", h_base_value, T: int, k: int) -> int:
    """Cuantos puntos VALIDOS tiene la rejilla de k niveles. Se cuenta
    enumerando y no con C(k+T-1, T): esa formula solo vale si los k
    niveles tienen h distintos, y con empates la rejilla es mas grande
    (entre dos IDs de igual h se puede ir y volver sin romper la
    monotonia). Usar la formula ahi haria elegir un k que no entra en el
    presupuesto."""
    return len(grid_points(grid_levels(pool_by_h(pool, values), k), values, h_base_value, T))


def finest_k_within_budget(
    pool: Sequence[str], values: "dict[str, object]", h_base_value, T: int, budget: int
) -> int:
    """La rejilla mas fina que cabe entera en `budget` evaluaciones: el
    mayor k <= len(pool) cuya rejilla no pasa el presupuesto. Nunca menos
    de 1, aunque el presupuesto no alcance ni para la rejilla trivial.

    Se corta en el primer k que no entra: la rejilla crece monotonamente
    con k (agregar un nivel solo agrega puntos), asi que no hay ninguno
    mas fino que vuelva a caber."""
    best = 1
    for k in range(1, len(pool) + 1):
        if grid_size(pool, values, h_base_value, T, k) <= budget:
            best = k
        else:
            break
    return best


def run_gridsearch(
    pool: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    k: int,
    budget: "int | None" = None,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Evalua la rejilla de `k` niveles sobre T periodos, en orden
    lexicografico del producto cartesiano, y devuelve
    (secuencias_evaluadas, valores, best_sequence, best_value).

    `budget` corta la rejilla si se queda sin corridas (solo pasa con un
    --levels forzado a mano: el default ya elige un k que entra)."""
    levels = grid_levels(pool, k)
    points = grid_points(levels, values, h_base_value, T)
    if budget is not None:
        points = points[:budget]
    if not points:
        raise ValueError("la rejilla quedo vacia: revisa --levels y el presupuesto")

    # El producto cartesiano no repite tuplas, asi que aqui no hay nada que
    # cachear; se usa CachedEvaluator igual para contar y acumular como los
    # demas optimizadores.
    evaluator = cp.CachedEvaluator(objective_fn)
    for sequence in points:
        evaluator.evaluate(sequence)

    evaluated = evaluator.evaluated()
    objective_values = [float(evaluator.cache[s]) for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


def main() -> int:
    parser = cp.cli_parser(
        "Grid Search (rejilla factorial) sobre la secuencia de capacidad.",
        trials_default=50,
    )
    parser.add_argument(
        "--levels", type=int, default=None,
        help="Niveles por periodo (resolucion de la rejilla). Por defecto, la "
             "rejilla mas fina que cabe entera en --trials.",
    )
    args = parser.parse_args()  # --seed no se usa: Grid Search es determinista.

    with cp.RealRun("gridsearch", args, title="Grid Search") as run:
        m = len(run.pool)
        if args.levels is not None:
            k = args.levels
            if not 1 <= k <= m:
                print(f"Error: --levels {k} fuera de rango (1..{m} IDs elegibles).", file=sys.stderr)
                return 1
        else:
            k = finest_k_within_budget(run.pool, run.values, run.h_base_value, run.T, args.trials)

        levels = grid_levels(pool_by_h(run.pool, run.values), k)
        total = grid_size(run.pool, run.values, run.h_base_value, run.T, k)
        print(f"Rejilla: {k} niveles por periodo {levels} -> {k}^{run.T} = {k ** run.T} "
              f"puntos, {total} validos")

        if total > args.trials:
            print(
                f"Advertencia: la rejilla de {k} niveles tiene {total} puntos validos "
                f"pero el presupuesto es {args.trials}: se evaluan los primeros "
                f"{args.trials} y la rejilla queda INCOMPLETA (deja de ser factorial).",
                file=sys.stderr,
            )
        elif total < args.trials:
            siguiente = (grid_size(run.pool, run.values, run.h_base_value, run.T, k + 1)
                         if k < m else None)
            detalle = (f"la siguiente ({k + 1} niveles) necesita {siguiente}"
                       if siguiente is not None else "ya se usa el pool completo")
            print(
                f"Aviso: la rejilla de {k} niveles usa {total} de las {args.trials} "
                f"corridas pedidas ({args.trials - total} sin usar): {detalle}. "
                f"Una rejilla solo toma los tamanos C(k+T-1, T); ajustarla al "
                f"presupuesto exacto seria otro algoritmo.",
                file=sys.stderr,
            )

        evaluated, _objective_values, best_sequence, best_npv = run_gridsearch(
            pool=run.pool,
            values=run.values,
            h_base_value=run.h_base_value,
            T=run.T,
            objective_fn=run.objective_fn,
            k=k,
            budget=args.trials,
        )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(main())
