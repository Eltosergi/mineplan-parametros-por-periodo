"""Pruebas de optimizer_gridsearch.py con funciones objetivo sinteticas
(sin correr mineplan): que la rejilla sea realmente factorial y valida,
que los niveles queden equiespaciados con los extremos dentro, que k=m
cubra el espacio entero, que el default de k respete el presupuesto, y
que el metodo sea determinista (no usa semilla) e invariante a permutar
Ejemplo.csv.

Uso:
    pytest tests/test_gridsearch.py -v
"""
from itertools import product
from math import comb

import pytest

import capacity_problem as cp
from optimizer_gridsearch import (
    finest_k_within_budget,
    grid_levels,
    grid_points,
    grid_size,
    pool_by_h,
    run_gridsearch,
)

T = 3
H_COLUMN, BASE_ID = "h", "BASE"


def _small_table() -> "dict[str, dict[str, str]]":
    return {
        "BASE": {"h": "10"},
        "E1": {"h": "10"},
        "E2": {"h": "20"},
        "E3": {"h": "30"},
        "E4": {"h": "40"},
        "E5": {"h": "50"},
        "BAJO": {"h": "5"},
    }


def _small_table_permuted() -> "dict[str, dict[str, str]]":
    return dict(reversed(list(_small_table().items())))


def _table_without_ties() -> "dict[str, dict[str, str]]":
    """Como _small_table pero sin h repetidos. _small_table tiene BASE y E1
    empatados en h=10 a proposito, y ahi la rejilla NO vale C(k+T-1, T):
    entre dos IDs de igual h la secuencia puede ir y volver sin romper la
    monotonia, asi que hay mas puntos validos."""
    return {
        "BASE": {"h": "10"},
        "E2": {"h": "20"},
        "E3": {"h": "30"},
        "E4": {"h": "40"},
        "E5": {"h": "50"},
        "BAJO": {"h": "5"},
    }


def _setup(table):
    eligible_ids, values, h_base_value = cp.eligible_pool(table, H_COLUMN, BASE_ID)
    pool = sorted(eligible_ids, key=lambda id_: (values[id_], id_))
    return pool, values, h_base_value


def test_levels_equispaced_with_both_extremes():
    pool, _values, _h_base = _setup(_small_table())
    m = len(pool)

    for k in range(2, m + 1):
        levels = grid_levels(pool, k)
        assert len(levels) == k
        assert levels[0] == pool[0] and levels[-1] == pool[-1]
        # Subconjunto del pool, en el mismo orden (ascendente en h).
        indices = [pool.index(id_) for id_ in levels]
        assert indices == sorted(indices)
        # Equiespaciado: los huecos no difieren en mas de 1 por el redondeo.
        huecos = [b - a for a, b in zip(indices, indices[1:])]
        assert max(huecos) - min(huecos) <= 1

    assert grid_levels(pool, 1) == [pool[0]]
    with pytest.raises(ValueError):
        grid_levels(pool, 0)
    with pytest.raises(ValueError):
        grid_levels(pool, m + 1)


@pytest.mark.parametrize("make_table", [_small_table, _table_without_ties])
def test_grid_is_the_filtered_cartesian_product(make_table):
    """La rejilla es el producto cartesiano completo menos lo infactible:
    sin repetidos, todas validas, y ninguna valida construible con esos
    niveles se queda afuera."""
    table = make_table()
    pool, values, h_base = _setup(table)
    valid_set = set(cp.valid_sequences(table, T, H_COLUMN, BASE_ID))

    for k in range(1, len(pool) + 1):
        levels = grid_levels(pool, k)
        points = grid_points(levels, values, h_base, T)

        assert len(set(points)) == len(points)        # sin repetidos
        assert all(p in valid_set for p in points)    # todas validas
        assert all(set(p) <= set(levels) for p in points)  # solo usa los niveles
        esperado = {c for c in product(levels, repeat=T) if c in valid_set}
        assert set(points) == esperado
        assert grid_size(pool, values, h_base, T, k) == len(points)


def test_grid_size_matches_the_formula_only_without_ties():
    """C(k+T-1, T) es el tamano de la rejilla cuando los niveles tienen h
    distintos. Con empates la rejilla es ESTRICTAMENTE mas grande, que es
    la razon por la que grid_size() cuenta enumerando."""
    pool, values, h_base = _setup(_table_without_ties())
    for k in range(1, len(pool) + 1):
        assert grid_size(pool, values, h_base, T, k) == comb(k + T - 1, T)

    # La tabla con empate (BASE y E1 en h=10) supera la formula apenas los
    # dos empatados entran en la rejilla, es decir desde k = len(pool).
    pool_t, values_t, h_base_t = _setup(_small_table())
    k_full = len(pool_t)
    assert grid_size(pool_t, values_t, h_base_t, T, k_full) > comb(k_full + T - 1, T)


def test_full_resolution_covers_the_whole_space():
    """Con k = len(pool) la rejilla deja de ser una aproximacion: es una
    busqueda exhaustiva, y por lo tanto encuentra el optimo global."""
    table = _small_table()
    pool, values, h_base = _setup(table)
    sequences = cp.valid_sequences(table, T, H_COLUMN, BASE_ID)

    points = grid_points(grid_levels(pool, len(pool)), values, h_base, T)
    assert set(points) == set(sequences)

    target = sequences[len(sequences) // 2]

    def objective_fn(sequence):
        return float(-sum(1 for a, b in zip(sequence, target) if a != b))

    _evaluated, _values_out, best, best_value = run_gridsearch(
        pool=pool, values=values, h_base_value=h_base, T=T,
        objective_fn=objective_fn, k=len(pool),
    )
    assert best == target
    assert best_value == 0.0


@pytest.mark.parametrize("make_table", [_small_table, _table_without_ties])
def test_default_k_is_finest_grid_that_fits_the_budget(make_table):
    pool, values, h_base = _setup(make_table())
    m = len(pool)

    for budget in (1, 5, 10, 20, 35, 56, 100, 10_000):
        k = finest_k_within_budget(pool, values, h_base, T, budget)
        assert 1 <= k <= m
        # Cabe entera (o k=1, que ya no se puede achicar mas)...
        assert grid_size(pool, values, h_base, T, k) <= budget or k == 1
        # ...y es la mas fina que cabe: la siguiente ya se pasa.
        if k < m:
            assert grid_size(pool, values, h_base, T, k + 1) > budget

    # Presupuesto enorme -> rejilla completa; presupuesto ridiculo -> k=1.
    assert finest_k_within_budget(pool, values, h_base, T, 10_000) == m
    assert finest_k_within_budget(pool, values, h_base, T, 0) == 1


def test_evaluates_every_point_once_and_respects_budget():
    table = _small_table()
    pool, values, h_base = _setup(table)
    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return float(sum(values[id_] for id_ in sequence))

    evaluated, objective_values, best, best_value = run_gridsearch(
        pool=pool, values=values, h_base_value=h_base, T=T,
        objective_fn=objective_fn, k=3, budget=4,
    )

    assert len(evaluated) == 4                 # el presupuesto corta la rejilla
    assert calls == evaluated                  # una llamada por punto, en orden
    assert best_value == max(objective_values)
    assert best == evaluated[objective_values.index(best_value)]


def test_deterministic_and_invariant_to_row_permutation():
    """Grid Search no tiene semilla: dos corridas iguales dan lo mismo, y
    permutar las filas de la tabla no cambia nada (el pool se ordena por h)."""
    def run(table):
        pool, values, h_base = _setup(table)

        def objective_fn(sequence):
            return float(sum(values[id_] for id_ in sequence))

        return run_gridsearch(
            pool=pool, values=values, h_base_value=h_base, T=T,
            objective_fn=objective_fn, k=3,
        )

    a, b = run(_small_table()), run(_small_table())
    assert a[0] == b[0] and a[2] == b[2] and a[3] == b[3]

    c = run(_small_table_permuted())
    assert a[0] == c[0]   # mismas secuencias, mismo orden
    assert a[2] == c[2]   # misma mejor secuencia
    assert a[3] == c[3]   # mismo mejor valor


def test_levels_are_spaced_in_h_not_in_the_canonical_order():
    """Regresion: grid_levels() necesita el pool ordenado por h, y el orden
    que entrega cp.eligible_pool() es por NOMBRE del ID como texto. En el
    caso real eso mete "ID10" e "ID11" entre "ID1" e "ID2", y las posiciones
    equiespaciadas sobre ese orden dan niveles apelotonados abajo que dejan
    fuera las capacidades mas altas: k=4 daba ID1,ID2,ID6,ID9 en vez de
    ID1,ID4,ID8,ID11, o sea una rejilla sin el extremo superior justo donde
    esta el optimo.

    Las otras pruebas no lo pescaban porque _setup() ordena por h antes de
    llamar, que es lo que main() no hacia. Aca se parte del orden canonico a
    proposito, como en la corrida real."""
    tabla = {f"ID{i}": {"h": str(900000 + 50000 * (i - 1))} for i in range(1, 12)}
    canonico, values, h_base = cp.eligible_pool(tabla, "h", None)

    # El orden de partida es el del problema real, y no esta ordenado por h.
    assert canonico[:4] == ["ID1", "ID10", "ID11", "ID2"]
    assert any(values[a] > values[b] for a, b in zip(canonico, canonico[1:]))

    ordenado = pool_by_h(canonico, values)
    assert ordenado == [f"ID{i}" for i in range(1, 12)]

    niveles = grid_levels(ordenado, 4)
    assert niveles == ["ID1", "ID4", "ID8", "ID11"]

    # La propiedad que se pedia: extremos dentro y huecos parejos EN h.
    for k in range(2, len(ordenado) + 1):
        niveles = grid_levels(ordenado, k)
        assert niveles[0] == "ID1" and niveles[-1] == "ID11"
        saltos = [values[b] - values[a] for a, b in zip(niveles, niveles[1:])]
        assert max(saltos) - min(saltos) <= values["ID2"] - values["ID1"]

    # pool_by_h es idempotente, asi que ordenar dos veces no cambia nada.
    assert pool_by_h(ordenado, values) == ordenado
