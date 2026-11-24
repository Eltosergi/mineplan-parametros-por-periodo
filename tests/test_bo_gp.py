"""Pruebas de optimizer_bo_gp.py con funciones objetivo sinteticas (sin
correr mineplan): secuencias propuestas validas y sin repetir, invarianza
a permutar Ejemplo.csv, y que encuentra el optimo de una funcion sintetica
simple con menos evaluaciones que una busqueda al azar, en promedio sobre
varias semillas.

Uso:
    pytest tests/test_bo_gp.py -v
"""
import random
import statistics

import capacity_problem as cp
from optimizer_bo_gp import run_bo_gp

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


def test_bo_gp_proposals_valid_and_no_repeats():
    table = _small_table()
    sequences = cp.valid_sequences(table, T, H_COLUMN, BASE_ID)
    valid_set = set(sequences)
    eligible_ids, values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)

    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return float(sum(values[id_] for id_ in sequence))

    evaluated, objective_values, best, best_value = run_bo_gp(
        valid_sequences=sequences, eligible_ids=eligible_ids, T=T,
        objective_fn=objective_fn, n0=3, seed=0, budget=10, n_restarts_optimizer=2,
    )

    assert len(evaluated) == 10
    assert len(set(evaluated)) == 10
    assert all(s in valid_set for s in evaluated)
    assert calls == evaluated  # objective_fn se llamo exactamente una vez por secuencia, en orden
    assert best in valid_set
    assert best_value == max(objective_values)


def test_bo_gp_invariant_to_row_permutation():
    def run(table):
        sequences = cp.valid_sequences(table, T, H_COLUMN, BASE_ID)
        eligible_ids, values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)

        def objective_fn(sequence):
            return float(sum(values[id_] for id_ in sequence))

        return run_bo_gp(
            valid_sequences=sequences, eligible_ids=eligible_ids, T=T,
            objective_fn=objective_fn, n0=3, seed=1, budget=8, n_restarts_optimizer=2,
        )

    r1 = run(_small_table())
    r2 = run(_small_table_permuted())

    assert r1[0] == r2[0]  # mismas secuencias evaluadas, mismo orden
    assert r1[2] == r2[2]  # misma mejor secuencia
    assert r1[3] == r2[3]  # mismo mejor valor


def test_bo_gp_finds_optimum_with_fewer_evaluations_than_random_search():
    """Funcion sintetica con un unico optimo (distancia de Hamming a un
    objetivo fijo, negada): el kernel one-hot de BO-GP deberia explotar
    esa estructura mucho mejor que elegir secuencias al azar."""
    table = _small_table()
    sequences = cp.valid_sequences(table, T, H_COLUMN, BASE_ID)
    eligible_ids, _values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)
    target = sequences[len(sequences) // 2]

    def objective_fn(sequence):
        return float(-sum(1 for a, b in zip(sequence, target) if a != b))

    budget = 15
    n0 = 3
    seeds = range(6)

    evals_random = []
    evals_bo_gp = []

    for seed in seeds:
        rng = random.Random(seed)
        random_order = sequences[:]
        rng.shuffle(random_order)
        random_tried = random_order[:budget]
        evals_random.append(
            random_tried.index(target) + 1 if target in random_tried else budget + 1
        )

        evaluated, _objective_values, _best, _best_value = run_bo_gp(
            valid_sequences=sequences, eligible_ids=eligible_ids, T=T,
            objective_fn=objective_fn, n0=n0, seed=seed, budget=budget, n_restarts_optimizer=2,
        )
        evals_bo_gp.append(evaluated.index(target) + 1 if target in evaluated else budget + 1)

    assert statistics.mean(evals_bo_gp) < statistics.mean(evals_random)
