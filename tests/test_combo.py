"""Pruebas de optimizer_combo.py con funciones objetivo sinteticas (sin
correr mineplan): el kernel en forma cerrada contra scipy.linalg.expm,
secuencias propuestas validas y sin repetir (en los dos modos de
adquisicion), invarianza a permutar Ejemplo.csv, y que encuentra el optimo
de una funcion sintetica simple con menos evaluaciones que una busqueda al
azar, en promedio sobre varias semillas.

Uso:
    pytest tests/test_combo.py -v
"""
import random
import statistics

import numpy as np
from scipy.linalg import expm

import capacity_problem as cp
from optimizer_combo import dense_diffusion_kernel, run_combo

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


def _neighbors_fn_for(table):
    return lambda sequence: cp.valid_neighbors(sequence, table, H_COLUMN, BASE_ID)


# ---------------------------------------------------------------------------
# Kernel en forma cerrada vs. exp(-beta*L) con L el laplaciano del grafo
# completo (L = m*I - J).
# ---------------------------------------------------------------------------

def test_dense_diffusion_kernel_matches_expm():
    for m in (2, 3, 5, 9):
        L = m * np.eye(m) - np.ones((m, m))
        for beta in (0.0, 0.05, 0.3, 1.0, 3.0):
            expected = expm(-beta * L)
            obtained = dense_diffusion_kernel(m, beta)
            assert np.allclose(obtained, expected, atol=1e-8), (m, beta)


# ---------------------------------------------------------------------------
# Secuencias propuestas validas y sin repetir, en los dos modos de
# adquisicion.
# ---------------------------------------------------------------------------

def _run_combo(table, acq_mode, seed=0, budget=10, n0=3):
    sequences = cp.valid_sequences(table, T, H_COLUMN, BASE_ID)
    eligible_ids, values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)

    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return float(sum(values[id_] for id_ in sequence))

    result = run_combo(
        valid_sequences=sequences, eligible_ids=eligible_ids, T=T,
        objective_fn=objective_fn, n0=n0, seed=seed, budget=budget,
        neighbors_fn=_neighbors_fn_for(table), n_samples=5, warmup=20,
        acq_mode=acq_mode, n_starts=5,
    )
    return result, calls, set(sequences)


def test_combo_proposals_valid_and_no_repeats_exhaustive():
    (evaluated, objective_values, best, best_value), calls, valid_set = _run_combo(
        _small_table(), acq_mode="exhaustive", budget=8,
    )
    assert len(evaluated) == 8
    assert len(set(evaluated)) == 8
    assert all(s in valid_set for s in evaluated)
    assert calls == evaluated
    assert best_value == max(objective_values)


def test_combo_proposals_valid_and_no_repeats_local():
    (evaluated, objective_values, best, best_value), calls, valid_set = _run_combo(
        _small_table(), acq_mode="local", budget=8,
    )
    assert len(evaluated) == 8
    assert len(set(evaluated)) == 8
    assert all(s in valid_set for s in evaluated)
    assert calls == evaluated
    assert best_value == max(objective_values)


# ---------------------------------------------------------------------------
# Invarianza a permutar las filas de la tabla (modo exhaustive: el modo
# local tambien depende de rng.choice sobre una lista cuyo orden ya es
# canonico via valid_sequences/eligible_pool, asi que hereda la misma
# invarianza).
# ---------------------------------------------------------------------------

def test_combo_invariant_to_row_permutation():
    result_a, _, _ = _run_combo(_small_table(), acq_mode="exhaustive", seed=2, budget=8)
    result_b, _, _ = _run_combo(_small_table_permuted(), acq_mode="exhaustive", seed=2, budget=8)

    evaluated_a, _values_a, best_a, best_value_a = result_a
    evaluated_b, _values_b, best_b, best_value_b = result_b

    assert evaluated_a == evaluated_b
    assert best_a == best_b
    assert best_value_a == best_value_b


# ---------------------------------------------------------------------------
# Encuentra el optimo de una funcion sintetica con menos evaluaciones que
# una busqueda al azar, en promedio sobre varias semillas (modo exhaustive,
# para que la comparacion con BO-GP aisle el efecto del kernel/modelo y no
# el de la busqueda local).
# ---------------------------------------------------------------------------

def test_combo_finds_optimum_with_fewer_evaluations_than_random_search():
    """Usa T=4 (en vez del T=3 del resto del archivo, modulo-level): con
    T=3 la distancia de Hamming al objetivo solo toma 4 valores distintos
    (0..3), un paisaje de recompensa demasiado plano/con muchos empates
    para que el kernel muestre ventaja frente al azar con un presupuesto
    chico y muy pocos puntos iniciales (el MCMC del horseshoe no tiene
    evidencia suficiente para aprender nada util todavia). Con T=4 hay 5
    niveles distintos, mas diseno inicial y mas presupuesto/semillas."""
    table = _small_table()
    T_local = 4
    sequences = cp.valid_sequences(table, T_local, H_COLUMN, BASE_ID)
    eligible_ids, _values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)
    target = sequences[len(sequences) // 2]

    def objective_fn(sequence):
        return float(-sum(1 for a, b in zip(sequence, target) if a != b))

    budget = 25
    n0 = 5
    seeds = range(8)

    evals_random = []
    evals_combo = []

    for seed in seeds:
        rng = random.Random(seed)
        random_order = sequences[:]
        rng.shuffle(random_order)
        random_tried = random_order[:budget]
        evals_random.append(
            random_tried.index(target) + 1 if target in random_tried else budget + 1
        )

        evaluated, _objective_values, _best, _best_value = run_combo(
            valid_sequences=sequences, eligible_ids=eligible_ids, T=T_local,
            objective_fn=objective_fn, n0=n0, seed=seed, budget=budget,
            neighbors_fn=_neighbors_fn_for(table), n_samples=5, warmup=20,
            acq_mode="exhaustive",
        )
        evals_combo.append(evaluated.index(target) + 1 if target in evaluated else budget + 1)

    assert statistics.mean(evals_combo) < statistics.mean(evals_random)
