"""Pruebas de optimizer_smac.py y optimizer_tpe.py con funciones objetivo
sinteticas (sin correr mineplan): secuencias propuestas validas y sin
repetir, e invarianza a permutar Ejemplo.csv.

Uso:
    pytest tests/test_smac_tpe.py -v
"""
import capacity_problem as cp
from optimizer_smac import run_smac
from optimizer_tpe import run_tpe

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


# ---------------------------------------------------------------------------
# SMAC.
# ---------------------------------------------------------------------------

def test_smac_proposals_valid_and_no_repeats(tmp_path):
    table = _small_table()
    eligible_ids, values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)
    valid_set = set(cp.valid_sequences(table, T, H_COLUMN, BASE_ID))

    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return float(sum(values[id_] for id_ in sequence))

    evaluated, objective_values, best, best_value = run_smac(
        eligible_ids=eligible_ids, values=values, T=T, objective_fn=objective_fn,
        trials=10, seed=0, output_directory=tmp_path / "smac3_output_test",
    )

    assert len(evaluated) <= 10  # <=: si SMAC repropone una ya cacheada, no cuenta una segunda vez
    assert len(set(evaluated)) == len(evaluated)
    assert all(s in valid_set for s in evaluated)
    assert calls == evaluated
    assert best_value == max(objective_values)


def test_smac_invariant_to_row_permutation(tmp_path):
    def run(table, suffix):
        eligible_ids, values, _h_base = cp.eligible_pool(table, H_COLUMN, BASE_ID)

        def objective_fn(sequence):
            return float(sum(values[id_] for id_ in sequence))

        return run_smac(
            eligible_ids=eligible_ids, values=values, T=T, objective_fn=objective_fn,
            trials=8, seed=3, output_directory=tmp_path / f"smac3_output_test_{suffix}",
        )

    r1 = run(_small_table(), "a")
    r2 = run(_small_table_permuted(), "b")

    assert r1[0] == r2[0]
    assert r1[2] == r2[2]
    assert r1[3] == r2[3]


# ---------------------------------------------------------------------------
# TPE.
# ---------------------------------------------------------------------------

def test_tpe_proposals_valid_and_no_repeats():
    table = _small_table()
    eligible_ids, values, h_base_value = cp.eligible_pool(table, H_COLUMN, BASE_ID)
    valid_set = set(cp.valid_sequences(table, T, H_COLUMN, BASE_ID))

    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return float(sum(values[id_] for id_ in sequence))

    evaluated, objective_values, best, best_value = run_tpe(
        eligible_ids=eligible_ids, values=values, h_base_value=h_base_value, T=T,
        objective_fn=objective_fn, trials=10, seed=0,
    )

    # Exactamente 10: para TPE `trials` cuenta secuencias DISTINTAS, no
    # rondas ask/tell. Si esto volviera a ser "<=", TPE correria con menos
    # presupuesto real que los otros optimizadores y la comparacion entre
    # metodos quedaria sesgada contra el (daba 19 de 50 antes del arreglo).
    assert len(evaluated) == 10
    assert len(set(evaluated)) == len(evaluated)
    assert all(s in valid_set for s in evaluated)
    assert calls == evaluated
    assert best_value == max(objective_values)


def test_tpe_invariant_to_row_permutation():
    def run(table):
        eligible_ids, values, h_base_value = cp.eligible_pool(table, H_COLUMN, BASE_ID)

        def objective_fn(sequence):
            return float(sum(values[id_] for id_ in sequence))

        return run_tpe(
            eligible_ids=eligible_ids, values=values, h_base_value=h_base_value, T=T,
            objective_fn=objective_fn, trials=8, seed=3,
        )

    r1 = run(_small_table())
    r2 = run(_small_table_permuted())

    assert r1[0] == r2[0]
    assert r1[2] == r2[2]
    assert r1[3] == r2[3]
