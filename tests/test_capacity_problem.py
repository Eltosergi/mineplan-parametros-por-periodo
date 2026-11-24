"""Pruebas de la infraestructura de capacity_problem.py: conteo de
secuencias validas, invarianza a permutar Ejemplo.csv, y que la
restriccion se revisa por VALOR (no por posicion ni por el numero del ID).
No corren mineplan.

Uso:
    pytest tests/test_capacity_problem.py -v
"""
import itertools

import capacity_problem as cp


def _small_table() -> "dict[str, dict[str, str]]":
    """6 IDs elegibles con un empate (BASE y E1 comparten h=10) y un ID
    por debajo del base (BAJO, debe quedar excluido)."""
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
    """Mismo contenido que _small_table(), insertado en otro orden."""
    return dict(reversed(list(_small_table().items())))


# ---------------------------------------------------------------------------
# Conteo de secuencias validas.
# ---------------------------------------------------------------------------

def test_valid_sequences_count_real_case():
    """casos_capacidad.csv real, columna 'Capacidad Mina', T=5. Sin capacidad
    previa (el default) los 11 IDs son elegibles y tienen h todos distintos
    -> C(11+5-1,5) = C(15,5) = 3003 secuencias no decrecientes."""
    table = cp.load_raw_table()
    sequences = cp.valid_sequences(table, T=5)
    assert len(sequences) == 3003
    assert len(set(sequences)) == 3003


def test_valid_sequences_count_real_case_con_base():
    """Con --base-id ID3 se parte de 1.000.000 t ya construidas: ID1 e ID2
    quedan fuera por tener menos capacidad -> 9 elegibles, C(13,5) = 1287."""
    table = cp.load_raw_table()
    sequences = cp.valid_sequences(table, T=5, h_base="ID3")
    assert len(sequences) == 1287
    assert len(set(sequences)) == 1287
    assert all("ID1" not in s and "ID2" not in s for s in sequences)


def test_inversion_del_periodo_0():
    """Sin capacidad previa el periodo 0 paga la inversion COMPLETA; con un
    ID base, solo el incremento sobre lo ya pagado."""
    table = cp.load_capacity_table()
    seq = ("ID11",) * 5

    sin_base = cp.investments_for(seq, table)
    assert sin_base[0] == table["ID11"].investment          # 124.72, completa
    assert all(v == 0 for v in sin_base[1:])                # no se sube mas

    con_base = cp.investments_for(seq, table, "ID3")
    assert con_base[0] == table["ID11"].investment - table["ID3"].investment
    assert all(v == 0 for v in con_base[1:])

    # Quedarse en el ID base no cuesta nada; sin base, si cuesta.
    assert cp.investments_for(("ID3",) * 5, table, "ID3")[0] == 0
    assert cp.investments_for(("ID3",) * 5, table)[0] == table["ID3"].investment


def test_valid_sequences_count_small_table():
    """6 elegibles con 5 VALORES distintos de h (BASE y E1 empatan en 10):
    C(6+3-1,3)=56 NO aplica aqui, esa formula es solo para valores todos
    distintos (como en el caso real de arriba). Con un empate, cada
    posicion que cae en el nivel empatado (10) puede tomar BASE o E1 de
    forma independiente, asi que hay que sumar por cuantas veces aparece
    ese nivel en la secuencia:

        k=0 (nivel 10 no aparece): C(4+3-1,3)   * 2^0 = C(6,3)*1 = 20*1 = 20
        k=1 (aparece una vez):      C(4+2-1,2)   * 2^1 = C(5,2)*2 = 10*2 = 20
        k=2 (aparece dos veces):    C(4+1-1,1)   * 2^2 = C(4,1)*4 =  4*4 = 16
        k=3 (aparece las 3 veces):  C(4+0-1,0)   * 2^3 = C(3,0)*8 =  1*8 =  8
        total = 20+20+16+8 = 64
    """
    table = _small_table()
    sequences = cp.valid_sequences(table, T=3, h_column="h", h_base="BASE")
    assert len(sequences) == 64
    assert len(set(sequences)) == 64
    assert all(len(s) == 3 for s in sequences)


# ---------------------------------------------------------------------------
# La restriccion se revisa por VALOR: tabla con h fuera del orden de los
# IDs y con valores repetidos, verificada contra una enumeracion por
# fuerza bruta independiente (itertools.product, sin usar el DFS interno).
# ---------------------------------------------------------------------------

def test_valid_sequences_matches_brute_force():
    table = {
        "X1": {"h": "30"},
        "X2": {"h": "10"},
        "X3": {"h": "20"},
        "X4": {"h": "20"},  # empate con X3
        "X5": {"h": "40"},
        "BASE": {"h": "15"},
    }
    T = 3
    h_column, base_id = "h", "BASE"

    obtained = cp.valid_sequences(table, T, h_column, base_id)
    assert len(obtained) == len(set(obtained))

    values = {k: float(v[h_column]) for k, v in table.items()}
    h_base = values[base_id]
    eligible_ids = [k for k in table if values[k] >= h_base]

    expected = {
        combo
        for combo in itertools.product(eligible_ids, repeat=T)
        if all(values[combo[i]] >= values[combo[i - 1]] for i in range(1, T))
    }

    assert set(obtained) == expected


# ---------------------------------------------------------------------------
# Invarianza a permutar las filas de la tabla.
# ---------------------------------------------------------------------------

def test_valid_sequences_invariant_to_row_permutation():
    a = cp.valid_sequences(_small_table(), T=3, h_column="h", h_base="BASE")
    b = cp.valid_sequences(_small_table_permuted(), T=3, h_column="h", h_base="BASE")
    assert a == b


def test_eligible_pool_invariant_to_row_permutation():
    eligible_a, values_a, h_base_a = cp.eligible_pool(_small_table(), "h", "BASE")
    eligible_b, values_b, h_base_b = cp.eligible_pool(_small_table_permuted(), "h", "BASE")
    assert eligible_a == eligible_b
    assert values_a == values_b
    assert h_base_a == h_base_b


def test_initial_design_invariant_to_row_permutation_same_seed():
    seqs_a = cp.valid_sequences(_small_table(), T=3, h_column="h", h_base="BASE")
    seqs_b = cp.valid_sequences(_small_table_permuted(), T=3, h_column="h", h_base="BASE")
    design_a = cp.initial_design(seqs_a, n0=4, seed=7)
    design_b = cp.initial_design(seqs_b, n0=4, seed=7)
    assert design_a == design_b


# ---------------------------------------------------------------------------
# valid_neighbors: vecinos validos, a exactamente una posicion de x.
# ---------------------------------------------------------------------------

def test_valid_neighbors_are_valid_and_one_position_away():
    table = _small_table()
    T = 3
    h_column, base_id = "h", "BASE"
    valid_set = set(cp.valid_sequences(table, T, h_column, base_id))

    x = next(iter(valid_set))
    neighbors = cp.valid_neighbors(x, table, h_column, base_id)

    assert len(neighbors) > 0
    for v in neighbors:
        assert v in valid_set
        differences = sum(1 for a, b in zip(x, v) if a != b)
        assert differences == 1
    assert x not in neighbors


# ---------------------------------------------------------------------------
# initial_design: primeros IDs distintos cuando es posible.
# ---------------------------------------------------------------------------

def test_initial_design_distinct_first_ids():
    table = _small_table()
    sequences = cp.valid_sequences(table, T=3, h_column="h", h_base="BASE")
    design = cp.initial_design(sequences, n0=4, seed=0)

    assert len(design) == 4
    assert len(set(design)) == 4
    first_ids = [s[0] for s in design]
    assert len(set(first_ids)) == len(first_ids)  # 4 <= numero de elegibles (6): todos distintos


# ---------------------------------------------------------------------------
# CachedEvaluator: ninguna secuencia se evalua dos veces.
# ---------------------------------------------------------------------------

def test_cached_evaluator_does_not_repeat_calls():
    calls = []

    def objective_fn(sequence):
        calls.append(sequence)
        return sum(sequence.count(x) for x in sequence)

    evaluator = cp.CachedEvaluator(objective_fn)
    x = ("A", "B", "C")
    y = ("A", "B", "D")

    evaluator.evaluate(x)
    evaluator.evaluate(y)
    evaluator.evaluate(x)  # repetido: no debe volver a llamar objective_fn
    evaluator.evaluate(x)

    assert calls == [x, y]
    assert evaluator.n_real_evaluations == 2
    assert len(evaluator) == 2
