"""Pruebas del driver unificado sobre Optuna.

Todo corre contra un objetivo SINTETICO e instantaneo: no se compila ni se
llama a mineplan. Lo que se verifica es la capa de algoritmo, que es la
que puede proponer una secuencia invalida o perder el presupuesto.

El objetivo sintetico tiene la MAGNITUD del NPV real del proyecto (~5e7)
a proposito: es la condicion que destapa el log(0) del encoder de SMAC
(ver el docstring de optimizer_optuna.py).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "optimizers"))

import capacity_problem as cp
from optimizer_optuna import SAMPLERS, TELL_SCALE, run_optuna
from space_encoding import (
    NAMES,
    build_encoding,
    enumerate_valid,
    flat_search_space,
    ordered_by_h,
    suggest_conditional,
    suggest_flat,
    suggest_index,
)

T = 5

#: Samplers que no necesitan dependencias extra. "gp" queda fuera porque
#: el GPSampler de Optuna necesita PyTorch.
SAMPLERS_SIN_EXTRAS = ("random", "tpe", "smac")


@pytest.fixture(scope="module")
def problema():
    raw = cp.load_raw_table()
    table = cp.load_capacity_table()
    eligible_ids, values, h_base_value = cp.eligible_pool(raw)
    valid = set(cp.valid_sequences(raw, T))
    return raw, table, eligible_ids, values, h_base_value, valid


@pytest.fixture(scope="module")
def objetivo(problema):
    """NPV sintetico determinista, con la magnitud del real (~5e7)."""
    _raw, table, *_ = problema

    def fn(sequence):
        value = 0.0
        for t, id_ in enumerate(sequence):
            option = table[id_]
            ingreso = float(option.mining_capacity) * 13.0
            costo = float(option.mining_capacity) * float(option.mining_cost) * 0.4
            value += (ingreso - costo) / (1.08 ** t)
        return value - float(sum(cp.investments_for(sequence, table))) * 1e6

    return fn


def test_el_objetivo_sintetico_tiene_la_magnitud_del_real(objetivo):
    """Si el objetivo se queda chico, las pruebas de SMAC dejan de cubrir el
    caso que importa (el log(0) del encoder) sin que se note."""
    assert 1e7 < abs(objetivo(("ID3",) * T)) < 1e9


@pytest.mark.parametrize("sampler_name", SAMPLERS_SIN_EXTRAS)
def test_solo_evalua_secuencias_validas(sampler_name, problema, objetivo):
    *_, valid = problema
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    evaluated, _vals, best, _bv = run_optuna(
        sampler_name=sampler_name, eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=12, seed=0,
    )
    assert evaluated, "no evaluo nada"
    invalidas = [s for s in evaluated if s not in valid]
    assert not invalidas, f"{sampler_name} propuso secuencias invalidas: {invalidas[:3]}"
    assert best in valid


@pytest.mark.parametrize("sampler_name", SAMPLERS_SIN_EXTRAS)
def test_gasta_el_presupuesto_en_secuencias_distintas(sampler_name, problema, objetivo):
    """--trials cuenta secuencias DISTINTAS: lo que la cache sirve no gasta
    presupuesto. Si esto se rompe, unos metodos corren menos mineplan que
    otros y la comparacion entre ellos deja de valer."""
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    evaluated, _vals, _best, _bv = run_optuna(
        sampler_name=sampler_name, eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=12, seed=0,
    )
    assert len(evaluated) == 12
    assert len(set(evaluated)) == 12


@pytest.mark.parametrize("sampler_name", SAMPLERS_SIN_EXTRAS)
def test_el_mejor_informado_es_el_mejor_evaluado(sampler_name, problema, objetivo):
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    evaluated, objective_values, best, best_value = run_optuna(
        sampler_name=sampler_name, eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=12, seed=0,
    )
    assert best_value == max(objective_values)
    assert best == evaluated[objective_values.index(max(objective_values))]
    # El valor devuelto es el NPV real, no el escalado que vio el sampler.
    assert best_value == objetivo(best)


@pytest.mark.parametrize("sampler_name", SAMPLERS_SIN_EXTRAS)
def test_misma_semilla_misma_busqueda(sampler_name, problema, objetivo):
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    kwargs = dict(
        sampler_name=sampler_name, eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=10,
    )
    assert run_optuna(seed=3, **kwargs)[0] == run_optuna(seed=3, **kwargs)[0]


@pytest.mark.parametrize("sampler_name", SAMPLERS_SIN_EXTRAS)
def test_semillas_distintas_dan_busquedas_distintas(sampler_name, problema, objetivo):
    """Sin esto, un bug que ignore la semilla pasaria desapercibido y las
    repeticiones del experimento serian todas la misma corrida."""
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    kwargs = dict(
        sampler_name=sampler_name, eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=10,
    )
    assert run_optuna(seed=1, **kwargs)[0] != run_optuna(seed=2, **kwargs)[0]


# ---------------------------------------------------------------- codificaciones

def test_la_reparacion_flat_cae_siempre_en_el_conjunto_valido(problema):
    """La codificacion flat ofrece las m^T combinaciones (11^5 sin capacidad
    previa); ordenar tiene que llevarlas todas al conjunto valido."""
    import itertools

    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    ordered = ordered_by_h(eligible_ids, values)
    rank = {id_: k for k, id_ in enumerate(ordered)}

    for proposal in itertools.product(ordered, repeat=T):
        reparada = tuple(sorted(proposal, key=lambda id_: rank[id_]))
        assert reparada in valid
        # Preserva el multiconjunto: solo decide el orden.
        assert sorted(proposal, key=lambda i: rank[i]) == sorted(reparada, key=lambda i: rank[i])


def test_la_reparacion_flat_alcanza_todo_el_conjunto_valido(problema):
    """Sobreyectiva: si alguna secuencia valida fuera inalcanzable, SMAC
    nunca podria proponerla."""
    import itertools

    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    ordered = ordered_by_h(eligible_ids, values)
    rank = {id_: k for k, id_ in enumerate(ordered)}
    alcanzadas = {
        tuple(sorted(p, key=lambda id_: rank[id_]))
        for p in itertools.product(ordered, repeat=T)
    }
    assert alcanzadas == valid


def test_flat_deja_en_el_trial_la_propuesta_sin_reparar(problema):
    """El modelo del sampler se ajusta sobre lo que el propuso, asi que los
    params del trial NO se reparan; la secuencia evaluada va al user_attr."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    ordered = ordered_by_h(eligible_ids, values)

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    hubo_reparacion = False
    for _ in range(300):
        trial = study.ask(flat_search_space(ordered, T))
        sequence = suggest_flat(trial, ordered, T)
        trial.set_user_attr("sequence", list(sequence))
        study.tell(trial, 0.0)

        propuesta = tuple(trial.params[f"period_{t}"] for t in range(T))
        assert sequence in valid
        if propuesta != sequence:
            hubo_reparacion = True
            assert propuesta not in valid  # si difieren, la propuesta era invalida
    assert hubo_reparacion, "con 300 propuestas al azar tendria que haber reparado alguna"


def test_index_enumera_exactamente_el_conjunto_valido(problema):
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    enumeradas = enumerate_valid(eligible_ids, values, h_base_value, T)
    assert set(enumeradas) == valid
    assert len(enumeradas) == len(valid)
    # Mismo orden que cp.valid_sequences(), para que un indice signifique
    # siempre la misma secuencia entre corridas.
    assert enumeradas == cp.valid_sequences(_raw, T)


def test_random_muestrea_uniforme_sobre_el_conjunto_valido(problema):
    """El motivo de que random use "index" y no "conditional".

    El camino no decreciente de la codificacion condicional concentra los
    sorteos en los niveles altos de capacidad, que es donde esta el optimo:
    la linea base ganaria por el sesgo y no por merito. Random search en la
    literatura (Bergstra & Bengio 2012) es muestreo uniforme.
    """
    import collections

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    enumeradas = enumerate_valid(eligible_ids, values, h_base_value, T)

    n = 40_000
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    cuenta = collections.Counter()
    for _ in range(n):
        trial = study.ask()
        cuenta[suggest_index(trial, enumeradas)] += 1
        study.tell(trial, 0.0)

    assert set(cuenta) <= valid
    esperado = n / len(enumeradas)
    chi2 = sum((c - esperado) ** 2 / esperado for c in cuenta.values())
    # Con 1286 gdl, chi2 deberia rondar 1286; 1.3x es holgado y aun asi
    # descarta el camino sesgado por varios ordenes de magnitud.
    assert chi2 < 1.3 * (len(enumeradas) - 1), f"chi2={chi2:.0f}, no parece uniforme"


def test_la_codificacion_condicional_si_esta_sesgada(problema):
    """La contraparte de la prueba anterior: deja por escrito que el sesgo
    existe, para que nadie vuelva a cablear random a "conditional"."""
    import collections

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    ordered = ordered_by_h(eligible_ids, values)
    tope = (ordered[-1],) * T  # la capacidad mas alta en todos los periodos

    n = 20_000
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    cuenta = collections.Counter()
    for _ in range(n):
        trial = study.ask()
        cuenta[suggest_conditional(trial, eligible_ids, values, h_base_value, T)] += 1
        study.tell(trial, 0.0)

    uniforme = 1 / len(valid)
    assert cuenta[tope] / n > 20 * uniforme, (
        "el camino no decreciente ya no sobremuestrea el tope: revisar si "
        "random podria volver a usar la codificacion condicional"
    )


@pytest.mark.parametrize("nombre", NAMES)
def test_la_interfaz_comun_de_las_codificaciones(nombre, problema):
    """build_encoding() tiene que dar algo que el bucle pueda usar sin saber
    cual es: .search_space() y .suggest(trial) -> secuencia SIEMPRE valida."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _raw, _table, eligible_ids, values, h_base_value, valid = problema
    encoding = build_encoding(nombre, eligible_ids, values, h_base_value, T)

    assert encoding.name == nombre
    espacio = encoding.search_space()
    # conditional es define-by-run: no puede declarar el espacio por adelantado.
    assert (espacio is None) == (nombre == "conditional")

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=11))
    for _ in range(60):
        trial = study.ask() if espacio is None else study.ask(espacio)
        secuencia = encoding.suggest(trial)
        study.tell(trial, 0.0)
        assert secuencia in valid, f"{nombre} propuso {secuencia}"


def test_solo_flat_necesita_reparar(problema):
    """`exact` es lo que distingue a las codificaciones que no reparan. Si
    esto cambia, hay que revisar docs/optuna_driver.md."""
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    exactitud = {
        nombre: build_encoding(nombre, eligible_ids, values, h_base_value, T).exact
        for nombre in NAMES
    }
    assert exactitud == {"conditional": True, "index": True, "flat": False}


def test_codificacion_desconocida_falla_claro(problema):
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    with pytest.raises(ValueError, match="Codificacion desconocida"):
        build_encoding("noexiste", eligible_ids, values, h_base_value, T)


def test_el_orden_por_h_no_depende_del_orden_de_la_tabla(problema):
    _raw, _table, eligible_ids, values, _h, _valid = problema
    assert ordered_by_h(eligible_ids, values) == ordered_by_h(list(reversed(eligible_ids)), values)


# ---------------------------------------------------------------- escala

def _encoder_log_escalado(costos):
    """La misma aritmetica de smac.runhistory.encoder.RunHistoryLogScaledEncoder
    .transform_response_values, que es donde aparece el -inf."""
    import numpy as np
    from smac import constants

    y = np.asarray(costos, dtype=float)
    min_real = np.array([y.min()])
    max_y = np.array([y.max()])
    percentile = np.array([np.percentile(y, 5)])

    min_y = min_real - (percentile - min_real)
    min_y = min_y - constants.VERY_SMALL_NUMBER
    min_y[np.where(min_y == max_y)] *= 1 - 10 ** -10
    with np.errstate(all="ignore"):
        return np.log((y - min_y) / (max_y - min_y))


def test_por_que_existe_tell_scale():
    """Razon de ser de TELL_SCALE, sobre la aritmetica real del encoder de
    SMAC y no sobre una corrida (que depende de la semilla).

    Con costos de la magnitud del NPV del proyecto y EMPATES EN EL MINIMO
    -que es lo que produce la reparacion muchos-a-uno de la codificacion
    flat-, el desplazamiento de VERY_SMALL_NUMBER=1e-10 no existe en
    float64, los empatados caen en log(0) = -inf y el random forest de
    SMAC rechaza la matriz. Dividido por TELL_SCALE, no.

    Si una version futura de SMAC lo arregla, esta prueba falla y hay que
    revisar si TELL_SCALE sigue haciendo falta."""
    import numpy as np

    crudo = [-7e6, -7e6, -7e6, -6e6, -5e6]
    assert not np.all(np.isfinite(_encoder_log_escalado(crudo))), (
        "el encoder de SMAC ya no produce -inf con costos grandes empatados: "
        "revisar si TELL_SCALE sigue siendo necesario"
    )
    escalado = [c / TELL_SCALE for c in crudo]
    assert np.all(np.isfinite(_encoder_log_escalado(escalado)))


def test_smac_completa_el_presupuesto_con_la_escala_por_defecto(problema, objetivo):
    """Varias semillas, porque el -inf del encoder aparece segun el patron
    de empates que le toque al runhistory."""
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    for seed in (0, 1, 2):
        evaluated, _vals, _best, _bv = run_optuna(
            sampler_name="smac", eligible_ids=eligible_ids, values=values,
            h_base_value=h_base_value, T=T, objective_fn=objetivo,
            trials=10, seed=seed, tell_scale=TELL_SCALE,
        )
        assert len(evaluated) == 10, f"seed={seed}"


def test_la_escala_no_toca_el_valor_reportado(problema, objetivo):
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    kwargs = dict(
        sampler_name="random", eligible_ids=eligible_ids, values=values,
        h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=8, seed=0,
    )
    _ev, vals, best, best_value = run_optuna(tell_scale=1e6, **kwargs)
    assert best_value == objetivo(best)
    assert max(vals) == best_value


# ---------------------------------------------------------------- registro

def test_sampler_desconocido_falla_claro(problema, objetivo):
    _raw, _table, eligible_ids, values, h_base_value, _valid = problema
    with pytest.raises(ValueError, match="Sampler desconocido"):
        run_optuna(
            sampler_name="noexiste", eligible_ids=eligible_ids, values=values,
            h_base_value=h_base_value, T=T, objective_fn=objetivo, trials=2, seed=0,
        )


def test_cada_sampler_declara_una_codificacion_conocida():
    for name, spec in SAMPLERS.items():
        assert spec.encoding in NAMES, name
        assert spec.title
