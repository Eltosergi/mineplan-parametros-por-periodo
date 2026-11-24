#!/usr/bin/env python3
"""Las tres formas de presentarle la secuencia de capacidad a un sampler.

OJO con el nombre: este modulo NO puede llamarse "encodings". Ese nombre es
de la stdlib (el paquete de codecs), el interprete lo carga al arrancar y
queda en sys.modules, asi que "import encodings" devolveria el de la stdlib
y este archivo quedaria sombreado en silencio.

La restriccion del problema es que h (por defecto "Capacidad Mina") no
puede bajar entre periodos: h(x[0]) >= h(base) y h(x[t+1]) >= h(x[t]).
Solo una fraccion chica de las m^T combinaciones de IDs elegibles es
valida -- 3003 de 11^5 = 161051 (1.9%) sin capacidad previa, 1287 de 9^5
con --base-id ID3 -- asi que proponer y descartar no es opcion: la validez
tiene que venir de como se codifica el espacio.

Cual se usa no es una preferencia, lo dicta lo que el sampler acepta, y
cada una tiene garantias distintas:

    codificacion   exacta   uniforme   espacio          la usa
    conditional    si       NO         define-by-run    tpe
    index          si       si         fijo (1 param)   random
    flat           reparada si         fijo (T params)  smac, gp

El porque de cada una, con las mediciones que lo respaldan, esta en
docs/optuna_driver.md. Resumen de lo que no se puede olvidar:

  - conditional NO muestrea uniforme: es un camino no decreciente y los
    niveles altos lo absorben (razon 9.164x entre la secuencia mas y la
    menos probable sin capacidad previa; 22.000x con base ID3). Por eso
    random usa index.
  - flat repara ORDENANDO por h, no con running-max: ordenar preserva el
    multiconjunto de capacidades elegidas y running-max descarta
    coordenadas.
  - index es inutil para un sampler con modelo sustituto: miles de niveles
    categoricos sin relacion entre si no dan estructura que aprender.

Interfaz comun: build_encoding() devuelve un objeto con
    .search_space()  -> dict de distribuciones, o None si es define-by-run
    .suggest(trial)   -> tuple[str, ...], SIEMPRE una secuencia valida
de modo que el bucle del driver no tenga que saber cual esta usando.
"""
import sys
from pathlib import Path
from typing import Sequence

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp

#: Nombres validos de codificacion, en el orden en que los explica el doc.
NAMES = ("conditional", "index", "flat")


# ============================================================================
# Utilidades sobre el conjunto de IDs.
# ============================================================================

def ordered_by_h(eligible_ids: Sequence[str], values: "dict[str, object]") -> "list[str]":
    """IDs elegibles ordenados por h ascendente. El desempate por nombre
    hace el orden determinista cuando dos IDs tienen la misma h, para que
    permutar las filas de la tabla no cambie nada."""
    return sorted(eligible_ids, key=lambda id_: (values[id_], str(id_)))


def enumerate_valid(
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
) -> "list[tuple[str, ...]]":
    """Las secuencias validas, en el orden canonico de los elegibles. Mismo
    resultado que cp.valid_sequences(), pero a partir de values/h_base_value
    en vez de la tabla cruda (que el driver no recibe)."""
    pool = [id_ for id_ in cp.canonical_order(eligible_ids) if values[id_] >= h_base_value]
    results: "list[tuple[str, ...]]" = []
    current: "list[str]" = []

    def dfs(h_min) -> None:
        if len(current) == T:
            results.append(tuple(current))
            return
        for id_ in pool:
            if values[id_] >= h_min:
                current.append(id_)
                dfs(values[id_])
                current.pop()

    dfs(h_base_value)
    return results


# ============================================================================
# Las tres codificaciones, como funciones puras.
# ============================================================================
# Se mantienen como funciones (y no solo como metodos) porque son lo que las
# pruebas ejercitan directamente: miden uniformidad, sobreyectividad y que la
# reparacion caiga dentro del conjunto valido, sin armar un sampler.

def suggest_conditional(
    trial: "optuna.Trial",
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
) -> "tuple[str, ...]":
    """Espacio define-by-run: el dominio de cada periodo viene restringido
    por el ID del anterior, y el contexto va DENTRO del nombre del parametro
    (f"period_{t}_after_{previous_id}").

    Optuna exige que una misma clave tenga siempre las mismas opciones entre
    trials ("CategoricalDistribution does not support dynamic value space");
    metiendo el contexto en el nombre, para una clave concreta las opciones
    nunca cambian. Exacta, pero NO uniforme."""
    sequence: "list[str]" = []
    h_min = h_base_value
    previous_id = None
    for t in range(T):
        options = [id_ for id_ in eligible_ids if values[id_] >= h_min]
        name = "period_0" if t == 0 else f"period_{t}_after_{previous_id}"
        chosen = trial.suggest_categorical(name, options)
        sequence.append(chosen)
        h_min = values[chosen]
        previous_id = chosen
    return tuple(sequence)


def index_search_space(valid: "Sequence[tuple[str, ...]]") -> "dict[str, optuna.distributions.BaseDistribution]":
    return {"sequence_index": optuna.distributions.CategoricalDistribution(list(range(len(valid))))}


def suggest_index(trial: "optuna.Trial", valid: "Sequence[tuple[str, ...]]") -> "tuple[str, ...]":
    """Un solo categorico: el indice de la secuencia en el conjunto valido ya
    enumerado. Exacta y UNIFORME por definicion."""
    return tuple(valid[trial.suggest_categorical("sequence_index", list(range(len(valid))))])


def flat_search_space(ordered_ids: Sequence[str], T: int) -> "dict[str, optuna.distributions.BaseDistribution]":
    """Espacio plano y fijo: T categoricos sobre los mismos IDs elegibles.
    Es el que SMACSampler y GPSampler necesitan completo por adelantado."""
    choices = list(ordered_ids)
    return {
        f"period_{t}": optuna.distributions.CategoricalDistribution(choices)
        for t in range(T)
    }


def suggest_flat(trial: "optuna.Trial", ordered_ids: Sequence[str], T: int) -> "tuple[str, ...]":
    """T categoricos independientes sobre todos los elegibles, REPARADOS
    ordenando por h.

    Ordenar es la proyeccion natural sobre el conjunto valido: siempre cae
    dentro, es sobreyectiva, y preserva el multiconjunto de capacidades
    elegidas (solo decide el orden, que en el conjunto valido es unico). El
    precio es que es muchos-a-uno."""
    choices = list(ordered_ids)
    rank = {id_: k for k, id_ in enumerate(choices)}
    proposal = [trial.suggest_categorical(f"period_{t}", choices) for t in range(T)]
    return tuple(sorted(proposal, key=lambda id_: rank[id_]))


# ============================================================================
# Interfaz comun para el driver.
# ============================================================================

class Encoding:
    """Base: .search_space() y .suggest(trial). Ver docstring del modulo."""

    name: str
    #: True si cada propuesta es ya valida sin reparar.
    exact: bool

    def search_space(self) -> "dict[str, optuna.distributions.BaseDistribution] | None":
        """Distribuciones del espacio, o None si es define-by-run (y entonces
        el sampler tiene que poder decidir parametro por parametro)."""
        return None

    def suggest(self, trial: "optuna.Trial") -> "tuple[str, ...]":
        raise NotImplementedError


class Conditional(Encoding):
    name = "conditional"
    exact = True

    def __init__(self, eligible_ids, values, h_base_value, T):
        self._eligible_ids = eligible_ids
        self._values = values
        self._h_base_value = h_base_value
        self._T = T

    def suggest(self, trial):
        return suggest_conditional(
            trial, self._eligible_ids, self._values, self._h_base_value, self._T
        )


class Index(Encoding):
    name = "index"
    exact = True

    def __init__(self, eligible_ids, values, h_base_value, T):
        self.valid = enumerate_valid(eligible_ids, values, h_base_value, T)

    def search_space(self):
        return index_search_space(self.valid)

    def suggest(self, trial):
        return suggest_index(trial, self.valid)


class Flat(Encoding):
    name = "flat"
    exact = False  # repara ordenando: muchos-a-uno

    def __init__(self, eligible_ids, values, h_base_value, T):
        self.ordered_ids = ordered_by_h(eligible_ids, values)
        self._T = T

    def search_space(self):
        return flat_search_space(self.ordered_ids, self._T)

    def suggest(self, trial):
        return suggest_flat(trial, self.ordered_ids, self._T)


_BY_NAME = {"conditional": Conditional, "index": Index, "flat": Flat}


def build_encoding(
    name: str,
    eligible_ids: Sequence[str],
    values: "dict[str, object]",
    h_base_value,
    T: int,
) -> Encoding:
    if name not in _BY_NAME:
        raise ValueError(f"Codificacion desconocida {name!r}. Opciones: {', '.join(NAMES)}")
    return _BY_NAME[name](eligible_ids, values, h_base_value, T)
