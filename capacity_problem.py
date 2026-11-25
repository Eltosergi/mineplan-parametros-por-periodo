#!/usr/bin/env python3
"""Infraestructura comun de los optimizadores de secuencia de capacidad.

El problema: en cada periodo hay que elegir un ID de capacidad de
Ejemplo.csv (paquetes "capacidad mina + planta + costos" construidos por
el experto). Reglas del negocio:

  1. Solo se puede AGREGAR capacidad a lo largo del tiempo, nunca quitar.
  2. Por defecto NO hay capacidad previa (BASELINE_ID = None): antes del
     periodo 0 no hay nada construido ni pagado, asi que el periodo 0
     puede elegir cualquier ID y paga su Inversion COMPLETA.
  3. La inversion de cada periodo es la diferencia entre la Inversion del
     ID elegido ese periodo y la del ID vigente el periodo anterior; en el
     periodo 0 el "anterior" vale 0 (o el ID base, si se pasa uno).

Con --base-id se vuelve al modelo con planta preexistente: ese ID es la
capacidad ya construida y pagada, acota por abajo lo que puede elegir el
periodo 0, y su Inversion ya desembolsada no se vuelve a cobrar.

Regla de validez (UNICA, usada por todos los optimizadores): una secuencia
x[0..T-1] de IDs es valida si h(x[0]) >= h(base) y h(x[t]) >= h(x[t-1])
para t=1..T-1, donde h es el VALOR de una columna de Ejemplo.csv
(sin ID base, h(base) = 0 y la primera condicion no restringe nada)
(DEFAULT_H_COLUMN = "Capacidad Mina"). Nunca se compara por posicion de
fila ni por el numero del ID: permutar las filas de Ejemplo.csv no cambia
ningun resultado. Si dos IDs empatan en h, ambos ordenes son validos.

Este modulo concentra: lectura de Ejemplo.csv, la regla de validez,
escritura/restauracion de configuration.txt, la corrida real de mineplan
(via executer.run_mineplan), el CSV de resultados y el CLI comun (RealRun)
que comparten todos los optimizadores.
"""
import argparse
import csv
import fcntl
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Callable, Iterable, Sequence

import console_ui
import executer

# ============================================================================
# Rutas y constantes.
# ============================================================================

PROJECT_DIR = Path(__file__).resolve().parent
#: Carpeta del binario: mineplan abre configuration/, mineblocks/, dataForUPL/
#: y sensor/ con rutas relativas a ella.
OPTIMIZER_DIR = PROJECT_DIR / "Optimizer_3.1_FV"
CAPACITY_TABLE_PATH = OPTIMIZER_DIR / "configuration" / "casos_capacidad.csv"
CONFIG_PATH = OPTIMIZER_DIR / "configuration" / "configuration.txt"
RESULTS_DIR = PROJECT_DIR / "resultados"

#: Evaluaciones seguidas que pueden fallar antes de dar por perdido un
#: optimizador que nunca logro completar ninguna (p.ej. su configuracion
#: es invalida). Si ya completo alguna, se sigue intentando igual.
MAX_FALLOS_SEGUIDOS = 5

#: Capacidad ya construida y pagada antes del periodo 0. None = no hay
#: nada construido: el periodo 0 elige libre y paga la inversion completa.
#: Se puede sobreescribir por corrida con --base-id.
BASELINE_ID: "str | None" = None

#: h del "no hay nada construido": no acota por abajo a ningun ID.
NO_BASELINE_H = Decimal(0)
DEFAULT_H_COLUMN = "Capacidad Mina"


# ============================================================================
# Lectura de Ejemplo.csv.
# ============================================================================

@dataclass(frozen=True)
class CapacityOption:
    id: str
    mining_capacity: Decimal
    mining_cost: Decimal
    processing_rate: Decimal
    processing_cost_a: Decimal
    processing_cost_b: Decimal
    investment: Decimal


def _to_decimal(text: str) -> Decimal:
    """Convierte numeros con coma decimal ('25,31') a Decimal (25.31)."""
    return Decimal(text.strip().replace(",", "."))


def load_capacity_table() -> "dict[str, CapacityOption]":
    """Lee Ejemplo.csv y devuelve {ID: CapacityOption} con las columnas
    fijas que necesita configuration.txt."""
    table: "dict[str, CapacityOption]" = {}
    with CAPACITY_TABLE_PATH.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["Caso"]] = CapacityOption(
                id=row["Caso"],
                mining_capacity=_to_decimal(row["Capacidad Mina"]),
                mining_cost=_to_decimal(row["Costo Mina"]),
                processing_rate=_to_decimal(row["Toneladas por Hora Planta"]),
                processing_cost_a=_to_decimal(row["Costo Procesamiento (Modo A)"]),
                processing_cost_b=_to_decimal(row["Costo Procesamiento (Modo B)"]),
                investment=_to_decimal(row["Inversion"]),
            )
    return table


def load_raw_table() -> "dict[str, dict[str, str]]":
    """Lee Ejemplo.csv completo, como texto, indexado por 'Caso'. A
    diferencia de load_capacity_table(), no fija que columnas importan,
    asi que sirve para leer cualquier columna h por nombre."""
    table: "dict[str, dict[str, str]]" = {}
    with CAPACITY_TABLE_PATH.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["Caso"]] = dict(row)
    return table


def canonical_order(ids: Iterable[str]) -> list[str]:
    """Orden canonico interno: por nombre del ID como texto. No depende de
    la posicion de las filas en Ejemplo.csv, asi que permutarlas no cambia
    nada que dependa de este orden (desempates, muestreo, one-hot)."""
    return sorted(set(ids), key=str)


def h_values(table: "dict[str, dict[str, str]]", h_column: str) -> "dict[str, Decimal]":
    """{ID: Decimal(valor de h_column)} para cada fila de una tabla con la
    forma de load_raw_table() (tambien acepta tablas sinteticas de prueba)."""
    return {id_: _to_decimal(str(row[h_column])) for id_, row in table.items()}


def baseline_h(values: "dict[str, Decimal]", h_base: "str | None") -> Decimal:
    """h del punto de partida. Sin ID base no hay capacidad previa que
    respetar, asi que es NO_BASELINE_H y ningun ID queda fuera."""
    if h_base is None:
        return NO_BASELINE_H
    if h_base not in values:
        raise KeyError(f"ID base {h_base!r} no esta en la tabla")
    return values[h_base]


def baseline_investment(table: "dict[str, CapacityOption]", h_base: "str | None") -> Decimal:
    """Inversion ya desembolsada antes del periodo 0. Sin ID base es 0, y
    entonces el periodo 0 paga la inversion completa del ID que elija."""
    return Decimal(0) if h_base is None else table[h_base].investment


def eligible_pool(
    table: "dict[str, dict[str, str]]",
    h_column: str = DEFAULT_H_COLUMN,
    h_base: "str | None" = BASELINE_ID,
) -> "tuple[list[str], dict[str, Decimal], Decimal]":
    """IDs elegibles (h >= h del punto de partida), en orden canonico, junto
    con el diccionario completo de valores h y ese h de partida. Sin ID base
    son TODOS los de la tabla."""
    values = h_values(table, h_column)
    if h_base is not None and h_base not in values:
        raise KeyError(f"ID base {h_base!r} no esta en la tabla (columna {h_column!r})")
    h_base_value = baseline_h(values, h_base)
    eligible_ids = [id_ for id_ in canonical_order(values.keys()) if values[id_] >= h_base_value]
    return eligible_ids, values, h_base_value


# ============================================================================
# Regla de validez (por VALOR de h, ver docstring del modulo).
# ============================================================================

def is_valid_sequence(sequence: Sequence[str], values: "dict[str, Decimal]", h_base_value: Decimal) -> bool:
    """True si h(x[0]) >= h_base_value y h nunca baja periodo a periodo."""
    h_min = h_base_value
    for id_ in sequence:
        v = values[id_]
        if v < h_min:
            return False
        h_min = v
    return True


def valid_sequences(
    table: "dict[str, dict[str, str]]",
    T: int,
    h_column: str = DEFAULT_H_COLUMN,
    h_base: "str | None" = BASELINE_ID,
) -> "list[tuple[str, ...]]":
    """Todas las secuencias validas de T IDs, por busqueda en profundidad
    sobre el orden canonico de los elegibles. IDs con h empatado se
    enumeran por separado (la decision es el ID, no el valor de h).

    Caso real (casos_capacidad.csv, "Capacidad Mina", T=5): sin ID base los
    11 IDs son elegibles y tienen h todos distintos -> C(11+5-1, 5) =
    C(15, 5) = 3003. Con h_base="ID3" quedan 9 -> C(13, 5) = 1287."""
    eligible_ids, values, h_base_value = eligible_pool(table, h_column, h_base)

    results: "list[tuple[str, ...]]" = []
    current: list[str] = []

    def dfs(h_min: Decimal) -> None:
        if len(current) == T:
            results.append(tuple(current))
            return
        for id_ in eligible_ids:
            if values[id_] >= h_min:
                current.append(id_)
                dfs(values[id_])
                current.pop()

    dfs(h_base_value)
    return results


def valid_neighbors(
    x: Sequence[str],
    table: "dict[str, dict[str, str]]",
    h_column: str = DEFAULT_H_COLUMN,
    h_base: "str | None" = BASELINE_ID,
) -> "list[tuple[str, ...]]":
    """Secuencias validas que difieren de x (valida) en exactamente una
    posicion t: el reemplazo debe cumplir h(x[t-1]) <= h(nuevo) <= h(x[t+1])
    (h_base en el borde izquierdo; sin cota superior en el derecho)."""
    eligible_ids, values, h_base_value = eligible_pool(table, h_column, h_base)
    T = len(x)
    neighbors: "list[tuple[str, ...]]" = []

    for t in range(T):
        h_min = values[x[t - 1]] if t > 0 else h_base_value
        h_max = values[x[t + 1]] if t + 1 < T else None
        for id_ in eligible_ids:
            if id_ == x[t]:
                continue
            v = values[id_]
            if v < h_min:
                continue
            if h_max is not None and v > h_max:
                continue
            new_seq = list(x)
            new_seq[t] = id_
            neighbors.append(tuple(new_seq))

    return neighbors


# ============================================================================
# Escritura de configuration.txt.
# ============================================================================

def read_number_of_periods(config_text: str) -> int:
    match = re.search(r"^NumberOfPeriods=(\d+)", config_text, re.MULTILINE)
    if not match:
        raise RuntimeError("No se encontro NumberOfPeriods= en configuration.txt")
    return int(match.group(1))


def investments_for(
    id_sequence: Sequence[str],
    table: "dict[str, CapacityOption]",
    h_base: "str | None" = BASELINE_ID,
) -> list[Decimal]:
    """Inversion incremental de cada periodo: Inversion(ID_n) - Inversion(ID_{n-1}).

    En el periodo 0 el "anterior" es el punto de partida: sin ID base su
    inversion es 0, asi que el periodo 0 paga la Inversion COMPLETA del ID
    que elija. Con ID base se cobra solo el incremento sobre lo ya pagado
    (0 si no se sube de capacidad)."""
    investments = []
    previous = baseline_investment(table, h_base)
    for current_id in id_sequence:
        current = table[current_id].investment
        investments.append(current - previous)
        previous = current
    return investments


def _format_number(value: Decimal) -> str:
    # configuration.txt espera notacion inglesa (punto decimal, sin exponentes).
    return format(value.normalize(), "f")


def _replace_scalar_line(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
    new_text, n = pattern.subn(f"{key}={value}", text)
    if n != 1:
        raise RuntimeError(f"Se esperaba exactamente una linea '{key}=' en configuration.txt (se encontraron {n})")
    return new_text


def _set_scalar_line(text: str, key: str, value: str) -> str:
    """Como _replace_scalar_line pero INSERTA la linea al final si no existe.
    Usar para claves opcionales que no estan en el template original."""
    pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
    new_text, n = pattern.subn(f"{key}={value}", text)
    if n == 0:
        new_text = text.rstrip("\n") + f"\n{key}={value}\n"
    return new_text


def _replace_operational_mode(text: str, mode_name: str, processing_rate_list: str, processing_cost_list: str) -> str:
    """Reemplaza ProcessingRate= y ProcessingCost= dentro de la linea
    OperationalMode=Name=<mode_name>;..., sin tocar Recoveries= ni w=."""
    pattern = re.compile(
        rf"^(OperationalMode=Name={mode_name};ProcessingRate=)[^;]*(;ProcessingCost=)[^;]*(;.*)$",
        re.MULTILINE,
    )
    new_text, n = pattern.subn(
        lambda m: f"{m.group(1)}{processing_rate_list}{m.group(2)}{processing_cost_list}{m.group(3)}",
        text,
    )
    if n != 1:
        raise RuntimeError(f"Se esperaba exactamente una linea OperationalMode Name={mode_name} (se encontraron {n})")
    return new_text


def _config_with_lists(
    original_text: str,
    options_per_period: "list[CapacityOption]",
    investments: "list[Decimal]",
    number_of_scenarios: "int | None",
    first_scenario: int = 0,
) -> str:
    """Texto de configuration.txt con los valores por periodo reemplazados
    (MiningCapacity, MiningCost, ProcessingRate/Cost de ambos modos e
    Investment), sin tocar nada mas."""
    mining_capacity = ",".join(_format_number(o.mining_capacity) for o in options_per_period)
    mining_cost = ",".join(_format_number(o.mining_cost) for o in options_per_period)
    processing_rate = ",".join(_format_number(o.processing_rate) for o in options_per_period)
    processing_cost_a = ",".join(_format_number(o.processing_cost_a) for o in options_per_period)
    processing_cost_b = ",".join(_format_number(o.processing_cost_b) for o in options_per_period)
    investment = ",".join(_format_number(v) for v in investments)

    text = original_text
    text = _replace_scalar_line(text, "MiningCapacity", mining_capacity)
    text = _replace_scalar_line(text, "MiningCost", mining_cost)
    text = _replace_scalar_line(text, "Investment", investment)
    text = _replace_operational_mode(text, "1", processing_rate, processing_cost_a)
    text = _replace_operational_mode(text, "2", processing_rate, processing_cost_b)
    if number_of_scenarios is not None:
        text = _replace_scalar_line(text, "NumberOfScenarios", str(number_of_scenarios))
    if first_scenario != 0:
        text = _set_scalar_line(text, "FirstScenario", str(first_scenario))
    return text


def build_config_text(
    original_text: str,
    id_sequence: Sequence[str],
    table: "dict[str, CapacityOption]",
    number_of_scenarios: "int | None" = None,
    h_base: "str | None" = BASELINE_ID,
    first_scenario: int = 0,
) -> str:
    """configuration.txt con los valores del ID elegido en cada periodo."""
    options = [table[i] for i in id_sequence]
    return _config_with_lists(
        original_text, options, investments_for(id_sequence, table, h_base),
        number_of_scenarios, first_scenario,
    )


def build_static_config_text(
    original_text: str,
    id_name: str,
    table: "dict[str, CapacityOption]",
    number_of_scenarios: "int | None" = None,
) -> str:
    """Variante para un PLAN ESTATICO: el mismo ID en todos los periodos,
    con su inversion completa pagada una sola vez, en el periodo 0.

    OJO: sin capacidad previa (el default) esto es exactamente lo que da
    build_config_text() para una secuencia constante, asi que la funcion
    solo aporta algo cuando se corre con --base-id. Hoy no la llama nadie:
    su unico cliente era analysis/sweep_ids_scenarios.py, que no esta en
    este repo."""
    option = table[id_name]
    n = read_number_of_periods(original_text)
    investments = [option.investment] + [Decimal(0)] * (n - 1)
    return _config_with_lists(original_text, [option] * n, investments, number_of_scenarios)


# ============================================================================
# Corrida real de mineplan.
# ============================================================================

class CapacitySearchProblem:
    """Context manager de una corrida real: guarda configuration.txt al
    entrar, lo sobreescribe en cada evaluate() y lo restaura al salir, sea
    cual sea el motivo (fin normal, excepcion, Ctrl+C).

    Expone el espacio de busqueda por valor: `eligible_ids` (orden
    canonico), `values` {ID: h}, `h_base_value`, y `pool` (los elegibles
    ordenados de menor a mayor h, para algoritmos que piensan en indices:
    "subir de capacidad" == indice mayor)."""

    def __init__(
        self,
        number_of_scenarios: int = 1,
        h_column: str = DEFAULT_H_COLUMN,
        h_base: "str | None" = BASELINE_ID,
        first_scenario: int = 0,
    ):
        self.number_of_scenarios = number_of_scenarios
        self.first_scenario = first_scenario
        self.h_column = h_column
        self.h_base = h_base
        self.table = load_capacity_table()
        self.raw_table = load_raw_table()
        self.eligible_ids, self.values, self.h_base_value = eligible_pool(self.raw_table, h_column, h_base)
        self.pool = sorted(self.eligible_ids, key=lambda id_: (self.values[id_], id_))
        self._original_text: "str | None" = None
        self.number_of_periods: int = 0

    def __enter__(self) -> "CapacitySearchProblem":
        # configuration.txt es estado compartido y mutable: se reescribe en
        # cada evaluate(). Dos corridas en paralelo se pisarian la
        # configuracion y cada una calcularia el NPV de la secuencia de la
        # otra, SIN ningun error visible. El candado lo vuelve imposible en
        # vez de depender de recordarlo.
        #
        # Se usa flock y no "crear el archivo si no existe": flock lo libera
        # el SISTEMA OPERATIVO cuando el proceso muere, sea como sea (kill
        # -9, OOM-killer, corte de luz). Con un candado basado en la
        # existencia del archivo, una muerte dura dejaba el candado puesto y
        # en una tanda eso hacia fallar al instante a todos los
        # optimizadores siguientes.
        #
        # El archivo .lock queda en disco a proposito: lo que da la
        # exclusion es el flock sobre su inodo, no que el archivo exista.
        # Borrarlo al salir abriria una carrera (otro proceso podria tomar
        # el candado sobre un inodo nuevo mientras el viejo sigue tomado).
        self._lock_path = CONFIG_PATH.parent / (CONFIG_PATH.name + ".lock")
        self._lock_fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = os.read(self._lock_fd, 200).decode(errors="replace").strip()
            os.close(self._lock_fd)
            del self._lock_fd
            raise RuntimeError(
                f"Ya hay otra corrida en curso ({holder or 'sin datos'}).\n"
                "Las corridas comparten configuration.txt y no pueden solaparse: "
                "van en secuencia (./run_test.sh run_all), nunca en paralelo.\n"
                "Si crees que no hay ninguna viva, revisala con: pgrep -af optimizer_"
            ) from None

        os.truncate(self._lock_fd, 0)
        os.write(self._lock_fd, f"pid={os.getpid()} desde={datetime.now().isoformat(timespec='seconds')}\n".encode())

        try:
            self._original_text = CONFIG_PATH.read_text()
            self.number_of_periods = read_number_of_periods(self._original_text)
        except BaseException:
            os.close(self._lock_fd)
            del self._lock_fd
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self._original_text is not None:
                CONFIG_PATH.write_text(self._original_text)
        finally:
            # Cerrar el descriptor libera el flock; el archivo se deja.
            fd = getattr(self, "_lock_fd", None)
            if fd is not None:
                os.close(fd)
                del self._lock_fd

    def is_feasible(self, id_sequence: Sequence[str]) -> bool:
        return (
            len(id_sequence) == self.number_of_periods
            and all(id_ in self.values for id_ in id_sequence)
            and is_valid_sequence(id_sequence, self.values, self.h_base_value)
        )

    def apply_sequence(self, id_sequence: Sequence[str], number_of_scenarios: "int | None" = None) -> None:
        """Deja configuration.txt escrito para esta secuencia, SIN correr
        mineplan. Lo usa evaluate() antes de la corrida real, y tambien la
        validacion posterior, que necesita la configuracion de un plan (sus
        capacidades por periodo) para que el validador compruebe contra los
        limites correctos y no contra los del baseline."""
        if self._original_text is None:
            raise RuntimeError("CapacitySearchProblem debe usarse dentro de un 'with'")
        if not self.is_feasible(id_sequence):
            raise ValueError(
                f"Secuencia invalida (h no decreciente desde "
                f"{'cero' if self.h_base is None else f'h({self.h_base})'}, "
                f"largo {self.number_of_periods}): {id_sequence}"
            )
        scenarios = self.number_of_scenarios if number_of_scenarios is None else number_of_scenarios
        CONFIG_PATH.write_text(
            build_config_text(
                self._original_text, id_sequence, self.table,
                scenarios, self.h_base, self.first_scenario,
            )
        )

    def evaluate(self, id_sequence: Sequence[str]) -> "tuple[Decimal, Decimal]":
        """Escribe configuration.txt con esta secuencia y corre mineplan de
        verdad. Devuelve (npv, tiempo_computo). Lanza ValueError si la
        secuencia no es valida, sin gastar una corrida real."""
        self.apply_sequence(id_sequence)
        return executer.run_mineplan()


# ============================================================================
# Resultados (CSV).
# ============================================================================

#: Columnas del CSV de resultados de cada optimizador. Una fila por corrida
#: REAL de mineplan, escrita con flush inmediato (si la corrida se corta, no
#: se pierde lo ya evaluado).
RESULTS_COLUMNS = [
    "trial",                 # numero de corrida real, 1..N
    "timestamp",             # cuando termino esta corrida (ISO 8601 local)
    "ids",                   # secuencia evaluada, separada por ";"
    "investment_per_period",  # inversion incremental por periodo, ";"
    "number_of_scenarios",   # NumberOfScenarios usado
    "npv",                   # NPV que devolvio mineplan
    "computation_time",      # tiempo que reporta mineplan
    "wall_time_s",           # tiempo real de la evaluacion completa (incluye
                             # escribir configuration.txt y copiar sensor/)
    "elapsed_s",             # tiempo transcurrido desde el inicio de la corrida
    "best_npv_so_far",       # maximo acumulado: la curva de convergencia
    "n_distinct_so_far",     # secuencias distintas evaluadas hasta aqui; si
                             # crece mas lento que `trial`, hay corridas
                             # gastadas en secuencias repetidas
]


def open_results_csv(path: Path):
    """Abre (modo 'w') el CSV de resultados y devuelve (file, writer) con
    el encabezado ya escrito. El caller es responsable de cerrarlo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="")
    writer = csv.writer(f)
    writer.writerow(RESULTS_COLUMNS)
    return f, writer


# ============================================================================
# Herramientas compartidas por los algoritmos puros.
# ============================================================================

class CachedEvaluator:
    """Cache sobre una funcion objetivo inyectable: ninguna secuencia se
    evalua dos veces. objective_fn puede ser la corrida real de mineplan o
    una funcion sintetica de prueba; CachedEvaluator no distingue."""

    def __init__(self, objective_fn: Callable[[Sequence[str]], object]):
        self.objective_fn = objective_fn
        self.cache: "dict[tuple[str, ...], object]" = {}
        self.n_real_evaluations = 0

    def evaluate(self, sequence: Sequence[str]) -> object:
        key = tuple(sequence)
        if key in self.cache:
            return self.cache[key]
        result = self.objective_fn(key)
        self.cache[key] = result
        self.n_real_evaluations += 1
        return result

    def evaluated(self) -> "list[tuple[str, ...]]":
        return list(self.cache.keys())

    def __len__(self) -> int:
        return len(self.cache)


def initial_design(sequences: Sequence[Sequence[str]], n0: int, seed: int) -> "list[tuple[str, ...]]":
    """Diseno inicial compartido por BO-GP y COMBO: n0 secuencias validas
    al azar (semilla fija), con primeros IDs distintos entre si mientras
    alcancen; el resto se completa al azar. Determinista e invariante a
    permutar Ejemplo.csv si `sequences` viene de valid_sequences()."""
    rng = random.Random(seed)

    by_first_id: "dict[str, list[tuple[str, ...]]]" = {}
    for s in sequences:
        by_first_id.setdefault(s[0], []).append(tuple(s))

    first_ids = canonical_order(by_first_id.keys())
    rng.shuffle(first_ids)

    chosen: "list[tuple[str, ...]]" = []
    for first_id in first_ids:
        if len(chosen) >= n0:
            break
        candidates = by_first_id[first_id]
        chosen.append(candidates[rng.randrange(len(candidates))])

    if len(chosen) < n0:
        already_chosen = set(chosen)
        remaining = [tuple(s) for s in sequences if tuple(s) not in already_chosen]
        rng.shuffle(remaining)
        for s in remaining:
            if len(chosen) >= n0:
                break
            chosen.append(s)

    return chosen


# ============================================================================
# CLI comun de los optimizadores.
# ============================================================================

def cli_parser(description: str, trials_default: int = 20) -> argparse.ArgumentParser:
    """Parser con los flags que comparten todos los optimizadores. Cada
    optimizador puede agregarle los suyos (--n0, --acq-mode, etc.)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--trials", type=int, default=trials_default, help="Numero de corridas reales de mineplan (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0, help="Semilla para reproducibilidad (default: 0).")
    parser.add_argument("--scenarios", type=int, default=1, help="NumberOfScenarios a usar durante la busqueda (default: 1).")
    parser.add_argument("--scene-index", type=int, default=0, dest="scene_index",
                        help="Indice de la primera realizacion geologica a usar (FirstScenario, default: 0). "
                             "Con --scenarios 1 --scene-index K se evalua solo realizacionKK.txt.")
    parser.add_argument(
        "--h-column", type=str, default=DEFAULT_H_COLUMN,
        help=f"Columna de Ejemplo.csv usada como h para la restriccion de monotonia (default: {DEFAULT_H_COLUMN!r}).",
    )
    parser.add_argument(
        "--base-id", type=str, default=BASELINE_ID,
        help="ID de la capacidad YA construida y pagada antes del periodo 0: acota "
             "h(x[0]) >= h(base_id) y su inversion no se vuelve a cobrar. Si no se "
             "pasa (default) no hay capacidad previa: el periodo 0 elige libre entre "
             "todos los IDs y paga su inversion completa.",
    )
    parser.add_argument(
        "--run-id", type=str, default=None,
        help="Identificador de la ejecucion. Agrupa los CSV en "
             "resultados/runs/<run-id>/ para que no se sobreescriban entre "
             "corridas (default: fecha_hora_id<PID>).",
    )
    return parser


def _git_commit() -> "str | None":
    """Commit actual, para poder reproducir despues con que codigo se corrio."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _library_versions() -> "dict[str, str]":
    """Versiones de las librerias que cambian resultados entre maquinas."""
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "optuna", "optunahub",
                 "ConfigSpace", "smac"):
        try:
            versions[name] = importlib.metadata.version(name)
        except Exception:
            pass
    return versions


class RealRun:
    """Todo lo comun de la corrida real de un optimizador, en un solo
    context manager: abre el CSV de resultados, entra al
    CapacitySearchProblem (configuration.txt restaurado al salir) e imprime
    el encabezado.

    Cada ejecucion escribe en su propia carpeta, para no sobreescribir
    corridas anteriores:

        resultados/runs/<run_id>/resultados_<name>.csv   historico
        resultados/runs/<run_id>/metadata_<name>.json    contexto de la corrida
        resultados/resultados_<name>.csv                 copia de la ULTIMA

    run_id viene de --run-id, o se genera con fecha, hora y PID. run_test.sh
    run_all pasa el mismo a los seis optimizadores, asi que los CSV de una
    tanda quedan juntos y correlacionables con su carpeta de logs.

    Expone: problem, T, eligible_ids, values, h_base_value, pool, csv_path,
    run_id, run_dir; objective_fn(sequence) -> float (corre mineplan, loguea
    la fila y devuelve el NPV a MAXIMIZAR); valid_sequences() y
    neighbors_fn(x) con los --h-column/--base-id de la linea de comandos; y
    report(...) para el resumen final (llamarlo DENTRO del with, para no
    tapar un error de __enter__ con un NameError).
    """

    def __init__(self, name: str, args, title: "str | None" = None):
        self.name = name
        self.title = title if title is not None else name
        self.args = args
        self.run_id = getattr(args, "run_id", None) or (
            f"{datetime.now():%Y%m%d_%H%M%S}_id{os.getpid()}"
        )
        self.run_dir = RESULTS_DIR / "runs" / self.run_id
        self.csv_path = self.run_dir / f"resultados_{name}.csv"
        self.latest_csv_path = RESULTS_DIR / f"resultados_{name}.csv"
        self.metadata_path = self.run_dir / f"metadata_{name}.json"

        self._n_trial = 0       # intentos iniciados (incluye el que se corte)
        self._n_failed = 0      # fallos seguidos de mineplan
        self._n_completed = 0   # corridas que llegaron a escribir su fila
        self._seen: "set[tuple[str, ...]]" = set()
        self._best_npv: "Decimal | None" = None
        self._worst_npv: "Decimal | None" = None
        self._best_sequence: "tuple[str, ...] | None" = None
        self._started_at: "datetime | None" = None
        self._start_monotonic: float = 0.0
        #: Campos libres que el optimizador quiera dejar en los metadatos
        #: (p.ej. que sampler y codificacion uso). Se escriben tal cual.
        self.extra: "dict[str, object]" = {}

    # -- ciclo de vida -----------------------------------------------------

    @staticmethod
    def _raise_on_signal(signum, _frame):
        """Convierte SIGTERM/SIGHUP en SystemExit para que corran los
        context managers. Sin esto, un `kill` (o `pkill -f optimizer_`, que
        es como se para una tanda) mata Python de inmediato sin ejecutar los
        finally: configuration.txt se queda con los valores del ultimo
        trial, y como la corrida siguiente lo toma como su "original", la
        corrupcion se vuelve permanente."""
        raise SystemExit(128 + signum)

    def __enter__(self) -> "RealRun":
        self._prev_handlers = {}
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                self._prev_handlers[sig] = signal.signal(sig, self._raise_on_signal)
            except (ValueError, OSError):
                pass  # sin hilo principal o senal no soportada: se sigue igual

        self._started_at = datetime.now()
        self._start_monotonic = time.monotonic()
        scene_index = getattr(self.args, "scene_index", 0) or 0
        short_id = self.run_id.split("/")[-1] if "/" in self.run_id else self.run_id
        self.ui = console_ui.ConsolaOptimizador(
            self.title, self.args.trials,
            detalle=f"escenarios {self.args.scenarios} · escena {scene_index} · semilla {getattr(self.args,'seed','-')} · {short_id}",
        )
        self._csv_file, self._writer = open_results_csv(self.csv_path)
        try:
            self.problem = CapacitySearchProblem(
                number_of_scenarios=self.args.scenarios,
                h_column=self.args.h_column,
                h_base=self.args.base_id,
                first_scenario=scene_index,
            )
            self.problem.__enter__()
        except BaseException:
            self._csv_file.close()
            raise
        self.T = self.problem.number_of_periods
        self.eligible_ids = self.problem.eligible_ids
        self.values = self.problem.values
        self.h_base_value = self.problem.h_base_value
        self.pool = self.problem.pool
        if self.ui.lineas_limpias:
            print(f"Ejecucion: {self.run_id}")
            if self.args.base_id is None:
                print(f"IDs elegibles (sin capacidad previa, h={self.args.h_column!r}): {self.eligible_ids}")
            else:
                print(f"IDs elegibles (h={self.args.h_column!r} >= h({self.args.base_id!r})): {self.eligible_ids}")
            print(f"Periodos (NumberOfPeriods): {self.T}")
        self.ui.iniciar()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.ui.cerrar(f"{exc_type.__name__}: {exc}" if exc_type else "")
        # El orden importa: primero restaurar configuration.txt (lo mas
        # critico), despues cerrar el CSV, y recien entonces los metadatos y
        # la copia; un fallo escribiendo metadatos no debe dejar
        # configuration.txt modificado.
        try:
            self.problem.__exit__(exc_type, exc, tb)
        finally:
            try:
                self._csv_file.close()
            finally:
                try:
                    self._write_metadata(exc_type, exc)
                    # Solo se refresca la copia "ultima corrida" si esta
                    # corrida alcanzo a evaluar algo. Si falla antes del
                    # primer trial (mineplan ausente, --base-id malo, disco
                    # lleno), copiar un CSV con solo el encabezado borraria
                    # los resultados de la corrida anterior.
                    if self._n_completed > 0:
                        shutil.copy2(self.csv_path, self.latest_csv_path)
                    else:
                        print(
                            "Sin corridas completadas: se deja intacta "
                            f"{self.latest_csv_path}",
                            file=sys.stderr,
                        )
                except Exception as error:
                    print(f"Advertencia: no se pudo cerrar la ejecucion ({error})", file=sys.stderr)
                finally:
                    for sig, handler in getattr(self, "_prev_handlers", {}).items():
                        try:
                            signal.signal(sig, handler)
                        except (ValueError, OSError):
                            pass

    # -- evaluacion --------------------------------------------------------

    def _save_best_plan(self) -> None:
        """Copia el plan de bloques de la mejor secuencia vista hasta ahora,
        para poder validarlo despues con los escenarios no usados en la
        optimizacion. Guarda plan_<name>.txt (lo que consume
        ValidadorFramework2.py, por defecto sensor/result.txt) y
        period_results_<name>.csv. Si falla, solo avisa: perder la copia no
        justifica abortar una corrida de horas."""
        for origen, destino in (
            (executer.RESULTS_DIR / "result.txt", f"plan_{self.name}.txt"),
            (executer.RESULTS_DIR / "period_results.csv", f"period_results_{self.name}.csv"),
        ):
            try:
                if origen.exists():
                    shutil.copy2(origen, self.run_dir / destino)
            except Exception as error:
                print(f"Advertencia: no se pudo guardar {destino} ({error})", file=sys.stderr)

    def objective_fn(self, sequence: Sequence[str]) -> float:
        """Corre mineplan para `sequence`, registra la fila y devuelve el NPV
        como float a MAXIMIZAR. Cada llamada es una corrida real: los
        optimizadores que cachean no llegan aqui con una secuencia repetida.

        Si UNA evaluacion falla (mineplan se cae, se queda sin memoria), no
        se tumba el optimizador: se anota el fallo y se devuelve un valor
        muy malo, para que la busqueda siga y conserve lo encontrado hasta
        ahi. Un fallo sistematico (falta el binario) se propaga, porque
        seguir no tendria sentido."""
        # str() normaliza: ConfigSpace devuelve np.str_, que es subclase de
        # str pero se imprime como "np.str_('ID9')" en la consola y en los
        # reportes. Convertir aqui evita que el tipo de numpy se filtre.
        key = tuple(str(s) for s in sequence)
        self._n_trial += 1
        self.ui.comenzar_corrida(key)

        started = time.monotonic()
        try:
            npv, computation_time = self.problem.evaluate(sequence)
        except FileNotFoundError:
            self.ui.fallo_corrida(key, "falta mineplan o la configuracion")
            raise
        except (RuntimeError, ValueError) as error:
            self._n_trial -= 1          # no conto como corrida completada
            self._n_failed += 1
            self.ui.fallo_corrida(key, str(error))
            if self._n_failed >= MAX_FALLOS_SEGUIDOS and self._n_completed == 0:
                raise RuntimeError(
                    f"{self._n_failed} evaluaciones fallidas sin ninguna exitosa: "
                    f"se aborta {self.name}. Ultimo error: {error}"
                ) from error
            # Un valor FINITO y en la escala de los NPV ya vistos, nunca
            # -inf: BO-GP y COMBO normalizan la muestra antes de ajustar su
            # modelo, y un infinito vuelve NaN la media y la desviacion, lo
            # que mata el ajuste del proceso gaussiano. Devolver el peor
            # observado marca la secuencia como poco atractiva sin romper
            # nada; si aun no hay observaciones, 0.0.
            return float(self._worst_npv) if self._worst_npv is not None else 0.0
        self._n_failed = 0
        wall_time = time.monotonic() - started
        elapsed_s = time.monotonic() - self._start_monotonic

        self._seen.add(key)
        if self._worst_npv is None or npv < self._worst_npv:
            self._worst_npv = npv
        es_mejor = self._best_npv is None or npv > self._best_npv
        if es_mejor:
            self._best_npv, self._best_sequence = npv, key
            # sensor/ se sobreescribe en CADA evaluacion, asi que el plan de
            # bloques del mejor hay que guardarlo en el momento: si se
            # esperara al final ya estaria pisado por la ultima corrida, y
            # validarlo despues obligaria a repetir toda la busqueda.
            self._save_best_plan()

        investments = investments_for(sequence, self.problem.table, self.problem.h_base)
        self._writer.writerow([
            self._n_trial,
            datetime.now().isoformat(timespec="seconds"),
            ";".join(sequence),
            ";".join(_format_number(v) for v in investments),
            self.problem.number_of_scenarios,
            npv,
            computation_time,
            f"{wall_time:.1f}",
            f"{elapsed_s:.1f}",
            self._best_npv,
            len(self._seen),
        ])
        self._csv_file.flush()
        self._n_completed += 1

        self.ui.terminar_corrida(key, npv, wall_time, es_mejor)
        return float(npv)

    def valid_sequences(self) -> "list[tuple[str, ...]]":
        return valid_sequences(self.problem.raw_table, self.T, self.args.h_column, self.args.base_id)

    def neighbors_fn(self, sequence: Sequence[str]) -> "list[tuple[str, ...]]":
        return valid_neighbors(sequence, self.problem.raw_table, self.args.h_column, self.args.base_id)

    # -- cierre ------------------------------------------------------------

    def _write_metadata(self, exc_type=None, exc=None) -> None:
        """Contexto de la corrida, para poder reproducirla e interpretarla
        despues sin depender de lo que quedo en el log."""
        finished_at = datetime.now()
        duration = (finished_at - self._started_at).total_seconds() if self._started_at else None
        metadata = {
            "run_id": self.run_id,
            "method": self.name,
            "title": self.title,
            "started_at": self._started_at.isoformat(timespec="seconds") if self._started_at else None,
            "finished_at": finished_at.isoformat(timespec="seconds"),
            "duration_s": round(duration, 1) if duration is not None else None,
            "args": {k: v for k, v in sorted(vars(self.args).items())},
            "number_of_periods": getattr(self, "T", None),
            "h_column": self.args.h_column,
            "base_id": self.args.base_id,
            "eligible_ids": list(getattr(self, "eligible_ids", [])),
            "pool_by_capacity": list(getattr(self, "pool", [])),
            "n_real_runs": self._n_completed,
            "n_started_runs": self._n_trial,
            "n_distinct_sequences": len(self._seen),
            "n_wasted_runs": self._n_completed - len(self._seen),
            "n_failed_evaluations": self._n_failed,
            "best_sequence": list(self._best_sequence) if self._best_sequence else None,
            "best_npv": str(self._best_npv) if self._best_npv is not None else None,
            # Plan de bloques del mejor, para ValidadorFramework2.py --plan
            "best_plan_file": f"plan_{self.name}.txt" if (self.run_dir / f"plan_{self.name}.txt").exists() else None,
            "number_of_scenarios": self.args.scenarios,
            "scene_index": getattr(self.args, "scene_index", 0),
            "interrupted_by": None if exc_type is None else f"{exc_type.__name__}: {exc}",
            "git_commit": _git_commit(),
            "host": platform.node(),
            "python": platform.python_version(),
            "libraries": _library_versions(),
            "extra": self.extra,
        }
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    def report(self, best_sequence=None, best_npv=None, n_evaluated: "int | None" = None) -> None:
        """Resumen final. Si el optimizador informa su propio mejor y no
        coincide con lo que se midio en las corridas reales, lo avisa: seria
        un bug del algoritmo, no algo que haya que silenciar."""
        if best_sequence is not None and self._best_sequence is not None:
            if tuple(best_sequence) != self._best_sequence:
                print(
                    f"Advertencia: el mejor que informa {self.title} "
                    f"({tuple(best_sequence)}) no es el mejor NPV observado "
                    f"({self._best_sequence}, NPV={self._best_npv}).",
                    file=sys.stderr,
                )

        mostrada = self._best_sequence if best_sequence is None else tuple(str(s) for s in best_sequence)
        print(f"\n=== Mejor resultado ({self.title}) ===")
        print(f"Secuencia: {';'.join(mostrada) if mostrada else '-'}")
        print(f"NPV: {self._best_npv if best_npv is None else best_npv}")
        print(f"Corridas reales: {self._n_completed}")
        distinct = len(self._seen)
        if distinct != self._n_completed:
            print(f"Secuencias distintas: {distinct} "
                  f"({self._n_completed - distinct} corridas en secuencias repetidas)")
        elif n_evaluated is not None:
            print(f"Secuencias distintas: {distinct}")
        print(f"Resultados: {self.csv_path}")
        print(f"Metadatos:  {self.metadata_path}")
        print(f"Copia de la ultima corrida: {self.latest_csv_path}")
