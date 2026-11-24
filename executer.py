#!/usr/bin/env python3
"""Corre el optimizador (mineplan) y entrega el resultado final como numeros.

Este repo compila el mineplan de Optimizer_3.1_FV, que publica el resultado
por stdout en dos lineas ("Optimized Solution NPV:" y "Computation Time:"),
no por un pipe binario. El stdout tambien trae miles de lineas de avance en
C++ (los logs del barrido pesan 8-14 MB por corrida), asi que aca se lee en
streaming y se descarta todo salvo esas dos lineas: con cientos de
evaluaciones por corrida de optimizador, acumular el stdout completo en
memoria no es opcion.

MINEPLAN_VERBOSE=1 reenvia todo el stdout a la salida de este proceso, para
depurar el optimizador en C++.
"""
import os
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
# Directorio de trabajo obligatorio del binario: abre mineblocks/,
# configuration/, dataForUPL/, sensor/ y llama a ../MineFlow/mineflow con
# rutas relativas a esta carpeta.
FRAMEWORK_DIR = PROJECT_DIR / "Optimizer_3.1_FV"
MINEPLAN = FRAMEWORK_DIR / "mineplan"
MINEFLOW = PROJECT_DIR / "MineFlow" / "mineflow"
DEFAULT_CONFIG = FRAMEWORK_DIR / "configuration" / "configuration.txt"
#: Copia de las salidas de la ultima corrida (sensor/result.txt y
#: sensor/period_results.csv), fuera de la carpeta del binario.
RESULTS_DIR = PROJECT_DIR / "sensor"

NPV_PATTERN = re.compile(r"Optimized Solution NPV:\s*(-?[0-9.]+)")
TIME_PATTERN = re.compile(r"Computation Time:\s*(-?[0-9.]+)")


def _scan_output(stream, verbose: bool) -> "tuple[str | None, str | None]":
    """Lee el stdout de mineplan linea por linea y se queda solo con el NPV y
    el tiempo. Se queda con la ULTIMA aparicion de cada uno, igual que el
    `tail -1` del barrido."""
    npv = time_s = None
    for line in stream:
        if verbose:
            sys.stdout.write(line)
        match = NPV_PATTERN.search(line)
        if match:
            npv = match.group(1)
            continue
        match = TIME_PATTERN.search(line)
        if match:
            time_s = match.group(1)
    return npv, time_s


def run_mineplan(config_path: "Path | str | None" = None) -> "tuple[Decimal, Decimal]":
    """Corre mineplan y devuelve (npv, tiempo_computo) leidos de su salida."""
    config_path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG

    if not MINEPLAN.exists():
        raise FileNotFoundError(
            f"No se encontro el ejecutable {MINEPLAN}. Corre primero ./build_linux.sh"
        )
    if not MINEFLOW.exists():
        raise FileNotFoundError(
            f"No se encontro el ejecutable {MINEFLOW}. Corre primero ./build_linux.sh"
        )
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontro el archivo de configuracion {config_path}")

    verbose = os.environ.get("MINEPLAN_VERBOSE") == "1"

    # El stderr se hereda a proposito: si mineplan falla, el mensaje tiene que
    # llegar al log del optimizador.
    proc = subprocess.Popen(
        [str(MINEPLAN), str(config_path)],
        cwd=FRAMEWORK_DIR,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        npv_text, time_text = _scan_output(proc.stdout, verbose)
    finally:
        proc.stdout.close()

    returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"mineplan termino con codigo {returncode}")

    RESULTS_DIR.mkdir(exist_ok=True)
    for f in (FRAMEWORK_DIR / "sensor").glob("*"):
        if f.is_file():
            shutil.copy2(f, RESULTS_DIR / f.name)

    if npv_text is None:
        raise RuntimeError(
            "mineplan termino bien pero no se encontro 'Optimized Solution NPV:' en su salida"
        )
    if time_text is None:
        raise RuntimeError(
            "mineplan termino bien pero no se encontro 'Computation Time:' en su salida"
        )

    # Decimal(str(x)) y no Decimal(float): se toman los digitos que mineplan
    # imprimio, no la cola binaria del double. De ahi en adelante toda
    # operacion con estos valores es aritmetica decimal exacta.
    return Decimal(npv_text), Decimal(time_text)
