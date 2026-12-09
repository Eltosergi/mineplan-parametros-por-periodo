#!/usr/bin/env python3
"""Comparacion de 4 optimizadores bayesianos sobre 5 realizaciones geologicas.

Para cada realizacion (FirstScenario=K, NumberOfScenarios=1) corre los
4 metodos con la misma lista de 10 semillas y 20 trials. Al final imprime
una tabla resumen por escenario: promedio del mejor VAN a las 20 evaluaciones
y tiempo promedio por corrida.

Uso:
    ./experimentos/prueba_escenarios.sh
    ./experimentos/prueba_escenarios.sh --scenes 1,5,10,20,30
    ./experimentos/prueba_escenarios.sh --seeds 7,42,123,456,789,1000,2000,3000,4000,5000
    ./experimentos/prueba_escenarios.sh --trials 20 --scenes 0,1,2,3,4

    nohup ./experimentos/prueba_escenarios.sh > escenarios.out 2>&1 &
    tail -f escenarios.out
"""
import argparse
import csv
import random
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_DIR / "logs" / "escenarios"
RUNS_DIR = PROJECT_DIR / "resultados" / "runs"
RUN_TEST = PROJECT_DIR / "run_test.sh"

METODOS = ["bo_gp", "combo", "smac_directo", "tpe_directo"]
METODO_LABEL = {
    "bo_gp": "BO-GP",
    "combo": "COMBO",
    "smac_directo": "SMAC3",
    "tpe_directo": "TPE",
}
N0_DEFAULT = 5
# Semillas por defecto: 10 distintas, fijas para reproducibilidad
DEFAULT_SEEDS = [42, 137, 271, 404, 519, 613, 728, 853, 967, 1024]
# Numero de realizaciones geologicas disponibles (realizacion00..realizacion99 + mas)
MAX_SCENE_INDEX = 149


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Comparacion de optimizadores en 5 realizaciones geologicas.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--scenes", default=None,
        help=(
            "Indices de realizacion geologica separados por coma, p.ej. '1,5,10,20,30'. "
            "Default: 5 indices aleatorios de [1..149] (distinto de la realizacion 0, "
            "que es la que se ha probado hasta ahora)."
        ),
    )
    p.add_argument(
        "--seeds", default=None,
        help=(
            "10 semillas separadas por coma. "
            f"Default: {','.join(str(s) for s in DEFAULT_SEEDS)}"
        ),
    )
    p.add_argument(
        "--trials", type=int, default=20,
        help="Trials por corrida de optimizador (default: 20)",
    )
    p.add_argument(
        "--extra", default="",
        help=(
            "Flags que se pasan tal cual a cada optimizador, entre comillas. "
            "P.ej. --extra '--base-id ID3' para correr con capacidad previa, o "
            "--extra '--scenarios 5'. Se aplican a los cuatro metodos por igual."
        ),
    )
    p.add_argument(
        "--prefijo", default="esc",
        help=(
            "Prefijo del run_id y de los logs: <prefijo>_sc<escenario>_s<semilla>. "
            "Cambialo para no pisar una tanda anterior, que es lo que pasaria al "
            "repetir el experimento con los mismos escenarios y semillas "
            "(default: %(default)s)."
        ),
    )
    return p.parse_args()


def resolve_scenes(scenes_arg: "str | None") -> list[int]:
    if scenes_arg is None:
        indices = random.sample(range(1, MAX_SCENE_INDEX + 1), 5)
        return sorted(indices)
    partes = [s.strip() for s in scenes_arg.split(",")]
    for s in partes:
        if not s.isdigit():
            sys.exit(f"ERROR: '{s}' no es un entero valido para --scenes")
    result = [int(s) for s in partes]
    if len(result) != 5:
        sys.exit(f"ERROR: --scenes debe tener exactamente 5 indices (se recibieron {len(result)})")
    for idx in result:
        if idx < 0 or idx > MAX_SCENE_INDEX:
            sys.exit(f"ERROR: indice de escena {idx} fuera de rango [0, {MAX_SCENE_INDEX}]")
    return result


def resolve_seeds(seeds_arg: "str | None") -> list[int]:
    if seeds_arg is None:
        return DEFAULT_SEEDS
    partes = [s.strip() for s in seeds_arg.split(",")]
    for s in partes:
        if not s.isdigit():
            sys.exit(f"ERROR: '{s}' no es un entero valido para --seeds")
    semillas = [int(s) for s in partes]
    if len(semillas) != 10:
        sys.exit(f"ERROR: --seeds debe tener exactamente 10 semillas (se recibieron {len(semillas)})")
    return semillas


def extraer_npv(log_path: Path) -> str:
    try:
        texto = log_path.read_text(errors="replace")
        matches = re.findall(r"^NPV: (.+)$", texto, re.MULTILINE)
        return matches[-1].strip() if matches else "?"
    except OSError:
        return "?"


def run_metodo(
    metodo: str,
    trials: int,
    seed: int,
    scene_index: int,
    run_id: str,
    log_path: Path,
    extra: "list[str]" = (),
) -> bool:
    """Llama a run_test.sh con --scenarios 1 --scene-index K."""
    if metodo == "combo":
        pos = [str(trials), str(seed), str(N0_DEFAULT), "exhaustive"]
    elif metodo == "bo_gp":
        pos = [str(trials), str(seed), str(N0_DEFAULT)]
    else:
        pos = [str(trials), str(seed)]

    cmd = (
        ["bash", str(RUN_TEST), metodo]
        + pos
        + [
            "--scenarios", "1",
            "--scene-index", str(scene_index),
            "--run-id", run_id,
        ]
        + list(extra)
    )
    with log_path.open("w") as fh:
        result = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR)
    return result.returncode == 0


def leer_mejor_npv_y_tiempo(run_id: str, metodo: str) -> "tuple[float | None, float | None]":
    """Lee el CSV de resultados y devuelve (mejor_npv_trial_20, tiempo_total_s)."""
    csv_path = RUNS_DIR / run_id / f"resultados_{metodo}.csv"
    if not csv_path.exists():
        return None, None
    try:
        with csv_path.open() as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return None, None
        # mejor NPV a las 20 evaluaciones: last row's best_npv_so_far
        mejor = float(rows[-1]["best_npv_so_far"])
        # tiempo total: elapsed_s de la ultima fila (transcurrido desde el inicio)
        if "elapsed_s" in rows[-1] and rows[-1]["elapsed_s"] not in ("", "?"):
            total_s = float(rows[-1]["elapsed_s"])
        else:
            # fallback: suma de wall_time_s
            total_s = sum(float(r["wall_time_s"]) for r in rows if r.get("wall_time_s") not in ("", "?"))
        return mejor, total_s
    except (KeyError, ValueError, OSError):
        return None, None


def imprimir_resumen(
    scenes: list[int],
    semillas: list[int],
    resultados: "dict[tuple[int,str,int], tuple[bool, float | None, float | None]]",
) -> None:
    """Tabla resumen por escenario: promedio best-NPV y tiempo promedio."""
    print()
    print("=" * 78)
    print("RESUMEN POR ESCENARIO")
    print("=" * 78)

    anchos = [8, 10, 18, 18]
    encabezado = f"{'Escena':>8}  {'Metodo':<10}  {'Prom.mejor VAN':>18}  {'Tiempo prom.(s)':>18}"
    print(encabezado)
    print("-" * 78)

    for scene in scenes:
        for metodo in METODOS:
            npvs = []
            tiempos = []
            for seed in semillas:
                ok, npv, t = resultados.get((scene, metodo, seed), (False, None, None))
                if ok and npv is not None:
                    npvs.append(npv)
                if ok and t is not None:
                    tiempos.append(t)
            prom_npv = f"{sum(npvs)/len(npvs):>18,.0f}" if npvs else f"{'N/A':>18}"
            prom_t   = f"{sum(tiempos)/len(tiempos):>18.1f}" if tiempos else f"{'N/A':>18}"
            label = METODO_LABEL.get(metodo, metodo)
            print(f"{scene:>8}  {label:<10}  {prom_npv}  {prom_t}")
        print("-" * 78)


def main() -> None:
    args = parse_args()
    scenes = resolve_scenes(args.scenes)
    semillas = resolve_seeds(args.seeds)

    tanda = f"esc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan").exists():
        print("AVISO: falta Optimizer_3.1_FV/mineplan. Corre ./build_linux.sh", file=sys.stderr)

    print(f"### tanda     : {tanda}")
    print(f"### escenas   : {scenes}")
    print(f"### semillas  : {semillas}")
    print(f"### trials    : {args.trials}")
    print(f"### corridas  : {len(scenes)} escenas × {len(semillas)} semillas × 4 metodos = {len(scenes)*len(semillas)*4}")
    print()

    # resultados[(scene, metodo, seed)] = (ok, mejor_npv, tiempo_s)
    resultados: "dict[tuple[int,str,int], tuple[bool, float | None, float | None]]" = {}
    extra = shlex.split(args.extra) if args.extra else []
    if extra:
        print(f"### flags extra para los optimizadores: {' '.join(extra)}")

    ok_total = 0
    fallos_total = 0

    for scene in scenes:
        print(f"######## escena {scene}  ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")

        for seed in semillas:
            run_id = f"{args.prefijo}_sc{scene}_s{seed}"
            print(f"  ### semilla {seed}  run_id={run_id}")

            for metodo in METODOS:
                log_path = LOGS_DIR / f"{args.prefijo}_{metodo}_sc{scene}_s{seed}.log"
                t0 = time.monotonic()
                exito = run_metodo(metodo, args.trials, seed, scene, run_id,
                                   log_path, extra)
                elapsed = int(time.monotonic() - t0)

                if exito:
                    npv = extraer_npv(log_path)
                    mejor_npv, tiempo_s = leer_mejor_npv_y_tiempo(run_id, metodo)
                    resultados[(scene, metodo, seed)] = (True, mejor_npv, tiempo_s)
                    print(f"      {METODO_LABEL.get(metodo, metodo):<8}  OK  {elapsed}s  NPV={npv}")
                    ok_total += 1
                else:
                    resultados[(scene, metodo, seed)] = (False, None, None)
                    print(f"      {METODO_LABEL.get(metodo, metodo):<8}  FALLO  {elapsed}s  -> {log_path}")
                    fallos_total += 1

        print()

    imprimir_resumen(scenes, semillas, resultados)

    print()
    print(f"### terminado: {ok_total} correctas, {fallos_total} con fallo")
    print(f"### resultados: {RUNS_DIR}/esc_sc<escena>_s<semilla>/")
    print(f"### logs      : {LOGS_DIR}/")
    sys.exit(0 if fallos_total == 0 else 1)


if __name__ == "__main__":
    main()
