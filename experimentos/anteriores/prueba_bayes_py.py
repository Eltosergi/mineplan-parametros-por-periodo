#!/usr/bin/env python3
"""Prueba de los 4 optimizadores bayesianos: 20 trials, N repeticiones.

Uso:
    ./experimentos/prueba_bayes.sh                               # 5 rep., semillas y escenas aleatorias
    ./experimentos/prueba_bayes.sh --seed random                 # igual que lo anterior
    ./experimentos/prueba_bayes.sh --seed 42                     # semilla fija, escena 0
    ./experimentos/prueba_bayes.sh --seed 1,2,3,4,5             # una semilla por repeticion
    ./experimentos/prueba_bayes.sh --seed 7,8,9 --repeticiones 3

    # Con escenas aleatorias (una diferente por repeticion, sin reemplazo):
    ./experimentos/prueba_bayes.sh --randomScene
    ./experimentos/prueba_bayes.sh --randomScene --repeticiones 20
    ./experimentos/prueba_bayes.sh --randomScene --CantScene 100 --repeticiones 20

    nohup ./experimentos/prueba_bayes.sh --randomScene --repeticiones 20 > bayes.out 2>&1 &
    tail -f bayes.out

Con --randomScene cada repeticion usa una realizacion geologica DISTINTA
(muestreo sin reemplazo del pool [0, CantScene-1]), igual que --seed random
muestrea semillas distintas. Los 4 optimizadores de cada repeticion usan la
MISMA escena aleatoria, para que sus resultados sean comparables.

Los cuatro metodos entran por run_test.sh:
    bo_gp         proceso gaussiano sobre scikit-learn, EI exhaustivo
    combo         kernel de difusion sobre producto de grafos (exhaustive)
    smac_directo  SMAC3 con ConfigSpace
    tpe_directo   TPE de Optuna

SECUENCIAL A PROPOSITO: los cuatro reescriben configuration.txt y un flock
impide que dos corran a la vez.
"""
import argparse
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

#: Tres niveles arriba: este script vive en experimentos/anteriores/.
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = PROJECT_DIR / "logs" / "bayes"
RUN_TEST = PROJECT_DIR / "run_test.sh"

METODOS = ["bo_gp", "combo", "smac_directo", "tpe_directo"]
N0_DEFAULT = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prueba de los 4 optimizadores bayesianos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--seed", default="random",
        help="'random', un entero fijo, o lista separada por comas (default: random)",
    )
    p.add_argument(
        "--repeticiones", type=int, default=5,
        help="Numero de repeticiones (default: 5)",
    )
    p.add_argument(
        "--trials", type=int, default=20,
        help="Trials por corrida de optimizador (default: 20)",
    )
    p.add_argument(
        "--randomScene", action="store_true",
        help=(
            "Selecciona una realizacion geologica DISTINTA por repeticion "
            "(muestreo sin reemplazo de [0, CantScene-1]). "
            "Los 4 optimizadores de cada repeticion comparten la misma escena. "
            "Las escenas quedan guardadas en logs/bayes/<tanda>_escenas.txt."
        ),
    )
    p.add_argument(
        "--CantScene", type=int, default=149, metavar="N",
        help=(
            "Tamano del pool para --randomScene: se muestrea de [0, N-1]. "
            "Debe ser >= repeticiones. (default: 149)"
        ),
    )
    return p.parse_args()


def resolve_seeds(seed_arg: str, repeticiones: int) -> "tuple[list[int], str]":
    """Devuelve (lista_de_semillas, modo)."""
    if seed_arg == "random":
        semillas = random.sample(range(1, 1_000_000), repeticiones)
        return semillas, "aleatorias"

    if "," in seed_arg:
        partes = [s.strip() for s in seed_arg.split(",")]
        for s in partes:
            if not s.isdigit():
                sys.exit(f"ERROR: '{s}' no es un entero.")
        semillas = [int(s) for s in partes]
        if len(semillas) != repeticiones:
            sys.exit(
                f"ERROR: --seed trae {len(semillas)} semillas pero se van a correr "
                f"{repeticiones} repeticiones.\n"
                f"       Pasa {repeticiones} separadas por coma, "
                f"o ajusta --repeticiones {len(semillas)}."
            )
        return semillas, "lista"

    if not seed_arg.isdigit():
        sys.exit(
            f"ERROR: --seed espera un entero, una lista separada por comas, "
            f"o 'random'; no '{seed_arg}'"
        )
    seed = int(seed_arg)
    return [seed] * repeticiones, "fija"


def resolve_scenes(randomScene: bool, CantScene: int, repeticiones: int) -> list[int]:
    """Devuelve la lista de scene_index, uno por repeticion.

    Con --randomScene: muestreo sin reemplazo de [0, CantScene-1], igual
    que las semillas. Sin --randomScene: siempre escena 0 (comportamiento
    anterior).
    """
    if not randomScene:
        return [0] * repeticiones
    if CantScene < repeticiones:
        sys.exit(
            f"ERROR: --CantScene {CantScene} < --repeticiones {repeticiones}. "
            f"No hay suficientes escenas distintas en el pool [0, {CantScene-1}]."
        )
    return random.sample(range(0, CantScene), repeticiones)


def extraer_npv(log_path: Path) -> str:
    """Ultima linea que empieza con 'NPV: ' en el log del optimizador."""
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
) -> bool:
    """Llama a run_test.sh para un metodo. Devuelve True si sale con codigo 0.

    Siempre usa --scenarios 1 (una sola realizacion); --scene-index elige
    cual de las realizaciones geologicas disponibles se usa.
    stdout al log; stderr heredado al terminal para la vista animada.
    """
    if metodo == "combo":
        pos = [str(trials), str(seed), str(N0_DEFAULT), "exhaustive"]
    elif metodo == "bo_gp":
        pos = [str(trials), str(seed), str(N0_DEFAULT)]
    else:
        pos = [str(trials), str(seed)]

    cmd = (
        ["bash", str(RUN_TEST), metodo]
        + pos
        + ["--scenarios", "1", "--scene-index", str(scene_index), "--run-id", run_id]
    )

    with log_path.open("w") as fh:
        result = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR)
    return result.returncode == 0


def main() -> None:
    args = parse_args()

    if args.repeticiones < 1:
        sys.exit("ERROR: --repeticiones debe ser >= 1")
    if args.CantScene < 1:
        sys.exit("ERROR: --CantScene debe ser >= 1")

    semillas, modo_seed = resolve_seeds(args.seed, args.repeticiones)
    escenas = resolve_scenes(args.randomScene, args.CantScene, args.repeticiones)

    tanda = f"bayes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    semillas_path = LOGS_DIR / f"{tanda}_semillas.txt"
    semillas_path.write_text("\n".join(str(s) for s in semillas) + "\n")

    if args.randomScene:
        escenas_path = LOGS_DIR / f"{tanda}_escenas.txt"
        escenas_path.write_text("\n".join(str(e) for e in escenas) + "\n")

    mineplan = PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan"
    if not mineplan.exists():
        print("AVISO: falta Optimizer_3.1_FV/mineplan. Corre ./build_linux.sh", file=sys.stderr)

    # ------------------------------------------------------------------ header
    print(f"### tanda        : {tanda}")
    print(f"### semillas     : {' '.join(str(s) for s in semillas)}   ({modo_seed})")
    print(f"###                -> {semillas_path}")

    if args.randomScene:
        print(f"### escenas      : {escenas}   (aleatorias, pool [0, {args.CantScene-1}])")
        print(f"###                -> {escenas_path}")
    else:
        print(f"### escena       : 0   (fija, escena por defecto)")

    print(f"### repeticiones : {args.repeticiones}   ·   trials: {args.trials}")
    print(f"### corridas     : 4 metodos x {args.repeticiones} repeticiones = {4 * args.repeticiones}")

    if modo_seed == "fija" and args.repeticiones > 1:
        print("###")
        print(
            f"### AVISO: una sola semilla repetida {args.repeticiones} veces con la misma escena "
            f"da {args.repeticiones} corridas IDENTICAS."
        )
        print("###        Para medir dispersion usa --seed random o --randomScene.")
    print()

    # ------------------------------------------------------------------ bucle
    ok = 0
    fallos = 0
    vistas: "dict[tuple[int, int], int]" = {}

    for i, (seed, scene) in enumerate(zip(semillas, escenas), 1):
        # Todos los resultados de esta tanda van bajo resultados/runs/{tanda}/.
        # Dentro, una subcarpeta por (semilla, escena); si la combinacion se
        # repite (p.ej. semilla fija + escena fija) se desambigua con _r{i}.
        base_key = (seed, scene)
        if base_key in vistas:
            vistas[base_key] += 1
            run_id = f"{tanda}/s{seed}_sc{scene}_r{i}"
        else:
            vistas[base_key] = 1
            run_id = f"{tanda}/s{seed}_sc{scene}"

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"######## repeticion {i}/{args.repeticiones}  semilla {seed}  escena {scene}  ({ts})")

        for metodo in METODOS:
            suffix = run_id[len("bayes_"):]
            log_path = LOGS_DIR / f"{metodo}_{suffix}.log"
            t0 = time.monotonic()
            exito = run_metodo(metodo, args.trials, seed, scene, run_id, log_path)
            elapsed = int(time.monotonic() - t0)

            if exito:
                npv = extraer_npv(log_path)
                print(f"    {metodo}  OK  {elapsed}s  NPV={npv}")
                ok += 1
            else:
                print(f"    {metodo}  FALLO  {elapsed}s  -> {log_path}")
                fallos += 1

    print()
    print(f"### terminado: {ok} correctas, {fallos} con fallo")
    print(f"### resultados: resultados/runs/{tanda}/")
    print(f"### logs      : {LOGS_DIR}/")
    sys.exit(0 if fallos == 0 else 1)


if __name__ == "__main__":
    main()
