#!/usr/bin/env python3
"""TPE vs Random Search vs GridSearch, tanda larga de fin de semana.

LOS PRESUPUESTOS NO SON REDONDOS A PROPOSITO
--------------------------------------------
GridSearch enumera el producto cartesiano de k niveles sobre T periodos y
filtra las secuencias invalidas, asi que su tamano solo puede ser
C(k+T-1, T): 6, 21, 56, 126, 252, 462... Elige la rejilla mas fina que QUEPA
en el presupuesto, de modo que con 200 trials evalua 126 y con 20 evalua 6.
Compararlo contra metodos que si gastan sus 200 seria amanado en su contra.

Con presupuestos 21, 56, 126 y 252 la rejilla cae justa y los tres gastan
exactamente lo mismo.

UNA CORRIDA LARGA EN VEZ DE CUATRO
----------------------------------
TPE y Random reproducen sus prefijos: los primeros N trials de una corrida
larga son identicos a una corrida de N (verificado en 50 de 50 combinaciones
comparando las tandas de 20 y 60 trials). Por eso basta una corrida de 252 y
los cortes se leen del CSV. GridSearch NO cumple eso -su rejilla depende del
presupuesto-, asi que se corre una vez por cada presupuesto.

GridSearch tampoco usa semilla: es determinista. Correrlo con 20 semillas
daria 20 copias identicas, asi que va una sola vez por escenario.

Para confirmar que el prefijo se sostiene tambien a 252, se corre al final un
grupo de control de TPE y Random a 21 trials sobre unas pocas combinaciones.

Uso:
    ./experimentos/prueba_masiva.sh
    ./experimentos/prueba_masiva.sh --horas-max 55
    ./experimentos/prueba_masiva.sh --solo largas      (o: rejilla, control)

Es REANUDABLE: salta las corridas cuyo CSV ya existe. Si se corta, relanzalo.
"""
import argparse
import csv
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

#: Tres niveles arriba: este script vive en experimentos/anteriores/.
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
RUN_TEST = PROJECT_DIR / "run_test.sh"
RUNS_DIR = PROJECT_DIR / "resultados" / "runs"
LOGS_DIR = PROJECT_DIR / "logs" / "masiva"

ESCENARIOS = [9, 47, 64, 106, 117]
SEMILLAS = [42, 137, 271, 404, 519, 613, 728, 853, 967, 1024,
            1111, 1234, 1500, 1777, 2023, 2222, 2500, 2718, 3141, 3333]
PRESUPUESTOS = [21, 56, 126, 252]      # tamanos exactos de rejilla
PRESUPUESTO_LARGO = max(PRESUPUESTOS)
SEMILLAS_CONTROL = SEMILLAS[:3]

#: metodo -> (nombre del CSV, usa semilla)
METODOS = {
    "tpe_directo":    ("tpe",        True),
    "random_directo": ("random_search", True),
    "gridsearch":     ("gridsearch", False),
}


def args_cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--horas-max", type=float, default=58.0,
                   help="Para limpio al llegar a estas horas (default: %(default)s).")
    p.add_argument("--solo", default="largas,rejilla,control",
                   help="Bloques a correr: largas, rejilla, control.")
    p.add_argument("--escenarios", default=",".join(map(str, ESCENARIOS)))
    p.add_argument("--semillas", default=",".join(map(str, SEMILLAS)))
    p.add_argument("--extra", default="", help="Flags extra para los optimizadores.")
    return p.parse_args()


class Reloj:
    def __init__(self, horas_max):
        self.t0 = time.monotonic()
        self.limite = horas_max * 3600

    def queda(self):
        return self.limite - (time.monotonic() - self.t0)

    def agotado(self):
        return self.queda() <= 0

    def texto(self):
        t = int(time.monotonic() - self.t0)
        return f"{t//3600}h {(t%3600)//60:02d}m"


def ya_esta(run_id, csv_name, trials):
    """Reanudable: salta lo que ya tiene un CSV completo."""
    f = RUNS_DIR / run_id / f"resultados_{csv_name}.csv"
    if not f.exists():
        return False
    try:
        with f.open() as fh:
            return sum(1 for _ in csv.DictReader(fh)) >= trials
    except OSError:
        return False


def corre(metodo, trials, seed, escenario, run_id, extra):
    csv_name, _ = METODOS[metodo]
    if ya_esta(run_id, csv_name, trials):
        print(f"    {metodo:15s} ya estaba, se salta")
        return None
    pos = [str(trials)] + ([str(seed)] if seed is not None else [])
    cmd = (["bash", str(RUN_TEST), metodo] + pos
           + ["--scenarios", "1", "--scene-index", str(escenario), "--run-id", run_id]
           + extra)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log = LOGS_DIR / f"{run_id}_{metodo}.log"
    t0 = time.monotonic()
    with log.open("w") as fh:
        rc = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR).returncode
    d = int(time.monotonic() - t0)
    print(f"    {metodo:15s} {'OK   ' if rc == 0 else 'FALLO'} {d//60:3d}m {d%60:02d}s")
    return rc == 0


def main():
    a = args_cli()
    escenarios = [int(x) for x in a.escenarios.split(",")]
    semillas = [int(x) for x in a.semillas.split(",")]
    extra = shlex.split(a.extra) if a.extra else []
    bloques = {b.strip() for b in a.solo.split(",")}
    reloj = Reloj(a.horas_max)

    # Los DOS binarios: sin mineflow, mineplan arranca y falla a mitad,
    # dejando configuration.txt reescrito.
    for b in (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan",
              PROJECT_DIR / "MineFlow" / "mineflow"):
        if not b.exists():
            sys.exit(f"ERROR: falta {b.relative_to(PROJECT_DIR)}. Corre ./build_linux.sh")

    n_largas = len(escenarios) * len(semillas) * 2
    n_rejilla = len(escenarios) * len(PRESUPUESTOS)
    n_control = len(escenarios) * len(SEMILLAS_CONTROL) * 2
    evals = (len(escenarios)*len(semillas)*PRESUPUESTO_LARGO*2
             + len(escenarios)*sum(PRESUPUESTOS)
             + len(escenarios)*len(SEMILLAS_CONTROL)*21*2)
    print(f"### inicio {datetime.now():%F %T}   limite {a.horas_max} h "
          f"(hasta {datetime.now()+timedelta(hours=a.horas_max):%F %T})")
    print(f"### escenarios: {escenarios}")
    print(f"### semillas  : {len(semillas)}")
    print(f"### corridas  : {n_largas} largas + {n_rejilla} de rejilla + {n_control} de control")
    print(f"### evaluaciones de mineplan: {evals:,}".replace(",", "."))
    print(f"### estimado a 3,1 s cada una: {evals*3.1/3600:.1f} h")
    print(f"### bloques   : {sorted(bloques)}\n")

    ok = fallos = 0

    # --- largas: TPE y Random a 252, de donde salen los cuatro cortes
    if "largas" in bloques:
        print("################ LARGAS · TPE y Random a 252 trials")
        for e in escenarios:
            for s in semillas:
                if reloj.agotado():
                    print("### limite de tiempo alcanzado"); break
                run_id = f"mas_sc{e}_s{s}"
                print(f"  esc {e} semilla {s}   [{reloj.texto()}]")
                for m in ("tpe_directo", "random_directo"):
                    r = corre(m, PRESUPUESTO_LARGO, s, e, run_id, extra)
                    if r is True: ok += 1
                    elif r is False: fallos += 1
            if reloj.agotado(): break

    # --- rejilla: GridSearch, una vez por escenario y presupuesto (no usa semilla)
    if "rejilla" in bloques and not reloj.agotado():
        print("\n################ REJILLA · GridSearch por presupuesto")
        for e in escenarios:
            for b in PRESUPUESTOS:
                if reloj.agotado():
                    print("### limite de tiempo alcanzado"); break
                run_id = f"grid_sc{e}_b{b}"
                print(f"  esc {e} presupuesto {b}   [{reloj.texto()}]")
                r = corre("gridsearch", b, None, e, run_id, extra)
                if r is True: ok += 1
                elif r is False: fallos += 1
            if reloj.agotado(): break

    # --- control: confirma que el prefijo de 21 coincide con el de la larga
    if "control" in bloques and not reloj.agotado():
        print("\n################ CONTROL · prefijo a 21 trials")
        for e in escenarios:
            for s in SEMILLAS_CONTROL:
                if reloj.agotado(): break
                run_id = f"ctl_sc{e}_s{s}"
                print(f"  esc {e} semilla {s}   [{reloj.texto()}]")
                for m in ("tpe_directo", "random_directo"):
                    r = corre(m, 21, s, e, run_id, extra)
                    if r is True: ok += 1
                    elif r is False: fallos += 1
            if reloj.agotado(): break

    print(f"\n################ terminado {datetime.now():%F %T} · {reloj.texto()}")
    print(f"### {ok} corridas nuevas, {fallos} con fallo")
    print("### resultados: resultados/runs/{mas_*, grid_*, ctl_*}")
    if reloj.agotado():
        print("### SE CORTO POR TIEMPO. Relanzalo: salta lo ya hecho y sigue.")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
