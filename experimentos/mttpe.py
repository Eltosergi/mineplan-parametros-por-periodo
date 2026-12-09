#!/usr/bin/env python3
"""MTTPE · TPE a 200 trials: hasta dónde llega con presupuesto largo.

    7 escenarios x 50 semillas x 200 trials = 70.000 evaluaciones, ~57 h.

QUE PREGUNTA RESPONDE
---------------------
La tanda del fin de semana dejo abierta una sola cosa. Con 60 trials TPE
acierta el optimo exacto en el 60,9 % de las corridas, y al extrapolar, dos
modelos daban respuestas distintas: la recta decia 100 % con ~100
evaluaciones y el de riesgo constante, 76,5 % con 100 y 99 % recien con
341. Ninguno estaba validado fuera de 60. Con 200 trials el rango medido
cubre de sobra el punto donde los dos modelos se separan.

MISMOS ESCENARIOS Y MISMAS SEMILLAS QUE LA TANDA DEL FINDE
----------------------------------------------------------
No es un detalle de comodidad: es lo que hace que las dos tandas se puedan
unir en una sola curva. TPE reproduce sus prefijos, asi que con el mismo
escenario y la misma semilla los primeros 60 trials de estas corridas son
IDENTICOS a los de aquellas. Eso permite dos cosas:

  - Verificar antes de creerle nada: si el trial 60 no coincide con el de
    la tanda vieja, algo cambio en el entorno y hay que averiguar que.
  - Extender la medicion de 60 a 200 sobre exactamente las mismas 350
    corridas, sin mezclar poblaciones distintas.

Los escenarios van del mas dificil al menos, por la proporcion de semillas
que ya aciertan con 60 trials, para que un corte prematuro deje hecho lo
que mas informa:

    esc 117   11/50      esc   9   29/50      esc  64   50/50
    esc  47   19/50      esc 106   35/50      esc  11   50/50
    esc  70   19/50

El 11 y el 64 van al final a proposito: con 60 trials ya aciertan 50/50,
asi que son los unicos que no agregan nada y los primeros que se pueden
sacrificar.

NO HAY FASE DE ENUMERACION
--------------------------
Los 7 optimos exactos ya estan en resultados/runs/enum_sc*, de la tanda
anterior. Son 13,8 h que no hay que repetir: el espacio de un escenario no
cambia entre tandas.

Uso:
    ./experimentos/mttpe.sh --dry-run          (los comandos, sin evaluar)
    ./experimentos/mttpe.sh --smoke            (6 evaluaciones reales, ~20 s)
    ./experimentos/mttpe.sh

Reanudable: salta lo que ya tenga su CSV completo.
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RUN_TEST = PROJECT_DIR / "run_test.sh"
RUNS_DIR = PROJECT_DIR / "resultados" / "runs"
LOGS_DIR = PROJECT_DIR / "logs" / "mttpe"

#: Los cinco con margen, ordenados del mas dificil al menos. El orden
#: importa: si la tanda se corta, lo que quede hecho es lo que mas informa.
ESCENARIOS = [117, 47, 70, 9, 106, 64, 11]
TRIALS = 200
N_SEMILLAS = 50

#: Las mismas 50 de la tanda del finde, en el mismo orden. Las 20 primeras
#: vienen a su vez de las tandas anteriores.
SEMILLAS = [42, 137, 271, 404, 519, 613, 728, 853, 967, 1024,
            1111, 1234, 1500, 1777, 2023, 2222, 2500, 2718, 3141, 3333]
SEMILLAS += [4000 + 97 * i for i in range(N_SEMILLAS - len(SEMILLAS))]

METODO = "tpe_directo"
CSV_NAME = "tpe"
PREFIJO = "mttpe"

#: Presupuestos del smoke. optimizer_tpe.py exige --n0 <= --trials y su n0
#: por defecto es 5, asi que con menos de 5 muere antes de evaluar.
SMOKE_TRIALS = 6

#: Ritmo medido sobre las 21.000 evaluaciones de TPE de la tanda anterior.
#: Es estable a lo largo de la corrida (2,80 s en los primeros 10 trials,
#: 2,93 s en los ultimos 20), asi que extrapolarlo a 500 es razonable.
S_EVAL = 2.91


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--escenarios", default=None,
                   help=f"Coma-separados. Default: {','.join(map(str, ESCENARIOS))}.")
    p.add_argument("--semillas", type=int, default=N_SEMILLAS)
    p.add_argument("--trials", type=int, default=TRIALS)
    p.add_argument("--extra", default="")
    modo = p.add_mutually_exclusive_group()
    modo.add_argument("--smoke", action="store_true",
                      help="Corre mineplan DE VERDAD con presupuestos minimos "
                           "(1 escenario, 1 semilla, 6 trials). Usa run_id con "
                           "prefijo smoke_, asi que no toca la tanda.")
    modo.add_argument("--dry-run", action="store_true",
                      help="Imprime los comandos que se correrian y termina. No "
                           "evalua nada ni exige los binarios compilados.")
    return p.parse_args()


def rel(p):
    """Ruta relativa al repo para mostrar. os.path.relpath y no
    Path.relative_to(): esta ultima levanta ValueError si la ruta no cuelga
    de PROJECT_DIR, y reventar en la linea que REPORTA un error es la peor
    forma de enterarse."""
    return os.path.relpath(p, PROJECT_DIR)


def hecho(run_id, n):
    f = RUNS_DIR / run_id / f"resultados_{CSV_NAME}.csv"
    if not f.exists():
        return False
    try:
        with f.open() as fh:
            return sum(1 for _ in csv.DictReader(fh)) >= n
    except OSError:
        return False


def corre(trials, semilla, escenario, run_id, extra, seco=False):
    if not seco and hecho(run_id, trials):
        return None
    # El str() cubre TODO el comando: subprocess exige str en cada elemento
    # y un int suelto no falla al armar la lista, falla al hacer fork.
    cmd = [str(x) for x in
           ["bash", RUN_TEST, METODO, trials, semilla,
            "--scenarios", "1", "--scene-index", escenario, "--run-id", run_id,
            *extra]]
    if seco:
        print("  " + " ".join(shlex.quote(c) for c in cmd))
        return True, 0
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with (LOGS_DIR / f"{run_id}_{METODO}.log").open("w") as fh:
        print("#", " ".join(shlex.quote(c) for c in cmd), flush=True, file=fh)
        rc = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR).returncode
    return rc == 0, int(time.monotonic() - t0)


def smoke(escenario, semilla, extra):
    """Corrida de humo: mineplan de verdad, presupuesto minimo."""
    run_id = f"smoke_{PREFIJO}_sc{escenario}_s{semilla}"
    destino = RUNS_DIR / run_id / f"resultados_{CSV_NAME}.csv"
    destino.unlink(missing_ok=True)
    print(f"################ CORRIDA DE HUMO · escenario {escenario}, semilla {semilla}")
    print(f"### {SMOKE_TRIALS} evaluaciones reales de mineplan\n")

    r = corre(SMOKE_TRIALS, semilla, escenario, run_id, extra)
    bien, d = r
    if not bien:
        print(f"  {METODO:<15} FALLO   ver {rel(LOGS_DIR / f'{run_id}_{METODO}.log')}")
        sys.exit(1)
    if not destino.exists():
        print(f"  {METODO:<15} corrio pero NO escribio {rel(destino)}")
        sys.exit(1)
    with destino.open() as fh:
        n = sum(1 for _ in csv.DictReader(fh))
    marca = "OK" if n == SMOKE_TRIALS else f"OJO: {n} filas, se esperaban {SMOKE_TRIALS}"
    print(f"  {METODO:<15} {marca:<34} {d:>3}s   {rel(destino)}\n")
    if n != SMOKE_TRIALS:
        print("### NO lances la tanda.")
        sys.exit(1)
    print("### TPE corre y escribe su CSV. Lanza con: ./experimentos/mttpe.sh")
    print(f"### (el run_id {run_id} se puede borrar: no es parte de la tanda)")
    sys.exit(0)


def main():
    a = cli()
    extra = shlex.split(a.extra) if a.extra else []
    semillas = SEMILLAS[:a.semillas]
    escenarios = ([int(x) for x in a.escenarios.split(",")] if a.escenarios
                  else list(ESCENARIOS))

    if not a.dry_run:
        for b in (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan",
                  PROJECT_DIR / "MineFlow" / "mineflow"):
            if not b.exists():
                sys.exit(f"ERROR: falta {rel(b)}. Corre ./build_linux.sh")

    #: Sin el optimo exacto del escenario, la corrida se puede hacer igual
    #: pero no se puede analizar: la pregunta es en que trial TOCA el
    #: optimo, y eso necesita saber cual es.
    faltan = [e for e in escenarios
              if not (RUNS_DIR / f"enum_sc{e}" / "resultados_gridsearch.csv").exists()]
    if faltan and not a.dry_run:
        print(f"AVISO: sin enumeracion para {faltan}. La tanda corre igual, pero "
              f"esos escenarios no tendran optimo exacto con que compararse.\n")

    if a.smoke:
        return smoke(escenarios[0], semillas[0], extra)

    t_ini = time.monotonic()
    reloj = lambda: (f"{int(time.monotonic()-t_ini)//3600}h "
                     f"{(int(time.monotonic()-t_ini)%3600)//60:02d}m")
    evals = len(escenarios) * len(semillas) * a.trials
    horas = evals * S_EVAL / 3600

    print(f"### MTTPE · inicio {datetime.now():%F %T} · estimado ~{horas:.0f} h "
          f"(fin ~{datetime.now()+timedelta(hours=horas):%F %T})")
    print(f"### escenarios: {escenarios}   (del mas dificil al menos)")
    print(f"### semillas  : {len(semillas)}   trials: {a.trials}   metodo: TPE")
    print(f"### {evals:,} evaluaciones".replace(",", ".")
          + f" a {S_EVAL} s = ~{horas:.1f} h\n")

    ok = fallos = saltadas = 0
    for e in escenarios:
        print(f"  --- escenario {e}")
        for i, s in enumerate(semillas, 1):
            if a.dry_run and i > 1:
                print(f"  ... y {len(semillas) - 1} semillas mas, igual pero "
                      f"con otro --seed y otro --run-id")
                break
            run_id = f"{PREFIJO}_sc{e}_s{s}"
            r = corre(a.trials, s, e, run_id, extra, a.dry_run)
            if r is None:
                print(f"    semilla {s:>5}  ya estaba"); saltadas += 1
            else:
                bien, d = r
                print(f"    semilla {s:>5}  {'OK' if bien else 'FALLO'}  "
                      f"{d//60}m {d%60:02d}s   [{reloj()}]")
                ok += bien; fallos += not bien

    print(f"\n################ fin {datetime.now():%F %T} · {reloj()}")
    print(f"### {ok} nuevas, {saltadas} saltadas, {fallos} con fallo")
    print(f"### resultados: resultados/runs/{PREFIJO}_sc*_s*")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
