#!/usr/bin/env python3
"""TPE vs Random Search vs GridSearch · 6 escenarios x 60 semillas.

    Fase 1  enumeracion     GridSearch k=11, 3003 puntos, 1 vez por escenario
    Fase 2  comparacion     TPE y Random, 60 trials, 60 semillas por escenario

~50 h estimadas (2,94 s por evaluacion, medido sobre 4.000 reales).

POR QUE LA ENUMERACION VA PRIMERO
---------------------------------
k=11 evalua las 3003 secuencias validas, o sea el espacio entero. Eso da el
OPTIMO EXACTO de cada escenario, no "el mejor que alguien encontro", y como
toda rejilla es un subconjunto del espacio, los once niveles de GridSearch
(1, 6, 21, 56, 126, 252 ... 3003 puntos) salen despues por consulta en tabla
sin evaluar nada mas.

Si la tanda se corta, con las enumeraciones hechas queda lo irreemplazable:
el optimo de los 6 escenarios, con el que se puede calcular la brecha real de
TODAS las tandas anteriores. Al reves quedarian comparaciones a medias y sin
referencia absoluta.

POR QUE UNA CORRIDA DE 60 Y NO TRES DE 20, 40 Y 60
--------------------------------------------------
TPE y Random reproducen sus prefijos: los primeros N trials de una corrida
larga son identicos a una corrida de N. Verificado en 50 de 50 combinaciones
comparando las tandas de 20 y 60 trials. Correr los tres presupuestos por
separado costaria el doble (120 trials por semilla en vez de 60) para dar
exactamente los mismos numeros.

POR QUE GRIDSEARCH VA UNA SOLA VEZ POR ESCENARIO
------------------------------------------------
No usa semilla: su rejilla se arma solo con la tabla de capacidades, sin
mirar el objetivo. Correrlo con 60 semillas daria 60 copias identicas.
Ojo al interpretarlo: su desviacion entre semillas sera 0 y eso es
determinismo, no estabilidad.

Uso:
    ./tests/prueba_finde.sh
    ./tests/prueba_finde.sh --horas-max 55
    ./tests/prueba_finde.sh --solo enum        (o: corridas)

Reanudable: salta lo que ya tenga su CSV completo.
"""
import argparse
import csv
import random
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RUN_TEST = PROJECT_DIR / "run_test.sh"
RUNS_DIR = PROJECT_DIR / "resultados" / "runs"
LOGS_DIR = PROJECT_DIR / "logs" / "finde"

#: Los 5 de las tandas anteriores + 1 sorteado. Mantener los 5 hace que las
#: 16.000 evaluaciones ya corridas ganen una referencia absoluta.
ESCENARIOS_BASE = [9, 47, 64, 106, 117]
MAX_ESCENARIO = 149
VALIDAS = 3003          # secuencias no decrecientes de 5 periodos sobre 11 IDs
NIVELES = 11            # k=11 -> el espacio entero
TRIALS = 60
N_SEMILLAS = 60

#: Lista fija y no aleatoria: la tanda tiene que ser reproducible. Las 20
#: primeras son las de las tandas anteriores, para poder cruzarlas.
SEMILLAS = [42, 137, 271, 404, 519, 613, 728, 853, 967, 1024,
            1111, 1234, 1500, 1777, 2023, 2222, 2500, 2718, 3141, 3333]
SEMILLAS += [4000 + 97 * i for i in range(N_SEMILLAS - len(SEMILLAS))]

METODOS = {"tpe_directo": "tpe", "random_directo": "random_search"}


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--horas-max", type=float, default=57.0)
    p.add_argument("--solo", default="enum,corridas")
    p.add_argument("--escenarios", default=None,
                   help="Coma-separados. Default: los 5 de siempre + 1 al azar.")
    p.add_argument("--semillas", type=int, default=N_SEMILLAS)
    p.add_argument("--extra", default="")
    return p.parse_args()


def hecho(run_id, csv_name, n):
    f = RUNS_DIR / run_id / f"resultados_{csv_name}.csv"
    if not f.exists():
        return False
    try:
        with f.open() as fh:
            return sum(1 for _ in csv.DictReader(fh)) >= n
    except OSError:
        return False


def corre(metodo, pos, escenario, run_id, extra, espera):
    csv_name = METODOS.get(metodo, "gridsearch")
    if hecho(run_id, csv_name, espera):
        return None
    cmd = (["bash", str(RUN_TEST), metodo] + [str(x) for x in pos]
           + ["--scenarios", "1", "--scene-index", str(escenario), "--run-id", run_id]
           + extra)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with (LOGS_DIR / f"{run_id}_{metodo}.log").open("w") as fh:
        rc = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR).returncode
    return rc == 0, int(time.monotonic() - t0)


def main():
    a = cli()
    extra = shlex.split(a.extra) if a.extra else []
    bloques = {b.strip() for b in a.solo.split(",")}
    semillas = SEMILLAS[:a.semillas]

    if a.escenarios:
        escenarios = [int(x) for x in a.escenarios.split(",")]
    else:
        libres = [i for i in range(1, MAX_ESCENARIO + 1) if i not in ESCENARIOS_BASE]
        escenarios = ESCENARIOS_BASE + [random.choice(libres)]

    for b in (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan",
              PROJECT_DIR / "MineFlow" / "mineflow"):
        if not b.exists():
            sys.exit(f"ERROR: falta {b.relative_to(PROJECT_DIR)}. Corre ./build_linux.sh")

    t_ini = time.monotonic()
    limite = a.horas_max * 3600
    queda = lambda: limite - (time.monotonic() - t_ini)
    reloj = lambda: f"{int(time.monotonic()-t_ini)//3600}h {(int(time.monotonic()-t_ini)%3600)//60:02d}m"

    evals = len(escenarios) * (VALIDAS + 2 * len(semillas) * TRIALS)
    print(f"### inicio {datetime.now():%F %T} · limite {a.horas_max} h "
          f"(hasta {datetime.now()+timedelta(hours=a.horas_max):%F %T})")
    print(f"### escenarios: {escenarios}   (los 5 de siempre + {escenarios[-1]} sorteado)")
    print(f"### semillas  : {len(semillas)}   trials: {TRIALS}")
    print(f"### evaluaciones: {evals:,}".replace(",", ".") +
          f"  ~{evals*2.94/3600:.1f} h a 2,94 s cada una\n")

    ok = fallos = saltadas = 0

    if "enum" in bloques:
        print("################ FASE 1 · enumeracion k=11 (el optimo exacto)")
        for e in escenarios:
            if queda() <= 0:
                print("### limite de tiempo"); break
            run_id = f"enum_sc{e}"
            r = corre("gridsearch", [VALIDAS, NIVELES], e, run_id, extra, VALIDAS)
            if r is None:
                print(f"  esc {e:>3}  ya estaba"); saltadas += 1
            else:
                bien, d = r
                print(f"  esc {e:>3}  {'OK' if bien else 'FALLO'}  {d//3600}h {(d%3600)//60:02d}m"
                      f"   [{reloj()}]")
                ok += bien; fallos += not bien

    if "corridas" in bloques and queda() > 0:
        print("\n################ FASE 2 · TPE y Random, 60 trials")
        for e in escenarios:
            print(f"  --- escenario {e}")
            for i, s in enumerate(semillas, 1):
                if queda() <= 0:
                    print("### limite de tiempo"); break
                run_id = f"fds_sc{e}_s{s}"
                linea = []
                for m in METODOS:
                    r = corre(m, [TRIALS, s], e, run_id, extra, TRIALS)
                    if r is None:
                        linea.append(f"{m.split('_')[0]}=ya"); saltadas += 1
                    else:
                        bien, d = r
                        linea.append(f"{m.split('_')[0]}={'OK' if bien else 'FALLO'}({d}s)")
                        ok += bien; fallos += not bien
                if i % 10 == 0 or i == len(semillas):
                    print(f"    semilla {i:>2}/{len(semillas)}  {' '.join(linea)}  [{reloj()}]")
            if queda() <= 0: break

    print(f"\n################ fin {datetime.now():%F %T} · {reloj()}")
    print(f"### {ok} nuevas, {saltadas} saltadas, {fallos} con fallo")
    print("### resultados: resultados/runs/{enum_sc*, fds_sc*_s*}")
    if queda() <= 0:
        print("### SE CORTO POR TIEMPO. Relanzalo: salta lo hecho y sigue.")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
