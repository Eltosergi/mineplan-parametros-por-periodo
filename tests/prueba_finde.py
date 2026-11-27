#!/usr/bin/env python3
"""TPE vs Random Search vs GridSearch · 7 escenarios x 50 semillas.

    Fase 1  enumeracion     GridSearch k=11, 3003 puntos, 1 vez por escenario
    Fase 2  comparacion     TPE y Random, 60 trials, 50 semillas por escenario

~57 h estimadas: 63.021 evaluaciones reales de mineplan. El ritmo no es uno
solo, porque el tiempo de evaluacion crece con la capacidad (1,61 s en el
nivel 1, 3,47 s en el nivel 10): la enumeracion recorre el espacio entero y
promedia 3,05 s, mientras TPE y Random se concentran en capacidad alta
(nivel medio 8,8-9,0) y promedian 3,36 s. Medido sobre 25.200 evaluaciones
reales ya guardadas en resultados/corridas.db.

Siete escenarios y no seis: 50 semillas siguen sobrando de lejos para
separar TPE de Random (el analisis de potencia pide N=4; el efecto es
~650.644 contra una sd de ~327.440), asi que ceder 10 de las 60 semillas
compra un escenario entero de generalidad sin costo estadistico.

El limite por defecto es 59 h y no 57 porque la tanda proyecta 57,0 h
clavadas: con el limite en 57 el ultimo bloque se cortaria por reloj.

POR QUE LA ENUMERACION VA PRIMERO
---------------------------------
k=11 evalua las 3003 secuencias validas, o sea el espacio entero. Eso da el
OPTIMO EXACTO de cada escenario, no "el mejor que alguien encontro", y como
toda rejilla es un subconjunto del espacio, los once niveles de GridSearch
(1, 6, 21, 56, 126, 252 ... 3003 puntos) salen despues por consulta en tabla
sin evaluar nada mas.

Si la tanda se corta, con las enumeraciones hechas queda lo irreemplazable:
el optimo de los 7 escenarios, con el que se puede calcular la brecha real de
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
mirar el objetivo. Correrlo con 50 semillas daria 50 copias identicas.

Y los once niveles de rejilla salen GRATIS de la fase 1: toda rejilla de k
niveles es un subconjunto del espacio (verificado para k=1..11), asi que
k=1,2,...,11 (1, 6, 21, 56, 126 ... 3003 puntos) se obtienen filtrando el
CSV de la enumeracion, sin una sola evaluacion extra.
Ojo al interpretarlo: su desviacion entre semillas sera 0 y eso es
determinismo, no estabilidad.

Uso:
    ./tests/prueba_finde.sh
    ./tests/prueba_finde.sh --horas-max 50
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

#: Los 5 de las tandas anteriores + 2 sorteados. Mantener los 5 hace que las
#: 16.000 evaluaciones ya corridas ganen una referencia absoluta.
ESCENARIOS_BASE = [9, 47, 64, 106, 117]
N_EXTRA = 2
MAX_ESCENARIO = 149
#: Semilla del sorteo de los escenarios extra, fija para que la tanda sea
#: reproducible: con random.choice() sin semilla, repetir la corrida daria
#: otros escenarios y los CSV no se podrian cruzar.
SEMILLA_ESCENARIOS = 20261127
VALIDAS = 3003          # secuencias no decrecientes de 5 periodos sobre 11 IDs
NIVELES = 11            # k=11 -> el espacio entero
TRIALS = 60
N_SEMILLAS = 50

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
    p.add_argument("--horas-max", type=float, default=59.0)
    p.add_argument("--solo", default="enum,corridas")
    p.add_argument("--escenarios", default=None,
                   help=f"Coma-separados. Default: los 5 de siempre + {N_EXTRA} al azar.")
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
        extra = random.Random(SEMILLA_ESCENARIOS).sample(libres, N_EXTRA)
        escenarios = ESCENARIOS_BASE + sorted(extra)

    for b in (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan",
              PROJECT_DIR / "MineFlow" / "mineflow"):
        if not b.exists():
            sys.exit(f"ERROR: falta {b.relative_to(PROJECT_DIR)}. Corre ./build_linux.sh")

    t_ini = time.monotonic()
    limite = a.horas_max * 3600
    queda = lambda: limite - (time.monotonic() - t_ini)
    reloj = lambda: f"{int(time.monotonic()-t_ini)//3600}h {(int(time.monotonic()-t_ini)%3600)//60:02d}m"

    # Dos ritmos y no uno: el tiempo de evaluacion crece con la capacidad, y
    # la enumeracion recorre el espacio entero mientras TPE y Random se
    # concentran arriba. Medidos sobre resultados/corridas.db.
    S_ENUM, S_BUSQ = 3.05, 3.36
    ev_enum = len(escenarios) * VALIDAS
    ev_busq = len(escenarios) * 2 * len(semillas) * TRIALS
    evals = ev_enum + ev_busq
    horas = (ev_enum * S_ENUM + ev_busq * S_BUSQ) / 3600
    print(f"### inicio {datetime.now():%F %T} · limite {a.horas_max} h "
          f"(hasta {datetime.now()+timedelta(hours=a.horas_max):%F %T})")
    sorteados = [e for e in escenarios if e not in ESCENARIOS_BASE]
    print(f"### escenarios: {escenarios}   (los 5 de siempre + {sorteados} sorteados)")
    print(f"### semillas  : {len(semillas)}   trials: {TRIALS}")
    print(f"### fase 1: {ev_enum:,} eval".replace(",", ".") +
          f" a {S_ENUM} s = {ev_enum*S_ENUM/3600:.1f} h")
    print(f"### fase 2: {ev_busq:,} eval".replace(",", ".") +
          f" a {S_BUSQ} s = {ev_busq*S_BUSQ/3600:.1f} h")
    print(f"### total : {evals:,} eval".replace(",", ".") + f" = ~{horas:.1f} h\n")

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
        print(f"\n################ FASE 2 · TPE y Random, {TRIALS} trials")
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
