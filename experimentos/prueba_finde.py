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

Las ~57 h son una ESTIMACION, no un tope: la tanda corre hasta terminar.
Si hay que cortarla, Ctrl-C y relanzar, que salta lo que ya tenga su CSV
completo.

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
    ./experimentos/prueba_finde.sh --dry-run          (los comandos, sin evaluar)
    ./experimentos/prueba_finde.sh --smoke            (18 evaluaciones reales, ~1 min)
    ./experimentos/prueba_finde.sh
    ./experimentos/prueba_finde.sh --solo enum        (o: corridas)

Reanudable: salta lo que ya tenga su CSV completo.
"""
import argparse
import csv
import os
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

#: run_id que --dry-run encontro ya completos. Solo informativo.
SALTARIA = []

#: Presupuestos de --smoke. Chicos, pero no arbitrarios: optimizer_tpe.py
#: exige --n0 <= --trials y su n0 por defecto es 5, asi que con 3 trials
#: moria antes de evaluar ("--n0 (5) no puede ser mayor que --trials (3)").
#: Con 6 ademas se ejercita el diseno inicial completo, que es la parte de
#: TPE que mas veces se rompio.
SMOKE_TRIALS = 6
SMOKE_NIVELES = 2       # k=2 -> ID1 e ID11 -> 6 puntos, igual que SMOKE_TRIALS
N0_TPE = 5              # el default de optimizer_tpe.py
assert SMOKE_TRIALS >= N0_TPE


def cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--solo", default="enum,corridas")
    p.add_argument("--escenarios", default=None,
                   help=f"Coma-separados. Default: los 5 de siempre + {N_EXTRA} al azar.")
    p.add_argument("--semillas", type=int, default=N_SEMILLAS)
    p.add_argument("--extra", default="")
    # Excluyentes: --smoke corre mineplan de verdad y --dry-run justamente
    # no, asi que pedir los dos no significa nada.
    modo = p.add_mutually_exclusive_group()
    modo.add_argument("--smoke", action="store_true",
                   help="Corre mineplan DE VERDAD con presupuestos minimos (1 "
                        "escenario, 1 semilla, rejilla k=2, 6 trials) y revisa "
                        "los CSV que quedaron. 18 evaluaciones, ~1 min. Usa "
                        "run_id con prefijo smoke_, asi que no toca la tanda.")
    modo.add_argument("--dry-run", action="store_true",
                      help="Imprime los comandos que se correrian y termina. No "
                           "evalua nada ni exige los binarios compilados.")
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


def corre(metodo, pos, escenario, run_id, extra, espera, seco=False):
    csv_name = METODOS.get(metodo, "gridsearch")
    # El salto por reanudacion no se aplica en seco: --dry-run tiene que
    # mostrar el comando de TODAS las corridas de la tanda, incluidas las ya
    # hechas. Si no, al relanzar sobre resultados completos no imprimiria
    # nada y pareceria que el script no arma ningun comando.
    ya = hecho(run_id, csv_name, espera)
    if ya and not seco:
        return None
    # El str() va sobre TODO el comando y no solo sobre `pos`: subprocess
    # exige str en cada elemento y un int suelto revienta recien al hacer
    # fork ("expected str, bytes or os.PathLike object, not int"), o sea
    # despues de haber abierto el log y sin decir cual elemento era.
    cmd = [str(x) for x in
           ["bash", RUN_TEST, metodo, *pos,
            "--scenarios", "1", "--scene-index", escenario, "--run-id", run_id,
            *extra]]
    if seco:
        # La linea del comando se imprime LIMPIA, sin marcas: se copia y se
        # pega para reproducir una corrida suelta, y un comentario al final
        # la rompe. Lo que ya estaba se cuenta y se resume al terminar.
        SALTARIA.append(run_id) if ya else None
        print("  " + " ".join(shlex.quote(c) for c in cmd))
        return True, 0
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with (LOGS_DIR / f"{run_id}_{metodo}.log").open("w") as fh:
        # El comando encabeza el log: sin esto, reproducir una corrida vieja
        # obliga a reconstruirlo a mano desde el run_id.
        print("#", " ".join(shlex.quote(c) for c in cmd), flush=True, file=fh)
        rc = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR).returncode
    return rc == 0, int(time.monotonic() - t0)


def rel(p):
    """Ruta relativa al repo para mostrar. os.path.relpath y no
    Path.relative_to(): esta ultima levanta ValueError si la ruta no cuelga
    de PROJECT_DIR, y reventar justo en la linea que REPORTA un error es la
    peor forma de enterarse."""
    return os.path.relpath(p, PROJECT_DIR)


def smoke(escenario, semilla, extra):
    """Corrida de humo: mineplan de verdad, presupuestos minimos.

    Existe porque de los tres metodos de la tanda, solo TPE tenia corridas
    reales guardadas en este repo: gridsearch y random_search estaban
    probados contra funciones sinteticas en los tests unitarios, pero nunca
    contra el binario. Un --dry-run deja ver que el comando esta bien armado
    y no dice nada de si el metodo corre.

    Presupuestos chicos y prefijo smoke_ en el run_id para no pisar la tanda.
    Revisa que cada CSV exista y traiga las filas que corresponden: de ese
    conteo depende la reanudacion."""
    casos = [
        # (metodo, posicionales, csv, filas esperadas)
        ("gridsearch",     [SMOKE_TRIALS, SMOKE_NIVELES], "gridsearch",    SMOKE_TRIALS),
        ("tpe_directo",    [SMOKE_TRIALS, semilla],       "tpe",           SMOKE_TRIALS),
        ("random_directo", [SMOKE_TRIALS, semilla],       "random_search", SMOKE_TRIALS),
    ]
    print(f"################ CORRIDA DE HUMO · escenario {escenario}, "
          f"semilla {semilla}")
    print(f"### {sum(c[3] for c in casos)} evaluaciones reales de mineplan\n")

    fallos = 0
    for metodo, pos, csv_name, filas in casos:
        run_id = f"smoke_sc{escenario}" + ("" if metodo == "gridsearch" else f"_s{semilla}")
        destino = RUNS_DIR / run_id / f"resultados_{csv_name}.csv"
        destino.unlink(missing_ok=True)   # que el conteo sea de ESTA corrida

        t0 = time.monotonic()
        cmd = [str(x) for x in
               ["bash", RUN_TEST, metodo, *pos,
                "--scenarios", "1", "--scene-index", escenario,
                "--run-id", run_id, *extra]]
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log = LOGS_DIR / f"{run_id}_{metodo}.log"
        with log.open("w") as fh:
            print("#", " ".join(shlex.quote(c) for c in cmd), flush=True, file=fh)
            rc = subprocess.run(cmd, stdout=fh, cwd=PROJECT_DIR).returncode
        d = int(time.monotonic() - t0)

        if rc != 0:
            print(f"  {metodo:<15} FALLO (codigo {rc})   ver {rel(log)}")
            fallos += 1
            continue
        if not destino.exists():
            print(f"  {metodo:<15} corrio pero NO escribio "
                  f"{rel(destino)}")
            fallos += 1
            continue
        with destino.open() as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        marca = "OK" if n == filas else f"OJO: {n} filas, se esperaban {filas}"
        print(f"  {metodo:<15} {marca:<34} {d:>3}s   {rel(destino)}")
        fallos += n != filas

    print()
    if fallos:
        print(f"### {fallos} de {len(casos)} con problemas. NO lances la tanda.")
    else:
        print("### los tres metodos corren y escriben su CSV. "
              "Lanza con: ./experimentos/prueba_finde.sh")
        print("### (los run_id smoke_* se pueden borrar: no son parte de la tanda)")
    sys.exit(1 if fallos else 0)


def main():
    a = cli()
    extra = shlex.split(a.extra) if a.extra else []
    bloques = {b.strip() for b in a.solo.split(",")}
    semillas = SEMILLAS[:a.semillas]

    if a.escenarios:
        escenarios = [int(x) for x in a.escenarios.split(",")]
    else:
        libres = [i for i in range(1, MAX_ESCENARIO + 1) if i not in ESCENARIOS_BASE]
        # OJO con el nombre: `extra` son los flags que se reenvian a los
        # optimizadores. Llamar `extra` a estos escenarios los mandaba como
        # argumentos al comando ("unrecognized arguments: 11 70").
        sorteados = random.Random(SEMILLA_ESCENARIOS).sample(libres, N_EXTRA)
        escenarios = ESCENARIOS_BASE + sorted(sorteados)

    if not a.dry_run:
        for b in (PROJECT_DIR / "Optimizer_3.1_FV" / "mineplan",
                  PROJECT_DIR / "MineFlow" / "mineflow"):
            if not b.exists():
                sys.exit(f"ERROR: falta {rel(b)}. Corre ./build_linux.sh")

    t_ini = time.monotonic()
    reloj = lambda: f"{int(time.monotonic()-t_ini)//3600}h {(int(time.monotonic()-t_ini)%3600)//60:02d}m"

    # Dos ritmos y no uno: el tiempo de evaluacion crece con la capacidad, y
    # la enumeracion recorre el espacio entero mientras TPE y Random se
    # concentran arriba. Medidos sobre resultados/corridas.db.
    S_ENUM, S_BUSQ = 3.05, 3.36
    ev_enum = len(escenarios) * VALIDAS
    ev_busq = len(escenarios) * 2 * len(semillas) * TRIALS
    evals = ev_enum + ev_busq
    horas = (ev_enum * S_ENUM + ev_busq * S_BUSQ) / 3600

    if a.smoke:
        return smoke(escenarios[0], semillas[0], extra)

    print(f"### inicio {datetime.now():%F %T} · estimado ~{horas:.0f} h "
          f"(fin ~{datetime.now()+timedelta(hours=horas):%F %T})")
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
            run_id = f"enum_sc{e}"
            r = corre("gridsearch", [VALIDAS, NIVELES], e, run_id, extra,
                      VALIDAS, a.dry_run)
            if r is None:
                print(f"  esc {e:>3}  ya estaba"); saltadas += 1
            else:
                bien, d = r
                print(f"  esc {e:>3}  {'OK' if bien else 'FALLO'}  {d//3600}h {(d%3600)//60:02d}m"
                      f"   [{reloj()}]")
                ok += bien; fallos += not bien

    if "corridas" in bloques:
        print(f"\n################ FASE 2 · TPE y Random, {TRIALS} trials")
        for e in escenarios:
            print(f"  --- escenario {e}")
            for i, s in enumerate(semillas, 1):
                if a.dry_run and i > 1:
                    print(f"  ... y {len(semillas) - 1} semillas mas, igual pero "
                          f"con otro --seed y otro --run-id")
                    break
                run_id = f"fds_sc{e}_s{s}"
                linea = []
                for m in METODOS:
                    r = corre(m, [TRIALS, s], e, run_id, extra, TRIALS, a.dry_run)
                    if r is None:
                        linea.append(f"{m.split('_')[0]}=ya"); saltadas += 1
                    else:
                        bien, d = r
                        linea.append(f"{m.split('_')[0]}={'OK' if bien else 'FALLO'}({d}s)")
                        ok += bien; fallos += not bien
                if i % 10 == 0 or i == len(semillas):
                    print(f"    semilla {i:>2}/{len(semillas)}  {' '.join(linea)}  [{reloj()}]")

    if a.dry_run and SALTARIA:
        print(f"\n### {len(SALTARIA)} de los comandos de arriba ya tienen su CSV "
              f"completo y se saltarian al correr de verdad.")
    print(f"\n################ fin {datetime.now():%F %T} · {reloj()}")
    print(f"### {ok} nuevas, {saltadas} saltadas, {fallos} con fallo")
    print("### resultados: resultados/runs/{enum_sc*, fds_sc*_s*}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
