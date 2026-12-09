#!/usr/bin/env python3
"""Exporta los datos de las curvas en dos CSV listos para R.

Son dos porque sirven para cosas distintas:

  curva_cortes.csv          la curva agregada, un punto por trial. Para
                            graficar y para ajustar por minimos cuadrados.

  primer_acierto.csv        una fila por corrida, con el trial en que
                            alcanzo cada corte. ES EL QUE HACE FALTA para
                            ajustar Weibull bien: 49 corridas nunca llegan
                            al optimo en 200 trials, y eso es CENSURA a la
                            derecha, no un dato faltante. Descartarlas o
                            tratarlas como si hubieran acertado en el 200
                            sesga la estimacion en direcciones opuestas.

    python3 analisis/csv_para_r.py [--salida ~/Desktop]
"""
import argparse
import csv
import sqlite3
import sys
from pathlib import Path

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--tanda", default="mttpe")
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop"

CORTES = (1, 5, 10)

con = sqlite3.connect(ARGS.db)
ESC = [r[0] for r in con.execute(
    "SELECT escenario FROM corridas WHERE tanda='enum' ORDER BY escenario")]
SEM = [r[0] for r in con.execute(
    "SELECT DISTINCT semilla FROM corridas WHERE tanda=? AND metodo='tpe' ORDER BY semilla",
    (ARGS.tanda,))]
TRIALS = con.execute("SELECT MAX(trials) FROM corridas WHERE tanda=?",
                     (ARGS.tanda,)).fetchone()[0]
if not ESC or not SEM:
    sys.exit("Faltan datos: corre python3 datos.py")

RANK = {}
for e in ESC:
    d, puesto, ant = {}, 0, None
    for i, (ids, npv) in enumerate(sorted(
            con.execute("SELECT ids, npv FROM evaluaciones WHERE run_id=?", (f"enum_sc{e}",)),
            key=lambda r: -r[1]), 1):
        if npv != ant:
            puesto, ant = i, npv
        d[ids] = puesto
    RANK[e] = d

FILAS, CURVAS = [], []
for e in ESC:
    for s in SEM:
        mejor, acc = 10 ** 9, []
        for (ids,) in con.execute(
                "SELECT ids FROM evaluaciones WHERE run_id=? AND metodo='tpe' ORDER BY trial",
                (f"{ARGS.tanda}_sc{e}_s{s}",)):
            mejor = min(mejor, RANK[e][ids])
            acc.append(mejor)
        CURVAS.append(acc)
        fila = {"escenario": e, "semilla": s, "trials": TRIALS, "puesto_final": acc[-1]}
        for c in CORTES:
            t = next((i for i, p in enumerate(acc, 1) if p <= c), None)
            # Convencion de analisis de supervivencia: `tiempo` es el trial
            # del acierto, o el ultimo observado si no hubo; `evento` es 1
            # si se observo y 0 si quedo censurado.
            fila[f"tiempo_top{c}"] = t if t else TRIALS
            fila[f"evento_top{c}"] = 1 if t else 0
        FILAS.append(fila)
N = len(CURVAS)

SALIDA.mkdir(parents=True, exist_ok=True)

p1 = SALIDA / "primer_acierto.csv"
with p1.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(FILAS[0]))
    w.writeheader()
    w.writerows(FILAS)

p2 = SALIDA / "curva_cortes.csv"
with p2.open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["trial", "n_corridas"]
               + [f"aciertan_top{c}" for c in CORTES]
               + [f"pct_top{c}" for c in CORTES])
    for t in range(1, TRIALS + 1):
        cuenta = [sum(1 for c in CURVAS if c[t - 1] <= k) for k in CORTES]
        w.writerow([t, N] + cuenta + [f"{100*x/N:.6f}" for x in cuenta])

print(f"CSV  -> {p1}   ({len(FILAS)} filas, una por corrida)")
print(f"CSV  -> {p2}   ({TRIALS} filas, una por trial)")
print(f"""
En R:

  datos  <- read.csv("~/Desktop/primer_acierto.csv")
  curva  <- read.csv("~/Desktop/curva_cortes.csv")

  # Weibull por maxima verosimilitud, respetando la censura
  library(survival)
  m <- survreg(Surv(tiempo_top1, evento_top1) ~ 1, data = datos, dist = "weibull")
  beta  <- 1 / m$scale                 # forma: < 1 = riesgo decreciente
  alpha <- exp(coef(m)[1])             # escala
  c(alpha = alpha, beta = beta)

  # el mismo ajuste por minimos cuadrados sobre la curva, con techo libre
  nls(pct_top1 ~ techo * (1 - exp(-(trial/a)^b)),
      data = curva, start = list(techo = 90, a = 50, b = 0.85))

  # ...y con el techo forzado al 100 %, que es la cota dura:
  # en 3003 trials se evalua todo y se acierta seguro
  nls(pct_top1 ~ 100 * (1 - exp(-(trial/a)^b)),
      data = curva, start = list(a = 50, b = 0.85))
""")
