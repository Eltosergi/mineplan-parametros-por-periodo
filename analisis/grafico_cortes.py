#!/usr/bin/env python3
"""Grafico: que porcentaje de corridas llega al top-N en cada trial.

Tres curvas sobre los mismos 200 trials medidos (tanda mttpe): llegar al
optimo exacto, al top-5 y al top-10 de las 3.003 secuencias. Responde de un
vistazo cuanto presupuesto hace falta segun que tan exigente sea el
criterio, que es la pregunta practica.

    python3 analisis/grafico_cortes.py [--salida ~/Desktop]
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--tanda", default="mttpe")
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop"

AZUL, NARANJA, VERDE = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE = "#e8e8e4", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
    "axes.edgecolor": REJILLA, "axes.linewidth": 0.8,
    "axes.labelcolor": TINTA_2, "text.color": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "axes.spines.top": False, "axes.spines.right": False,
})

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

#: Puesto de cada secuencia dentro de su escenario, de la enumeracion.
#: Los empates comparten puesto, como en una tabla de posiciones.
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

#: Mejor puesto alcanzado hasta cada trial, por corrida.
CURVAS = []
for e in ESC:
    for s in SEM:
        mejor, acc = 10 ** 9, []
        for (ids,) in con.execute(
                "SELECT ids FROM evaluaciones WHERE run_id=? AND metodo='tpe' ORDER BY trial",
                (f"{ARGS.tanda}_sc{e}_s{s}",)):
            mejor = min(mejor, RANK[e][ids])
            acc.append(mejor)
        CURVAS.append(acc)
N = len(CURVAS)

CORTES = [(1, "El mejor resultado posible", AZUL),
          (5, "Entre los 5 mejores", NARANJA),
          (10, "Entre los 10 mejores", VERDE)]

fig = plt.figure(figsize=(11, 6.6))
ax = fig.add_axes([0.085, 0.125, 0.70, 0.70])

X = range(1, TRIALS + 1)
for corte, etq, color in CORTES:
    Y = [100 * sum(1 for c in CURVAS if c[t - 1] <= corte) / N for t in X]
    ax.plot(X, Y, color=color, lw=2.4, label=etq, zorder=4, solid_capstyle="round")
    # El valor final, rotulado al borde: sin esto hay que ir al eje a leerlo.
    ax.annotate(f"{Y[-1]:.1f} %".replace(".", ","), (TRIALS, Y[-1]),
                textcoords="offset points", xytext=(9, -3), fontsize=10.5,
                fontweight="bold", color=color, va="center")

ax.set_xlim(0, TRIALS * 1.02)
ax.set_ylim(0, 104)
ax.set_xticks([1] + list(range(20, TRIALS + 1, 20)))
ax.yaxis.grid(True, color=REJILLA, lw=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_xlabel("evaluaciones de mineplan (trials)", labelpad=8)
ax.set_ylabel("% de corridas que lo alcanzan", labelpad=8)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))

lg = ax.legend(frameon=False, fontsize=10.5, loc="lower right",
               bbox_to_anchor=(0.995, 0.02))
for t in lg.get_texts():
    t.set_color(TINTA_2)

fig.text(0.085, 0.935, "Cuánto presupuesto hace falta, según qué tan exigente sea el criterio",
         fontsize=15, fontweight="bold", color=TINTA)
fig.text(0.085, 0.892,
         f"TPE sobre {len(ESC)} escenarios × {len(SEM)} semillas = {N} corridas. "
         f"El puesto se mide contra las 3.003 secuencias válidas, enumeradas por completo.",
         fontsize=9.5, color=TINTA_2)
# El pie se calcula, no se escribe: cuando cambien los datos tiene que
# cambiar con ellos o pasa a ser una afirmacion sin respaldo.
_final1 = 100 * sum(1 for c in CURVAS if c[-1] <= 1) / N
_t10 = next((t for t in X if all(c[t - 1] <= 10 for c in CURVAS)), None)
fig.text(0.085, 0.045,
         "Exigir el óptimo exacto nunca llega al 100 %: con "
         + f"{TRIALS} trials se queda en {_final1:.1f} %".replace(".", ",")
         + ". Conformarse con el top-10 sí lo alcanza, y en el trial "
         + (f"{_t10}." if _t10 else "—."),
         fontsize=9, color=TINTA_3)

SALIDA.mkdir(parents=True, exist_ok=True)
destino = SALIDA / "tpe_trials_vs_porcentaje.png"
fig.savefig(destino, dpi=200)
plt.close(fig)
print(f"PNG  -> {destino}")
for corte, etq, _ in CORTES:
    Y = [100 * sum(1 for c in CURVAS if c[t - 1] <= corte) / N for t in X]
    llega = next((t for t in X if Y[t - 1] >= 100), None)
    print(f"  top-{corte:<3} final {Y[-1]:>5.1f} %   "
          + (f"llega al 100 % en el trial {llega}" if llega else "no llega al 100 %"))
