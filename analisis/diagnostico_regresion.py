#!/usr/bin/env python3
"""Los cuatro supuestos de una regresion, uno por imagen.

Se aplican al ajuste Weibull de la curva acumulada (pct_top1 contra trial).
Linealidad, independencia, homocedasticidad y normalidad: una grafica por
cada uno, con su prueba numerica y su veredicto.

SPOILER, y es el punto del ejercicio: la independencia NO se cumple, y no
puede cumplirse. Una curva acumulada contiene en el punto t todo lo que
paso hasta t, asi que los residuos consecutivos estan correlacionados por
construccion. Eso no invalida la FORMA del ajuste —la Weibull describe muy
bien la curva—, pero si invalida cualquier inferencia que salga de ahi:
errores estandar, intervalos de confianza y valores p.

Para la inferencia hay que usar los datos de verdad, que son las 350
corridas independientes: survival::survreg sobre primer_acierto.csv. Esa
estimacion no asume nada de esto.

    python3 analisis/diagnostico_regresion.py [--salida ~/Desktop]
"""
import argparse
import sqlite3
import textwrap
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--tanda", default="mttpe")
ap.add_argument("--corte", type=int, default=1,
                help="1 = el optimo exacto (default), 5 o 10 para los otros cortes")
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop"

AZUL, NARANJA, VERDE, AMBAR = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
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
N, T = len(CURVAS), len(CURVAS[0])

X = np.arange(1, T + 1, dtype=float)
Y = np.array([100 * sum(1 for c in CURVAS if c[t - 1] <= ARGS.corte) / N for t in X.astype(int)])
modelo = lambda x, al, be: 100 * (1 - np.exp(-(x / al) ** be))
(AL, BE), _ = optimize.curve_fit(modelo, X, Y, p0=[50, 0.85], maxfev=200000)
AJ = modelo(X, AL, BE)
R = Y - AJ
R2 = 1 - (R ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
STD = R / R.std(ddof=2)


def lienzo(titulo, subtitulo):
    fig = plt.figure(figsize=(9.5, 6.4))
    ax = fig.add_axes([0.105, 0.225, 0.845, 0.585])
    fig.text(0.105, 0.925, titulo, fontsize=15, fontweight="bold", color=TINTA)
    fig.text(0.105, 0.878, subtitulo, fontsize=9.5, color=TINTA_2)
    ax.grid(True, color=REJILLA, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def veredicto(fig, cumple, texto):
    """Caja de veredicto al pie. El texto se ajusta a 108 caracteres por
    linea y la caja crece con el: escrito de corrido se salia del margen
    derecho sin avisar."""
    color = VERDE if cumple else NARANJA
    etq = "SE CUMPLE" if cumple else "NO SE CUMPLE"
    lineas = textwrap.wrap(texto, 108)
    alto = 0.048 + 0.028 * len(lineas)
    fig.patches.append(plt.Rectangle((0.105, 0.03), 0.845, alto,
                                     facecolor="#f3f3f0", edgecolor="none",
                                     transform=fig.transFigure, zorder=0))
    fig.patches.append(plt.Rectangle((0.105, 0.03), 0.005, alto, facecolor=color,
                                     edgecolor="none", transform=fig.transFigure, zorder=1))
    y = 0.03 + alto - 0.028
    fig.text(0.122, y, etq, fontsize=9, fontweight="bold", color=color, va="center")
    for linea in lineas:
        y -= 0.028
        fig.text(0.122, y, linea, fontsize=9, color=TINTA_2, va="center")


def guarda(fig, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)
    p = SALIDA / nombre
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"PNG  -> {p}")


base = (f"Ajuste Weibull  y = 100·(1 − e^−(x/{AL:.1f})^{BE:.3f})   ·   "
        f"R² = {R2:.5f}   ·   {T} puntos")

# ------------------------------------------------- 1. linealidad
fig, ax = lienzo("1 · Linealidad  ·  residuos contra valores ajustados",
                 base + "\nSi el modelo capta la forma, los residuos se reparten "
                        "sin patron alrededor del cero.")
ax.axhline(0, color=TINTA_3, lw=1, zorder=2)
ax.scatter(AJ, R, s=22, color=AZUL, alpha=0.75, edgecolors="none", zorder=4)
orden = np.argsort(AJ)
suave = np.poly1d(np.polyfit(AJ, R, 4))(AJ[orden])
ax.plot(AJ[orden], suave, color=NARANJA, lw=2, zorder=5, label="tendencia local")
ax.set_xlabel("valores ajustados (%)", labelpad=8)
ax.set_ylabel("residuo (observado − ajustado)", labelpad=8)
lg = ax.legend(frameon=False, fontsize=9, loc="lower right")
for t in lg.get_texts():
    t.set_color(TINTA_2)
curva_resid = np.abs(suave).max()
veredicto(fig, curva_resid < 1.0,
          f"La tendencia local se aparta del cero hasta {curva_resid:.2f} puntos "
          f"porcentuales (residuo máximo {np.abs(R).max():.2f}). "
          "Queda estructura que el modelo no capta.")
guarda(fig, "diag_1_linealidad.png")

# ------------------------------------------------- 2. independencia
dw = ((np.diff(R)) ** 2).sum() / (R ** 2).sum()
ac1 = np.corrcoef(R[:-1], R[1:])[0, 1]
fig, ax = lienzo("2 · Independencia  ·  residuos en el orden de los datos",
                 base + "\nSi son independientes, cambian de signo sin memoria. "
                        "Rachas largas del mismo lado delatan autocorrelación.")
ax.axhline(0, color=TINTA_3, lw=1, zorder=2)
ax.plot(X, R, color=AZUL, lw=1.6, zorder=4)
ax.fill_between(X, 0, R, where=R >= 0, color=AZUL, alpha=0.18, zorder=3)
ax.fill_between(X, 0, R, where=R < 0, color=NARANJA, alpha=0.18, zorder=3)
ax.set_xlabel("trial (orden de los datos)", labelpad=8)
ax.set_ylabel("residuo", labelpad=8)
ax.text(0.985, 0.94, f"Durbin-Watson = {dw:.3f}\nautocorrelación lag-1 = {ac1:.3f}",
        transform=ax.transAxes, fontsize=9.5, color=TINTA_2, ha="right", va="top",
        bbox=dict(facecolor=SUPERFICIE, edgecolor=REJILLA, boxstyle="round,pad=0.5"))
veredicto(fig, 1.5 < dw < 2.5,
          f"Durbin-Watson {dw:.3f} donde 2 sería independencia, y los residuos "
          f"consecutivos correlacionan {ac1:.3f}. Es inevitable: una curva acumulada "
          "contiene en cada punto todo lo anterior.")
guarda(fig, "diag_2_independencia.png")

# ------------------------------------------------- 3. homocedasticidad
fig, ax = lienzo("3 · Homocedasticidad  ·  dispersión contra nivel",
                 base + "\nSi la varianza es constante, la nube es una banda "
                        "horizontal. Si se abre o se cierra, no lo es.")
raiz = np.sqrt(np.abs(STD))
ax.scatter(AJ, raiz, s=22, color=AZUL, alpha=0.75, edgecolors="none", zorder=4)
suave3 = np.poly1d(np.polyfit(AJ, raiz, 3))(AJ[orden])
ax.plot(AJ[orden], suave3, color=NARANJA, lw=2, zorder=5, label="tendencia local")
ax.set_xlabel("valores ajustados (%)", labelpad=8)
ax.set_ylabel("√|residuo estandarizado|", labelpad=8)
lg = ax.legend(frameon=False, fontsize=9, loc="upper right")
for t in lg.get_texts():
    t.set_color(TINTA_2)
b = np.polyfit(AJ, R ** 2, 1)
r2bp = 1 - ((R ** 2 - np.polyval(b, AJ)) ** 2).sum() / ((R ** 2 - (R ** 2).mean()) ** 2).sum()
veredicto(fig, r2bp < 0.10,
          f"El tamaño del residuo depende del nivel ajustado (R² de r² contra el "
          f"ajustado = {r2bp:.3f}; 0 sería varianza constante). La dispersión "
          "cambia a lo largo de la curva.")
guarda(fig, "diag_3_homocedasticidad.png")

# ------------------------------------------------- 4. normalidad
sh = stats.shapiro(R)
fig, ax = lienzo("4 · Normalidad  ·  gráfico cuantil-cuantil",
                 base + "\nSi los residuos son normales, los puntos caen sobre "
                        "la diagonal. Las colas son lo que más se desvía.")
(osm, osr), (pend, inter, rq) = stats.probplot(R, dist="norm")
ax.plot([osm.min(), osm.max()], [pend * osm.min() + inter, pend * osm.max() + inter],
        color=TINTA_3, lw=1.3, ls=(0, (5, 3)), zorder=3, label="normal teórica")
ax.scatter(osm, osr, s=22, color=AZUL, alpha=0.75, edgecolors="none", zorder=4)
ax.set_xlabel("cuantiles teóricos", labelpad=8)
ax.set_ylabel("cuantiles de los residuos", labelpad=8)
lg = ax.legend(frameon=False, fontsize=9, loc="upper left")
for t in lg.get_texts():
    t.set_color(TINTA_2)
ax.text(0.985, 0.08, f"Shapiro-Wilk W = {sh.statistic:.4f}\np = {sh.pvalue:.2e}",
        transform=ax.transAxes, fontsize=9.5, color=TINTA_2, ha="right", va="bottom",
        bbox=dict(facecolor=SUPERFICIE, edgecolor=REJILLA, boxstyle="round,pad=0.5"))
veredicto(fig, sh.pvalue > 0.05,
          f"Shapiro-Wilk p = {sh.pvalue:.1e}, muy por debajo de 0,05: se rechaza "
          f"la normalidad. R² lineal del Q-Q = {rq**2:.4f}.")
guarda(fig, "diag_4_normalidad.png")

print(f"\nResumen: linealidad {'si' if np.abs(suave).max() < 1 else 'NO'} · "
      f"independencia {'si' if 1.5 < dw < 2.5 else 'NO'} · "
      f"homocedasticidad {'si' if r2bp < 0.10 else 'NO'} · "
      f"normalidad {'si' if sh.pvalue > 0.05 else 'NO'}")
