#!/usr/bin/env python3
"""Los cuatro graficos de plot(modelo) de R, en una rejilla 2x2.

Reproduce lo que sale de:

    m <- nls(pct_top1 ~ 100*(1-exp(-(trial/a)^b)), data = curva, ...)
    par(mfrow = c(2,2)); plot(m)

  1  Residuals vs Fitted      linealidad
  2  Normal Q-Q               normalidad
  3  Scale-Location           homocedasticidad
  4  Residuals vs Leverage    puntos influyentes, con distancia de Cook

Como el modelo es no lineal, el apalancamiento sale de la matriz sombrero
del JACOBIANO en el optimo, H = J(J'J)^-1 J', que es la linealizacion que
usa R para los mismos diagnosticos. Los tres puntos mas extremos de cada
panel van rotulados con su indice, como hace R.

    python3 analisis/diagnostico_2x2.py [--salida ~/Desktop]
"""
import argparse
import sqlite3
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
ap.add_argument("--corte", type=int, default=1)
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop"

AZUL, ROJO, TINTA, TINTA_2, TINTA_3 = "#2a78d6", "#d6281e", "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE = "#e8e8e4", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
    "axes.edgecolor": TINTA_3, "axes.linewidth": 0.8,
    "axes.labelcolor": TINTA_2, "text.color": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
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
    d, p, a = {}, 0, None
    for i, (ids, npv) in enumerate(sorted(
            con.execute("SELECT ids, npv FROM evaluaciones WHERE run_id=?", (f"enum_sc{e}",)),
            key=lambda r: -r[1]), 1):
        if npv != a:
            p, a = i, npv
        d[ids] = p
    RANK[e] = d
CURVAS = []
for e in ESC:
    for s in SEM:
        m, acc = 10 ** 9, []
        for (ids,) in con.execute(
                "SELECT ids FROM evaluaciones WHERE run_id=? AND metodo='tpe' ORDER BY trial",
                (f"{ARGS.tanda}_sc{e}_s{s}",)):
            m = min(m, RANK[e][ids])
            acc.append(m)
        CURVAS.append(acc)
N, T = len(CURVAS), len(CURVAS[0])
X = np.arange(1, T + 1, dtype=float)
Y = np.array([100 * sum(1 for c in CURVAS if c[t - 1] <= ARGS.corte) / N for t in X.astype(int)])

f = lambda x, al, be: 100 * (1 - np.exp(-(x / al) ** be))
(AL, BE), _ = optimize.curve_fit(f, X, Y, p0=[50, 0.85], maxfev=200000)
AJ, R = f(X, AL, BE), Y - f(X, AL, BE)
P = 2
S2 = (R ** 2).sum() / (T - P)

#: Apalancamiento por la matriz sombrero del jacobiano. En un modelo no
#: lineal no hay una X con la que armarla, asi que se usa la derivada del
#: modelo respecto de cada parametro en el optimo: es la linealizacion que
#: aplica R para estos mismos diagnosticos.
h = 1e-6
J = np.column_stack([(f(X, AL + h, BE) - f(X, AL - h, BE)) / (2 * h),
                     (f(X, AL, BE + h) - f(X, AL, BE - h)) / (2 * h)])
H = J @ np.linalg.inv(J.T @ J) @ J.T
LEV = np.clip(np.diag(H), 1e-12, 1 - 1e-9)
STD = R / np.sqrt(S2 * (1 - LEV))
COOK = STD ** 2 / P * LEV / (1 - LEV)

fig = plt.figure(figsize=(11.5, 9.6))
fig.text(0.5, 0.968, "Diagnóstico del ajuste Weibull  ·  plot(modelo) en 2×2",
         fontsize=15, fontweight="bold", color=TINTA, ha="center")
fig.text(0.5, 0.937,
         f"y = 100·(1 − e^−(x/{AL:.2f})^{BE:.3f})     R² = "
         f"{1-(R**2).sum()/((Y-Y.mean())**2).sum():.5f}     n = {T}",
         fontsize=9.5, color=TINTA_2, ha="center")


def rotula(ax, xs, ys, cuantos=3):
    """Los puntos mas extremos, rotulados con su indice. R hace lo mismo
    para que se pueda ir a mirar la observacion concreta."""
    for i in np.argsort(-np.abs(ys))[:cuantos]:
        ax.annotate(str(int(X[i])), (xs[i], ys[i]), textcoords="offset points",
                    xytext=(5, 3), fontsize=7.5, color=TINTA_3)


def suave(ax, xs, ys):
    o = np.argsort(xs)
    ax.plot(xs[o], np.poly1d(np.polyfit(xs, ys, 4))(xs[o]), color=ROJO, lw=1.6, zorder=5)


def base(ax, tit, xl, yl):
    ax.set_title(tit, fontsize=11, fontweight="bold", color=TINTA, pad=9)
    ax.set_xlabel(xl, labelpad=5)
    ax.set_ylabel(yl, labelpad=5)
    ax.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color=TINTA_3)


ax = fig.add_axes([0.075, 0.555, 0.385, 0.315])
ax.axhline(0, color=TINTA_3, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.scatter(AJ, R, s=14, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, AJ, R); rotula(ax, AJ, R)
base(ax, "Residuals vs Fitted", "valores ajustados", "residuos")

ax = fig.add_axes([0.585, 0.555, 0.385, 0.315])
(osm, osr), (pend, inter, rq) = stats.probplot(STD, dist="norm")
ax.plot([osm.min(), osm.max()], [osm.min(), osm.max()], color=TINTA_3, lw=0.9,
        ls=(0, (4, 3)), zorder=2)
ax.scatter(osm, osr, s=14, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
base(ax, "Normal Q-Q", "cuantiles teóricos", "residuos estandarizados")
ax.text(0.97, 0.06, f"Shapiro-Wilk p = {stats.shapiro(R).pvalue:.1e}",
        transform=ax.transAxes, fontsize=8, color=TINTA_2, ha="right")

ax = fig.add_axes([0.075, 0.155, 0.385, 0.315])
raiz = np.sqrt(np.abs(STD))
ax.scatter(AJ, raiz, s=14, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, AJ, raiz); rotula(ax, AJ, raiz)
base(ax, "Scale-Location", "valores ajustados", "√|residuos estandarizados|")

ax = fig.add_axes([0.585, 0.155, 0.385, 0.315])
ax.axhline(0, color=TINTA_3, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.scatter(LEV, STD, s=14, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, LEV, STD); rotula(ax, LEV, STD)
lim = (STD.min() * 1.25, STD.max() * 1.25)
lv = np.linspace(max(LEV.min(), 1e-4), LEV.max() * 1.02, 200)
visible = False
for cd, est in ((0.5, (0, (5, 3))), (1.0, (0, (2, 2)))):
    for signo in (1, -1):
        yy = signo * np.sqrt(cd * P * (1 - lv) / lv)
        if (yy > lim[0]).any() and (yy < lim[1]).any():
            ax.plot(lv, yy, color=ROJO, lw=0.9, ls=est, zorder=3)
            visible = True
ax.set_ylim(*lim)
ax.set_xlim(0, LEV.max() * 1.05)
base(ax, "Residuals vs Leverage", "apalancamiento", "residuos estandarizados")
# Los contornos de Cook solo se anuncian si alguno entra en el eje: con
# Cook maximo de 0,058 quedan fuera de la figura, y una leyenda de algo
# que no se dibuja hace buscar una linea que no esta.
ax.text(0.03, 0.94,
        ("— — distancia de Cook 0,5 y 1" if visible else
         f"ningún punto influyente: Cook máximo {COOK.max():.3f},\n"
         f"muy por debajo de 0,5. Apalancamiento máximo {LEV.max():.3f}."),
        transform=ax.transAxes, fontsize=7.5, color=ROJO if visible else TINTA_2,
        va="top")

dw = ((np.diff(R)) ** 2).sum() / (R ** 2).sum()
fig.text(0.5, 0.045,
         f"Durbin-Watson = {dw:.3f} (2 sería independencia) · autocorrelación lag-1 = "
         f"{np.corrcoef(R[:-1], R[1:])[0,1]:.3f}. Los residuos de una curva acumulada "
         "están correlacionados por construcción:\nel ajuste describe bien la forma, pero "
         "su inferencia no es válida. Para eso, survreg() sobre las "
         f"{N} corridas independientes.",
         fontsize=8.5, color=TINTA_3, ha="center")

SALIDA.mkdir(parents=True, exist_ok=True)
p = SALIDA / "diagnostico_2x2.png"
fig.savefig(p, dpi=200)
plt.close(fig)
print(f"PNG  -> {p}")
print(f"  Durbin-Watson {dw:.3f} · Shapiro p {stats.shapiro(R).pvalue:.2e} · "
      f"Cook max {COOK.max():.3f} · apalancamiento max {LEV.max():.3f}")
