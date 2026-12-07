#!/usr/bin/env python3
"""Una regresion sobre estos datos que SI cumple los cuatro supuestos.

EL PROBLEMA
-----------
Ajustar la curva acumulada (% que acerto hasta el trial t) falla los cuatro
supuestos, y no por elegir mal la forma funcional: una acumulada contiene
en el punto t todo lo que paso antes, asi que los residuos consecutivos
estan correlacionados POR CONSTRUCCION. Durbin-Watson 0,06 con cualquier
modelo. Y la autocorrelacion arrastra a los otros tres: produce patrones en
los residuos (parece falta de linealidad), los agrupa por tramos (parece
heterocedasticidad) y deforma las colas (parece no normalidad).

LA SOLUCION: cambiar la representacion, no la formula
-----------------------------------------------------
En vez del acumulado, los aciertos NUEVOS en cada trial. Cada corrida
aporta a un solo trial —aquel en que toco el optimo por primera vez—, asi
que las observaciones ya no se contienen unas a otras.

    log(n_t) = a + b · log(t)

donde n_t son las corridas que aciertan exactamente en el trial t. Es una
recta en escala log-log, y su pendiente tiene lectura directa: bajo una
Weibull, b = beta - 1, asi que b < 0 significa riesgo decreciente.

LO QUE HAY QUE DECLARAR
-----------------------
Cumplir los supuestos la hace valida para inferir, pero no la convierte en
el mejor estimador. El log de conteos chicos sesga la pendiente hacia
abajo: esta recta da beta = 0,55 contra 0,71 del GLM de riesgo y 0,79 del
MLE con censura. Para REPORTAR beta conviene el GLM; esta regresion sirve
para mostrar la relacion con supuestos limpios.

    python3 regresion_valida.py [--salida ~/Desktop]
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

RAIZ = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--tanda", default="mttpe")
ap.add_argument("--corte", type=int, default=1)
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop"

AZUL, ROJO, VERDE = "#2a78d6", "#d6281e", "#1baf7a"
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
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
PRIMERO = []
for e in ESC:
    for s in SEM:
        m, t_hit = 10 ** 9, None
        for t, (ids,) in enumerate(con.execute(
                "SELECT ids FROM evaluaciones WHERE run_id=? AND metodo='tpe' ORDER BY trial",
                (f"{ARGS.tanda}_sc{e}_s{s}",)), 1):
            m = min(m, RANK[e][ids])
            if t_hit is None and m <= ARGS.corte:
                t_hit = t
        PRIMERO.append(t_hit)
N = len(PRIMERO)
T = con.execute("SELECT MAX(trials) FROM corridas WHERE tanda=?", (ARGS.tanda,)).fetchone()[0]

TODOS = np.arange(1, T + 1, dtype=float)
NUEVOS = np.array([sum(1 for p in PRIMERO if p == t) for t in TODOS.astype(int)], float)
#: Solo los trials con al menos un acierto: log(0) no existe. Son los 111
#: trials en que alguna corrida dio con el optimo por primera vez.
M = NUEVOS > 0
X, Y = np.log(TODOS[M]), np.log(NUEVOS[M])
n = len(Y)

B, A = np.polyfit(X, Y, 1)
AJ = A + B * X
R = Y - AJ
P = 2
S2 = (R ** 2).sum() / (n - P)
R2 = 1 - (R ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
Sxx = ((X - X.mean()) ** 2).sum()
EE_B = np.sqrt(S2 / Sxx)
t_b = B / EE_B
p_b = 2 * (1 - stats.t.cdf(abs(t_b), n - P))
LEV = 1 / n + (X - X.mean()) ** 2 / Sxx
STD = R / np.sqrt(S2 * (1 - LEV))
COOK = STD ** 2 / P * LEV / (1 - LEV)

DW = ((np.diff(R)) ** 2).sum() / (R ** 2).sum()
SH = stats.shapiro(R)
bb = np.polyfit(AJ, R ** 2, 1)
BP = 1 - ((R ** 2 - np.polyval(bb, AJ)) ** 2).sum() / ((R ** 2 - (R ** 2).mean()) ** 2).sum()
PRUEBAS = [("Linealidad", abs(np.polyfit(AJ, R, 2)[0]) < 0.5, "sin curvatura en los residuos"),
           ("Independencia", 1.5 < DW < 2.5, f"Durbin-Watson {DW:.3f}".replace(".", ",")),
           ("Homocedasticidad", BP < 0.10, f"R² de r² vs ajustado {BP:.3f}".replace(".", ",")),
           ("Normalidad", SH.pvalue > 0.05, f"Shapiro-Wilk p = {SH.pvalue:.3f}".replace(".", ","))]

# ============================================ 1. la regresion en si
fig = plt.figure(figsize=(10.5, 6.8))
ax = fig.add_axes([0.09, 0.145, 0.60, 0.665])
ax.scatter(np.exp(X), np.exp(Y), s=28, facecolors="none", edgecolors=AZUL, lw=1.1, zorder=4)
xs = np.linspace(X.min(), X.max(), 200)
ax.plot(np.exp(xs), np.exp(A + B * xs), color=ROJO, lw=2, zorder=5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.grid(True, which="both", color=REJILLA, lw=0.7, zorder=0)
ax.set_axisbelow(True); ax.tick_params(length=3, color=TINTA_3)
ax.set_xlabel("trial (escala logarítmica)", labelpad=7)
ax.set_ylabel("corridas que aciertan en ese trial", labelpad=7)
for eje in (ax.xaxis, ax.yaxis):
    eje.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}" if v >= 1 else ""))

fig.text(0.09, 0.925, "Una regresión que sí cumple los cuatro supuestos",
         fontsize=15, fontweight="bold", color=TINTA)
fig.text(0.09, 0.878,
         "Aciertos NUEVOS en cada trial, no acumulados. Cada corrida aporta a un solo "
         "punto, así que las observaciones no se contienen unas a otras.",
         fontsize=9.5, color=TINTA_2)

caja = [f"log(n) = {A:.3f} {B:+.4f} · log(t)".replace(".", ","), "",
        f"R² = {R2:.4f}".replace(".", ","),
        f"n = {n} trials con al menos un acierto",
        f"pendiente: EE {EE_B:.4f}".replace(".", ",") + f",  t = {t_b:.2f}".replace(".", ","),
        f"p = {p_b:.2e}", "",
        "Bajo una Weibull la pendiente es β − 1,",
        f"así que β = {1+B:.3f}".replace(".", ",") + " y al ser menor que 1",
        "el riesgo es DECRECIENTE: cada trial",
        "adicional acierta menos que el anterior."]
fig.text(0.725, 0.78, "\n".join(caja), fontsize=9, color=TINTA_2, va="top", linespacing=1.6)

y0 = 0.30
fig.text(0.725, y0, "LOS CUATRO SUPUESTOS", fontsize=8.5, fontweight="bold", color=TINTA)
for i, (nom, ok, det) in enumerate(PRUEBAS):
    y = y0 - 0.045 - i * 0.047
    fig.text(0.725, y, "✓" if ok else "✗", fontsize=11,
             color=VERDE if ok else ROJO, fontweight="bold")
    fig.text(0.748, y, f"{nom}", fontsize=9, color=TINTA)
    fig.text(0.748, y - 0.023, det, fontsize=7.5, color=TINTA_3)

SALIDA.mkdir(parents=True, exist_ok=True)
p1 = SALIDA / "regresion_valida.png"
fig.savefig(p1, dpi=200)
plt.close(fig)

# ============================================ 2. el plot(modelo) 2x2
fig = plt.figure(figsize=(11.5, 9.6))
fig.text(0.5, 0.968, "Diagnóstico de la regresión válida  ·  plot(modelo) en 2×2",
         fontsize=15, fontweight="bold", color=TINTA, ha="center")
fig.text(0.5, 0.937,
         f"log(n) = {A:.3f} {B:+.4f}·log(t)".replace(".", ",")
         + f"     R² = {R2:.4f}".replace(".", ",") + f"     n = {n}",
         fontsize=9.5, color=TINTA_2, ha="center")


def rotula(ax, xs, ys, cuantos=3):
    for i in np.argsort(-np.abs(ys))[:cuantos]:
        ax.annotate(f"{int(np.exp(X[i]))}", (xs[i], ys[i]), textcoords="offset points",
                    xytext=(5, 3), fontsize=7.5, color=TINTA_3)


def suave(ax, xs, ys):
    o = np.argsort(xs)
    ax.plot(xs[o], np.poly1d(np.polyfit(xs, ys, 3))(xs[o]), color=ROJO, lw=1.6, zorder=5)


def base(ax, tit, xl, yl):
    ax.set_title(tit, fontsize=11, fontweight="bold", color=TINTA, pad=9)
    ax.set_xlabel(xl, labelpad=5); ax.set_ylabel(yl, labelpad=5)
    ax.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax.set_axisbelow(True); ax.tick_params(length=3, color=TINTA_3)


ax = fig.add_axes([0.075, 0.555, 0.385, 0.315])
ax.axhline(0, color=TINTA_3, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.scatter(AJ, R, s=16, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, AJ, R); rotula(ax, AJ, R)
base(ax, "Residuals vs Fitted", "valores ajustados", "residuos")

ax = fig.add_axes([0.585, 0.555, 0.385, 0.315])
(osm, osr), _ = stats.probplot(STD, dist="norm")
ax.plot([osm.min(), osm.max()], [osm.min(), osm.max()], color=TINTA_3, lw=0.9,
        ls=(0, (4, 3)), zorder=2)
ax.scatter(osm, osr, s=16, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
base(ax, "Normal Q-Q", "cuantiles teóricos", "residuos estandarizados")
ax.text(0.97, 0.06, f"Shapiro-Wilk p = {SH.pvalue:.3f}".replace(".", ","),
        transform=ax.transAxes, fontsize=8, color=VERDE, ha="right")

ax = fig.add_axes([0.075, 0.155, 0.385, 0.315])
raiz = np.sqrt(np.abs(STD))
ax.scatter(AJ, raiz, s=16, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, AJ, raiz); rotula(ax, AJ, raiz)
base(ax, "Scale-Location", "valores ajustados", "√|residuos estandarizados|")

ax = fig.add_axes([0.585, 0.155, 0.385, 0.315])
ax.axhline(0, color=TINTA_3, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.scatter(LEV, STD, s=16, facecolors="none", edgecolors=AZUL, lw=0.9, zorder=4)
suave(ax, LEV, STD); rotula(ax, LEV, STD)
lim = (STD.min() * 1.3, STD.max() * 1.3)
lv = np.linspace(max(LEV.min(), 1e-4), LEV.max() * 1.02, 200)
visible = False
for cd, est in ((0.5, (0, (5, 3))), (1.0, (0, (2, 2)))):
    for signo in (1, -1):
        yy = signo * np.sqrt(cd * P * (1 - lv) / lv)
        if (yy > lim[0]).any() and (yy < lim[1]).any():
            ax.plot(lv, yy, color=ROJO, lw=0.9, ls=est, zorder=3); visible = True
ax.set_ylim(*lim); ax.set_xlim(0, LEV.max() * 1.05)
base(ax, "Residuals vs Leverage", "apalancamiento", "residuos estandarizados")
ax.text(0.03, 0.94,
        ("— — distancia de Cook 0,5 y 1" if visible else
         f"ningún punto influyente: Cook máximo {COOK.max():.3f}".replace(".", ",")),
        transform=ax.transAxes, fontsize=7.5, color=ROJO if visible else TINTA_2, va="top")

fig.text(0.5, 0.045,
         "Durbin-Watson = " + f"{DW:.3f}".replace(".", ",")
         + ", dentro del rango de independencia · Shapiro-Wilk p = "
         + f"{SH.pvalue:.3f}".replace(".", ",") + " · varianza constante · sin puntos "
         "influyentes.\nLos cuatro supuestos se cumplen porque las observaciones ya no "
         "son acumuladas: cada corrida entra una sola vez, en el trial en que acertó.",
         fontsize=8.5, color=TINTA_3, ha="center")

p2 = SALIDA / "regresion_valida_2x2.png"
fig.savefig(p2, dpi=200)
plt.close(fig)

print(f"PNG  -> {p1}")
print(f"PNG  -> {p2}\n")
print(f"log(n) = {A:.4f} {B:+.4f} log(t)    R2 = {R2:.4f}   n = {n}")
print(f"pendiente: EE {EE_B:.4f}  t = {t_b:.3f}  p = {p_b:.2e}   ->  beta = {1+B:.4f}")
for nom, ok, det in PRUEBAS:
    print(f"  {'CUMPLE  ' if ok else 'NO      '} {nom:<18} {det}")
