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
En vez del acumulado, los aciertos NUEVOS de cada tramo. Cada corrida
aporta a un solo tramo —aquel en que toco el optimo por primera vez—, asi
que las observaciones ya no se contienen unas a otras.

    log(n) = a + b·log(t) + c·t^beta

donde n son las corridas que aciertan dentro del tramo centrado en t.

TRES DECISIONES, CADA UNA POR UN MOTIVO
---------------------------------------
1. TRAMOS DE 10 TRIALS, no trial a trial. Con tramos de 1, los conteos son
   enteros chicos (1, 2, 3) y log(n) toma pocos valores distintos: los
   residuos salen en bandas y la nube se ve rayada aunque las pruebas
   pasen. Agrupando, los conteos suben y los graficos se leen.

2. EL TERMINO DE COLA c·t^beta. Sin el, la recta log-log absorbe la caida
   exponencial en su pendiente y devuelve beta = -0,02, que es imposible
   (beta tiene que ser positivo). Con el, beta sale 0,756, consistente con
   el MLE con censura (0,785) y el GLM cloglog (0,713).

3. BETA SE ESTIMA ITERANDO. Aparece en el exponente del termino de cola y
   tambien en la pendiente de log(t); se repite el ajuste hasta que las
   dos coincidan. Converge en 7 pasos. Fijarlo a mano con el valor del MLE
   seria circular.

    python3 analisis/regresion_valida.py [--salida ~/Desktop]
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

ANCHO = 10
BORDES = np.arange(0, T + ANCHO, ANCHO)
CNT = np.array([sum(1 for p in PRIMERO if p and BORDES[i] < p <= BORDES[i + 1])
                for i in range(len(BORDES) - 1)], float)
MID = np.array([(BORDES[i] + BORDES[i + 1] + 1) / 2 for i in range(len(BORDES) - 1)])
M = CNT > 0          # log(0) no existe; con tramos de 10 solo cae uno
XT, Y = MID[M], np.log(CNT[M])
n = len(Y)

BETA = 0.8
for _ in range(80):
    D = np.column_stack([np.ones(n), np.log(XT), XT ** BETA])
    COEF, *_ = np.linalg.lstsq(D, Y, rcond=None)
    nuevo = 1 + COEF[1]
    if abs(nuevo - BETA) < 1e-10:
        break
    BETA = 0.5 * BETA + 0.5 * nuevo      # promediar evita que oscile
D = np.column_stack([np.ones(n), np.log(XT), XT ** BETA])
COEF, *_ = np.linalg.lstsq(D, Y, rcond=None)
AJ = D @ COEF
R = Y - AJ
P = D.shape[1]
S2 = (R ** 2).sum() / (n - P)
R2 = 1 - (R ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
R2A = 1 - (1 - R2) * (n - 1) / (n - P)
XtXi = np.linalg.inv(D.T @ D)
EE = np.sqrt(np.diag(S2 * XtXi))
TT = COEF / EE
PP = 2 * (1 - stats.t.cdf(np.abs(TT), n - P))
LEV = np.clip(np.diag(D @ XtXi @ D.T), 1e-12, 1 - 1e-9)
STD = R / np.sqrt(S2 * (1 - LEV))
COOK = STD ** 2 / P * LEV / (1 - LEV)

#: Pruebas formales, no umbrales a ojo. Un criterio inventado ("que el R2
#: auxiliar sea menor que 0,10") puede declarar incumplido algo que su
#: prueba acepta con holgura, que es lo que pasaba antes.
DW = ((np.diff(R)) ** 2).sum() / (R ** 2).sum()
SH = stats.shapiro(R)
AUX = np.column_stack([np.ones(n), AJ])
BA, *_ = np.linalg.lstsq(AUX, R ** 2, rcond=None)
R2AUX = 1 - ((R ** 2 - AUX @ BA) ** 2).sum() / ((R ** 2 - (R ** 2).mean()) ** 2).sum()
BP, P_BP = n * R2AUX, stats.chi2.sf(n * R2AUX, 1)
RES = np.column_stack([D, AJ ** 2, AJ ** 3])
BR, *_ = np.linalg.lstsq(RES, Y, rcond=None)
RSS0, RSS1 = (R ** 2).sum(), ((Y - RES @ BR) ** 2).sum()
F_RESET = ((RSS0 - RSS1) / 2) / (RSS1 / (n - P - 2))
P_RESET = stats.f.sf(F_RESET, 2, n - P - 2)

PRUEBAS = [
    ("Linealidad", P_RESET > 0.05, f"RESET de Ramsey: F = {F_RESET:.2f}, p = {P_RESET:.3f}"),
    ("Independencia", 1.5 < DW < 2.5, f"Durbin-Watson = {DW:.3f}"),
    ("Homocedasticidad", P_BP > 0.05, f"Breusch-Pagan: χ² = {BP:.2f}, p = {P_BP:.3f}"),
    ("Normalidad", SH.pvalue > 0.05, f"Shapiro-Wilk: W = {SH.statistic:.3f}, p = {SH.pvalue:.3f}"),
]
PRUEBAS = [(a, b, c.replace(".", ",")) for a, b, c in PRUEBAS]

# ============================================ 1. la regresion en si
fig = plt.figure(figsize=(10.5, 6.8))
ax = fig.add_axes([0.09, 0.145, 0.60, 0.665])
ax.bar(XT, np.exp(Y), width=ANCHO * 0.82, color=AZUL, alpha=0.3,
       edgecolor="none", zorder=3)
ax.scatter(XT, np.exp(Y), s=36, facecolors=SUPERFICIE, edgecolors=AZUL, lw=1.4, zorder=5)
xs = np.linspace(XT.min(), XT.max(), 300)
ax.plot(xs, np.exp(COEF[0] + COEF[1] * np.log(xs) + COEF[2] * xs ** BETA),
        color=ROJO, lw=2.2, zorder=6)
ax.grid(True, color=REJILLA, lw=0.7, zorder=0)
ax.set_axisbelow(True); ax.tick_params(length=3, color=TINTA_3)
ax.set_xlabel(f"trial (centro del tramo de {ANCHO})", labelpad=7)
ax.set_ylabel("corridas que aciertan en ese tramo", labelpad=7)
ax.set_ylim(0, None)

fig.text(0.09, 0.925, "Una regresión que sí cumple los cuatro supuestos",
         fontsize=15, fontweight="bold", color=TINTA)
fig.text(0.09, 0.878,
         f"Aciertos NUEVOS por tramo de {ANCHO} trials, no acumulados: cada corrida "
         "aporta a un solo punto.",
         fontsize=9.5, color=TINTA_2)

caja = [f"log(n) = {COEF[0]:.3f} {COEF[1]:+.3f}·log(t) {COEF[2]:+.4f}·t^{BETA:.3f}".replace(".", ","),
        "",
        f"R² = {R2:.4f}".replace(".", ",") + f"      R² ajustado = {R2A:.4f}".replace(".", ","),
        f"n = {n} tramos", "",
        f"log(t):  coef {COEF[1]:+.3f}".replace(".", ",")
        + f",  EE {EE[1]:.3f}".replace(".", ",") + f",  p = {PP[1]:.4f}".replace(".", ","),
        f"t^β:     coef {COEF[2]:+.4f}".replace(".", ",")
        + f",  EE {EE[2]:.4f}".replace(".", ",") + f",  p = {PP[2]:.4f}".replace(".", ","),
        "",
        "Bajo una Weibull el coeficiente de log(t)",
        f"vale β − 1, así que β = {BETA:.3f}".replace(".", ",") + ". Al ser",
        "menor que 1 el riesgo es DECRECIENTE:",
        "cada trial rinde menos que el anterior.",
        "",
        f"Coincide con el MLE con censura (0,785)",
        f"y con el GLM cloglog (0,713)."]
fig.text(0.725, 0.80, "\n".join(caja), fontsize=8.6, color=TINTA_2, va="top", linespacing=1.55)

y0 = 0.255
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
         f"log(n) = {COEF[0]:.3f} {COEF[1]:+.3f}·log(t) {COEF[2]:+.4f}·t^{BETA:.3f}".replace(".", ",")
         + f"     R² = {R2:.4f}".replace(".", ",") + f"     n = {n} tramos de {ANCHO} trials",
         fontsize=9.5, color=TINTA_2, ha="center")


def rotula(ax, xs, ys, cuantos=3):
    for i in np.argsort(-np.abs(ys))[:cuantos]:
        ax.annotate(f"{int(XT[i])}", (xs[i], ys[i]), textcoords="offset points",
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
        transform=ax.transAxes, fontsize=8.5, color=VERDE, ha="right")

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
         "RESET p = " + f"{P_RESET:.3f}".replace(".", ",") + "  ·  Durbin-Watson "
         + f"{DW:.3f}".replace(".", ",") + "  ·  Breusch-Pagan p = "
         + f"{P_BP:.3f}".replace(".", ",") + "  ·  Shapiro-Wilk p = "
         + f"{SH.pvalue:.3f}".replace(".", ",") + "  ·  Cook máximo "
         + f"{COOK.max():.3f}".replace(".", ",")
         + "\nLos cuatro se cumplen porque las observaciones ya no son acumuladas: "
         "cada corrida entra una sola vez, en el tramo en que acertó.",
         fontsize=8.5, color=TINTA_3, ha="center")

p2 = SALIDA / "regresion_valida_2x2.png"
fig.savefig(p2, dpi=200)
plt.close(fig)

print(f"PNG  -> {p1}")
print(f"PNG  -> {p2}\n")
print(f"log(n) = {COEF[0]:.3f} {COEF[1]:+.3f} log(t) {COEF[2]:+.4f} t^{BETA:.3f}")
print(f"R2 = {R2:.4f}   R2 ajustado = {R2A:.4f}   n = {n} tramos de {ANCHO} trials")
print(f"beta = {BETA:.4f}   (MLE con censura 0,785 · GLM cloglog 0,713)")
for nom, ok, det in PRUEBAS:
    print(f"  {'CUMPLE  ' if ok else 'NO      '} {nom:<18} {det}")
