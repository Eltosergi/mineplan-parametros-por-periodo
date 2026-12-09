#!/usr/bin/env python3
"""Informe de la tanda masiva: TPE vs Random Search vs GridSearch.

Lo que hace distinta a esta tanda de las anteriores es la FASE DE
ENUMERACION: GridSearch con k=11 evalua las 3003 secuencias validas de cada
escenario, o sea el espacio entero. Por primera vez hay un OPTIMO EXACTO, y
entonces el resultado de cada corrida se puede expresar como BRECHA al
optimo (%) en vez de "el mejor VAN que alguien encontro". Esa es la unidad
de todo el informe.

GridSearch no se corrio aparte: toda rejilla de k niveles es un subconjunto
del espacio, asi que las once resoluciones (1, 6, 21, 56 ... 3003 puntos)
salen filtrando la enumeracion, sin una evaluacion extra.

Solo datos: tablas y graficos, sin interpretacion. Las definiciones de cada
columna van al pie de su tabla.

    python3 analisis/informe_finde.py [--salida ~/Desktop/resultados/informe_finde]
"""
import argparse
import csv
import collections
import json
import math
import random
import sqlite3
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import optimize
from scipy.stats import linregress, wilcoxon

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import capacity_problem as cp
from optimizers.optimizer_gridsearch import grid_levels, grid_points, pool_by_h

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"),
                help="Base SQLite (se reconstruye con python3 datos.py).")
ap.add_argument("--tanda", default="fds", help="Prefijo de la tanda (default: %(default)s).")
ap.add_argument("--salida", default=None)
ap.add_argument("--titulo", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop/resultados/informe_finde"

METODOS = {"tpe": "TPE", "random_search": "Random Search", "gridsearch": "GridSearch"}
CLAVES = ["tpe", "random_search", "gridsearch"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
COLOR = dict(zip(CLAVES, SERIES))
#: Los metodos tienen color propio y no se presta: azul SIEMPRE es TPE.
#: Para magnitudes que no son metodos (optimo / media / peor, rango) va
#: esta escala aparte, de mejor a peor, que no colisiona con esa identidad.
ESCALA = ["#1baf7a", "#eda100", "#eb6834"]
NEUTRO = "#eda100"
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE = "#e8e8e4", "#fcfcfb"
CORTES = (20, 40, 60)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
    "axes.edgecolor": REJILLA, "axes.linewidth": 0.8,
    "axes.labelcolor": TINTA_2, "text.color": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def mil(x, dec=0):
    s = f"{abs(x):,.{dec}f}".replace(",", "@").replace(".", ",").replace("@", ".")
    return ("−" if x < 0 else "") + s


def pct(x, dec=3):
    return f"{x:.{dec}f}".replace(".", ",") + " %"


# ============================================================ los datos
con = sqlite3.connect(ARGS.db)
con.row_factory = sqlite3.Row

ESC = [r[0] for r in con.execute(
    "SELECT escenario FROM corridas WHERE tanda='enum' ORDER BY escenario")]
if not ESC:
    sys.exit("No hay enumeraciones (tanda 'enum') en la base. Corre python3 datos.py")
SEM = [r[0] for r in con.execute(
    "SELECT DISTINCT semilla FROM corridas WHERE tanda=? AND metodo='tpe' ORDER BY semilla",
    (ARGS.tanda,))]
TRIALS = con.execute("SELECT MAX(trials) FROM corridas WHERE tanda=? AND metodo='tpe'",
                     (ARGS.tanda,)).fetchone()[0]

#: El optimo exacto y su secuencia, de la enumeracion de las 3003.
OPT, OPT_IDS, PEOR = {}, {}, {}
for e in ESC:
    mx, mn = con.execute("SELECT MAX(npv), MIN(npv) FROM evaluaciones WHERE run_id=?",
                         (f"enum_sc{e}",)).fetchone()
    OPT[e], PEOR[e] = mx, mn
    OPT_IDS[e] = con.execute("SELECT ids FROM evaluaciones WHERE run_id=? AND npv=?",
                             (f"enum_sc{e}", mx)).fetchone()[0]

#: Curva de mejor VAN acumulado: CURVA[metodo][(esc, semilla)][t-1].
CURVA = {k: {} for k in ("tpe", "random_search")}
TIEMPO = {k: {} for k in ("tpe", "random_search")}
for e in ESC:
    for s in SEM:
        rid = f"{ARGS.tanda}_sc{e}_s{s}"
        for k in CURVA:
            v = [r[0] for r in con.execute(
                "SELECT npv FROM evaluaciones WHERE run_id=? AND metodo=? ORDER BY trial",
                (rid, k))]
            mejor, acc = -float("inf"), []
            for x in v:
                mejor = max(mejor, x)
                acc.append(mejor)
            CURVA[k][(e, s)] = acc
            fila = con.execute("""SELECT t_mineplan, t_total FROM corridas
                                  WHERE run_id=? AND metodo=?""", (rid, k)).fetchone()
            TIEMPO[k][(e, s)] = (fila[0], fila[1]) if fila else (0.0, 0.0)

PARES = [(e, s) for e in ESC for s in SEM]


def brecha(k, par, t=None):
    """Brecha al optimo EXACTO en %, tras t evaluaciones. Es la unidad de
    todo el informe: sin la enumeracion solo se podria comparar un metodo
    contra otro, no contra la verdad."""
    e = par[0]
    v = CURVA[k][par][(t or TRIALS) - 1]
    return 100 * (OPT[e] - v) / OPT[e]


# ====================================================== intervalos
#: Replicas del bootstrap. 2000 basta para un IC al 95 %: el error de
#: Monte Carlo en los percentiles 2,5 y 97,5 ya queda por debajo de la
#: precision con que se reportan.
B_REPLICAS = 2000
B_SEMILLA = 7


def ic_bootstrap(estadistico, B=B_REPLICAS):
    """IC 95 % por BOOTSTRAP DE CONGLOMERADOS: se remuestrean primero los
    escenarios y despues, dentro de cada uno, las semillas.

    Hacerlo plano sobre las corridas seria incorrecto y daria intervalos
    demasiado estrechos: las corridas no son independientes entre si, un
    escenario entero puede ser facil o dificil (en el 11 y el 64 TPE acierta
    con las 50 semillas; en el 117, con 11). La incertidumbre dominante es
    QUE ESCENARIOS tocaron, no que semillas, y eso solo lo captura
    remuestrear al nivel del escenario.

    `estadistico` recibe [(escenario, [semillas])] y devuelve un numero."""
    rnd = random.Random(B_SEMILLA)
    out = []
    for _ in range(B):
        muestra = [(rnd.choice(ESC), [rnd.choice(SEM) for _ in SEM]) for _ in ESC]
        out.append(estadistico(muestra))
    out.sort()
    return out[int(0.025 * B)], out[int(0.975 * B)]


def ic_wilson(exitos, n, z=1.959964):
    """IC 95 % de una proporcion por el metodo de Wilson. No el normal
    (p ± z·sqrt(p(1−p)/n)): con proporciones cerca de 0 o de 1 ese da
    limites fuera de [0, 1] y cobertura real muy por debajo del 95 %, y aca
    hay varias celdas con 50/50 y con 0/50."""
    if n == 0:
        return 0.0, 0.0
    p = exitos / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    medio = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centro - medio), min(1.0, centro + medio)


def fmt_ic(a, b, dec=3, suf=" %"):
    return f"[{a:.{dec}f}; {b:.{dec}f}]".replace(".", ",") + suf


#: Solo la rejilla COMPLETA (k = todos los IDs elegibles), que es la que se
#: corrio de verdad y la unica comparable.
#:
#: Las resoluciones intermedias se quitaron a proposito. Una rejilla de k<11
#: niveles no es "GridSearch con presupuesto k": es GridSearch con UNA
#: eleccion particular de niveles, y el resultado depende de esa eleccion
#: mucho mas que del tamano. Con k=4, que siempre son 56 puntos, la brecha
#: va de 0,027 % a 5,120 % segun que cuatro IDs se tomen: un factor 188.
#: Atribuirle al metodo el numero que sale de una regla de seleccion
#: concreta —equiespaciada, informada, la que sea— seria presentar como
#: propiedad de GridSearch algo que es una propiedad de la regla. Con k=11
#: no hay eleccion que hacer: son las 3003.
raw = cp.load_raw_table()
_pool, VALS, H_BASE = cp.eligible_pool(raw, cp.DEFAULT_H_COLUMN, None)
POR_H = pool_by_h(_pool, VALS)
T_PERIODOS = len(OPT_IDS[ESC[0]].split(";"))
K_COMPLETA = len(POR_H)
REJILLA_COMPLETA = {";".join(p) for p in
                    grid_points(grid_levels(POR_H, K_COMPLETA), VALS, H_BASE, T_PERIODOS)}

#: Puesto de cada secuencia dentro de su escenario (1 = la mejor de las
#: 3003). Los empates comparten puesto, como en una tabla de posiciones.
#:
#: Se puede hacer exacto, por secuencia, y no buscando el VAN mas parecido:
#: comparadas las 84.000 veces en que una misma secuencia se evaluo en la
#: enumeracion y en una corrida, la diferencia fue CERO en el 100 %. A
#: NumberOfScenarios fijo mineplan es determinista; entre semillas cambia
#: QUE secuencias se visitan, no cuanto valen. Es lo mismo que justifica el
#: CachedEvaluator: si el VAN variara, cachear seria incorrecto.
RANKING = {}

ENUM_NPV = {e: {r[0]: r[1] for r in con.execute(
    "SELECT ids, npv FROM evaluaciones WHERE run_id=?", (f"enum_sc{e}",))} for e in ESC}

for e in ESC:
    orden = sorted(ENUM_NPV[e].items(), key=lambda kv: -kv[1])
    puestos, puesto, anterior = {}, 0, None
    for i, (ids, npv) in enumerate(orden, 1):
        if npv != anterior:
            puesto, anterior = i, npv
        puestos[ids] = puesto
    RANKING[e] = puestos


def puesto_de(k, par, t=None):
    """Mejor puesto que la corrida llego a tocar en sus t evaluaciones."""
    e, sm = par
    rid = f"{ARGS.tanda}_sc{e}_s{sm}"
    return min(RANKING[e][r[0]] for r in con.execute(
        "SELECT ids FROM evaluaciones WHERE run_id=? AND metodo=? ORDER BY trial LIMIT ?",
        (rid, k, t or TRIALS)))


#: La rejilla completa recorre todo el espacio, asi que su brecha es cero
#: por construccion en los dos sentidos: encuentra el optimo siempre, y
#: gasta las 3003 evaluaciones siempre.
N_GRID = len(REJILLA_COMPLETA)


# ====================================================== helpers de dibujo
def tabla(ax, encabezados, filas, anchos, titulo="", nota=None, resaltar=()):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    if titulo:
        ax.text(0, 0.99, titulo, fontsize=11, fontweight="bold", color=TINTA, va="top")
    y_enc = 0.80 if titulo else 0.96
    tope = y_enc - 0.09
    piso = 0.14 if nota else 0.03
    alto = (tope - piso) / max(len(filas), 1)
    x = 0.0
    for i, (enc, w) in enumerate(zip(encabezados, anchos)):
        ax.text(x + (w - 0.008 if i else 0), y_enc, enc, fontsize=8,
                color=TINTA_2, fontweight="bold",
                ha="right" if i else "left", va="center")
        x += w
    ax.plot([0, 1], [y_enc - 0.04] * 2, color=TINTA_3, lw=0.9, clip_on=False)
    y = tope
    for r, fila in enumerate(filas):
        y -= alto * (0.5 if r == 0 else 1)
        if r in resaltar:
            ax.add_patch(plt.Rectangle((-0.01, y - alto * 0.42), 1.02, alto * 0.84,
                                       facecolor="#f0f4fa", edgecolor="none", zorder=0))
        x = 0.0
        for i, (celda, w) in enumerate(zip(fila, anchos)):
            ax.text(x + (w - 0.008 if i else 0), y, celda, fontsize=8.2,
                    color=TINTA if i == 0 or r in resaltar else TINTA_2,
                    fontweight="bold" if r in resaltar else "normal",
                    ha="right" if i else "left", va="center",
                    family="DejaVu Sans Mono" if i else "DejaVu Sans")
            x += w
        ax.plot([0, 1], [y - alto * 0.5] * 2, color=REJILLA, lw=0.55, clip_on=False)
    if nota:
        ax.text(0, piso - 0.025, nota, fontsize=7.3, color=TINTA_3, va="top")


def barras(ax, categorias, series, ylabel, desde_cero=True, ancho=0.26, fmt=mil,
           colores_por_barra=None):
    """`colores_por_barra` es para el caso de UNA serie cuyas categorias son
    entidades distintas (un metodo por barra): ahi el color tiene que seguir
    a la entidad, no a la serie, o las tres barras salen del mismo color y
    se pierde la correspondencia con el resto del informe."""
    pos = list(range(len(categorias)))
    vals = []
    for k, (etq, color, v) in enumerate(series):
        off = (k - (len(series) - 1) / 2) * (ancho * 1.08)
        ax.bar([i + off for i in pos], v, width=ancho,
               color=colores_por_barra or color, edgecolor="none",
               label=None if colores_por_barra else etq, zorder=3)
        vals += list(v)
    ax.set_xticks(pos); ax.set_xticklabels(categorias, fontsize=9)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    ax.set_ylabel(ylabel, labelpad=6)
    hi = max(vals)
    ax.set_ylim(0, hi * 1.16 if hi > 0 else 1)
    return vals


def panel(ax, titulo, subtitulo):
    ax.text(0, 1.10, titulo, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color=TINTA, va="baseline")
    ax.text(0, 1.035, subtitulo, transform=ax.transAxes, fontsize=7.8,
            color=TINTA_3, va="baseline")


def leyenda(fig, ax, y, n=None):
    man, etq = ax.get_legend_handles_labels()
    lg = fig.legend(man, etq, frameon=False, fontsize=8.5, ncol=n or len(man),
                    loc="lower left", bbox_to_anchor=(0.113, y))
    for t in lg.get_texts():
        t.set_color(TINTA_2)


def encabezado(fig, titulo, sub, sub2=None):
    fig.text(0.05, 0.955, titulo, fontsize=17, fontweight="bold", color=TINTA)
    fig.text(0.05, 0.925, sub, fontsize=9.5, color=TINTA_2)
    if sub2:
        fig.text(0.05, 0.903, sub2, fontsize=8, color=TINTA_3)


# ================================================================= el PDF
SALIDA.mkdir(parents=True, exist_ok=True)
pdf_path = SALIDA / "tpe_random_gridsearch.pdf"
N = len(PARES)
APAISADO, VERTICAL = (11.69, 8.27), (8.27, 11.69)

with PdfPages(pdf_path) as pdf:

    # ------------------------------------------------- 1. resumen global
    fig = plt.figure(figsize=APAISADO)
    total_ev = len(ESC) * N_GRID + 2 * N * TRIALS
    encabezado(fig, ARGS.titulo or "TPE vs Random Search vs GridSearch",
               f"{len(ESC)} escenarios × {len(SEM)} semillas × {TRIALS} trials · "
               + f"{total_ev:,}".replace(",", ".")
               + " evaluaciones reales de mineplan, incluida la enumeración completa",
               f"Escenarios: {' · '.join(str(e) for e in ESC)}    "
               f"Semillas: {len(SEM)} fijas, de {SEM[0]} a {SEM[-1]}    "
               f"Generado el {datetime.now():%d-%m-%Y}")

    ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
    filas = []
    for k in ("tpe", "random_search"):
        b = [st.mean([brecha(k, p, t) for p in PARES]) for t in CORTES]
        exactos = sum(1 for p in PARES if brecha(k, p) == 0)
        tm = st.mean([TIEMPO[k][p][0] for p in PARES])
        filas.append([METODOS[k], pct(b[0]), pct(b[1]), pct(b[2]),
                      f"{exactos}/{N}", f"{100*exactos/N:.1f} %".replace(".", ","),
                      f"{tm:,.1f} s".replace(".", ","),
                      f"{tm/TRIALS:.2f} s".replace(".", ",")])
    tm_g = st.mean([r[0] for r in con.execute(
        "SELECT t_mineplan FROM corridas WHERE tanda='enum'")])
    filas.append([f"GridSearch completo ({N_GRID} puntos)", "—", "—", "0,000 %",
                  f"{len(ESC)}/{len(ESC)}", "100,0 %",
                  f"{tm_g:,.1f} s".replace(".", ","),
                  f"{tm_g/N_GRID:.2f} s".replace(".", ",")])
    tabla(ax, ["Método"] + [f"Brecha a {t} eval." for t in CORTES]
          + ["Óptimo exacto", "% exacto", "Sólo mineplan", "Por evaluación"],
          filas, [0.235, 0.115, 0.115, 0.115, 0.105, 0.09, 0.115, 0.11],
          "1 · Resumen global · brecha media al óptimo exacto",
          nota="«Brecha a N eval.»: media sobre las " + str(N) + " corridas de (óptimo − mejor encontrado) / óptimo, "
               "con el óptimo salido de enumerar las " + str(N_GRID) + " secuencias.\n"
               "GridSearch aparece sólo con la rejilla COMPLETA, que es la que se corrió: evalúa las "
               + str(N_GRID) + " y por eso su brecha es cero y su «% exacto» es 100, a cambio de gastar "
               + f"{N_GRID/TRIALS:.0f}".replace(".", ",") + " veces el presupuesto de los otros.\n"
               "Las rejillas parciales no se comparan: con k<11 el resultado depende de QUÉ niveles se "
               "eligen mucho más que de cuántos, y sería una propiedad de esa regla, no del método.",
          resaltar=(0,))

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.33])
    barras(ax, [f"{t} eval." for t in CORTES],
           [(METODOS[k], COLOR[k], [st.mean([brecha(k, p, t) for p in PARES]) for t in CORTES])
            for k in ("tpe", "random_search")],
           "brecha al óptimo (%)", ancho=0.3, fmt=lambda v: f"{v:.1f}".replace(".", ","))
    # Bigotes de IC 95 % sobre TPE y Random. GridSearch no lleva: es
    # determinista, su unica variacion es entre escenarios.
    tope = 0.0
    for j, k in enumerate(("tpe", "random_search")):
        for i, t in enumerate(CORTES):
            lo, hi = ic_bootstrap(lambda M, k=k, t=t: st.mean(
                [brecha(k, (e, sm), t) for e, ss in M for sm in ss]))
            tope = max(tope, hi)
            x = i + (j - 1) * (0.26 * 1.08)
            ax.plot([x, x], [lo, hi], color=TINTA, lw=1.1, zorder=6)
            ax.plot([x - 0.045, x + 0.045], [lo, lo], color=TINTA, lw=1.1, zorder=6)
            ax.plot([x - 0.045, x + 0.045], [hi, hi], color=TINTA, lw=1.1, zorder=6)
    # El eje lo habia fijado barras() segun las medias, y el bigote superior
    # las supera: sin esto el IC de Random a 20 evaluaciones sale cortado.
    ax.set_ylim(0, tope * 1.08)
    panel(ax, "Brecha media al óptimo exacto",
          "menos es mejor · eje desde cero · bigotes: IC 95 % por bootstrap de conglomerados")

    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.33])
    barras(ax2, [f"{t} eval." for t in CORTES],
           [(METODOS[k], COLOR[k],
             [100 * sum(1 for p in PARES if brecha(k, p, t) == 0) / N for t in CORTES])
            for k in ("tpe", "random_search")],
           "% de corridas", ancho=0.3, fmt=lambda v: f"{v:.0f}")
    panel(ax2, "Corridas que hallan el óptimo exacto", "más es mejor · eje desde cero")
    leyenda(fig, ax, 0.012, n=2)
    pdf.savefig(fig); plt.close(fig)

    # --------------------------------- 2. el optimo exacto por escenario
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "El óptimo exacto de cada escenario",
               f"Fase 1 de la tanda: GridSearch con k={len(POR_H)} evalúa las "
               f"{N_GRID} secuencias válidas, o sea el espacio entero.",
               "Es el dato que no se puede obtener de otra forma y que da sentido a toda "
               "comparación posterior, incluidas las tandas anteriores.")

    ax = fig.add_axes([0.05, 0.47, 0.90, 0.37])
    filas = [[str(e), mil(OPT[e] / 1e6, 3), OPT_IDS[e], mil(PEOR[e] / 1e6, 3),
              pct(100 * (OPT[e] - PEOR[e]) / OPT[e], 1),
              mil(st.mean(ENUM_NPV[e].values()) / 1e6, 3),
              pct(100 * (OPT[e] - st.mean(ENUM_NPV[e].values())) / OPT[e], 2)] for e in ESC]
    tabla(ax, ["Escenario", "Óptimo (MUSD)", "Secuencia óptima", "Peor (MUSD)",
               "Rango", "Media del espacio", "Brecha de la media"],
          filas, [0.10, 0.14, 0.255, 0.12, 0.085, 0.15, 0.15],
          "2 · Óptimo, peor y media de las "
          + str(N_GRID) + " secuencias válidas",
          nota="«Rango»: (óptimo − peor) / óptimo, o sea cuánto VAN separa la mejor decisión de la peor. "
               "«Brecha de la media»: lo que pierde elegir una secuencia válida al azar.")

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.31])
    barras(ax, [str(e) for e in ESC],
           [("Óptimo", ESCALA[0], [OPT[e] / 1e6 for e in ESC]),
            ("Media del espacio", ESCALA[1], [st.mean(ENUM_NPV[e].values()) / 1e6 for e in ESC]),
            ("Peor", ESCALA[2], [PEOR[e] / 1e6 for e in ESC])],
           "VAN (MUSD)", ancho=0.24, fmt=lambda v: f"{v:.0f}")
    ax.set_xlabel("escenario", labelpad=4)
    panel(ax, "VAN del espacio completo", "eje desde cero")

    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.31])
    barras(ax2, [str(e) for e in ESC], [("Rango", NEUTRO,
           [100 * (OPT[e] - PEOR[e]) / OPT[e] for e in ESC])],
           "% del óptimo", ancho=0.5, fmt=lambda v: f"{v:.0f}")
    ax2.set_xlabel("escenario", labelpad=4)
    panel(ax2, "Cuánto separa la mejor decisión de la peor", "eje desde cero")
    leyenda(fig, ax, 0.012, n=3)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------- 3. TPE vs Random, por escenario
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "TPE frente a Random Search, escenario por escenario",
               f"Brecha media al óptimo exacto sobre las {len(SEM)} semillas de cada escenario.",
               "Las dos reciben el mismo escenario, la misma semilla y el mismo presupuesto; "
               "se comparan corrida contra corrida.")

    ax = fig.add_axes([0.05, 0.47, 0.90, 0.37])
    filas = []
    for e in ESC:
        ps = [(e, s) for s in SEM]
        fila = [str(e)]
        for t in CORTES:
            fila += [pct(st.mean([brecha("tpe", p, t) for p in ps])),
                     pct(st.mean([brecha("random_search", p, t) for p in ps]))]
        gana = sum(1 for p in ps if CURVA["tpe"][p][-1] > CURVA["random_search"][p][-1])
        fila.append(f"{gana}/{len(SEM)}")
        filas.append(fila)
    tot = ["Todos"]
    for t in CORTES:
        tot += [pct(st.mean([brecha("tpe", p, t) for p in PARES])),
                pct(st.mean([brecha("random_search", p, t) for p in PARES]))]
    tot.append(f"{sum(1 for p in PARES if CURVA['tpe'][p][-1] > CURVA['random_search'][p][-1])}/{N}")
    filas.append(tot)
    tabla(ax, ["Esc."] + [x for t in CORTES for x in (f"TPE {t}", f"Rand {t}")] + ["Gana TPE"],
          filas, [0.085] + [0.1225] * 6 + [0.1225],
          "3 · Brecha al óptimo por escenario y presupuesto",
          nota="«TPE N» / «Rand N»: brecha media tras N evaluaciones. «Gana TPE»: corridas en que TPE "
               "termina con VAN estrictamente mayor que Random con la MISMA semilla.",
          resaltar=(len(filas) - 1,))

    ax = fig.add_axes([0.095, 0.085, 0.86, 0.31])
    barras(ax, [str(e) for e in ESC],
           [(METODOS[k], COLOR[k], [st.mean([brecha(k, (e, s)) for s in SEM]) for e in ESC])
            for k in ("tpe", "random_search")],
           "brecha al óptimo (%)", ancho=0.3, fmt=lambda v: f"{v:.1f}".replace(".", ","))
    ax.set_xlabel("escenario", labelpad=4)
    panel(ax, f"Brecha al óptimo tras {TRIALS} evaluaciones",
          "menos es mejor · eje desde cero")
    leyenda(fig, ax, 0.012, n=2)
    pdf.savefig(fig); plt.close(fig)

    # ----------------------------------------- 4. prueba estadistica
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "Prueba estadística: TPE contra Random Search",
               f"Wilcoxon de los rangos con signo, {N} pares (escenario, semilla), "
               "hipótesis alternativa «TPE > Random».",
               "La prueba es apareada: cada par compara las dos corridas que recibieron "
               "exactamente la misma semilla y el mismo escenario.")

    ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
    filas = []
    IC_VENT = {}
    for t in CORTES:
        d = [CURVA["tpe"][p][t - 1] - CURVA["random_search"][p][t - 1] for p in PARES]
        W = wilcoxon(d, alternative="greater")
        bt = st.mean([brecha("tpe", p, t) for p in PARES])
        br = st.mean([brecha("random_search", p, t) for p in PARES])
        ict = ic_bootstrap(lambda M, t=t: st.mean(
            [brecha("tpe", (e, sm), t) for e, ss in M for sm in ss]))
        icr = ic_bootstrap(lambda M, t=t: st.mean(
            [brecha("random_search", (e, sm), t) for e, ss in M for sm in ss]))
        icv = ic_bootstrap(lambda M, t=t: st.mean(
            [brecha("random_search", (e, sm), t) - brecha("tpe", (e, sm), t)
             for e, ss in M for sm in ss]))
        IC_VENT[t] = icv
        filas.append([f"{t} evaluaciones", pct(bt), fmt_ic(*ict), pct(br), fmt_ic(*icr),
                      f"{br - bt:.3f} pp".replace(".", ","),
                      fmt_ic(*icv, suf=" pp"), f"{W.pvalue:.2e}".replace(".", ","),
                      f"{sum(1 for x in d if x > 0)} / {sum(1 for x in d if x == 0)} / "
                      f"{sum(1 for x in d if x < 0)}"])
    tabla(ax, ["Presupuesto", "Brecha TPE", "IC 95 %", "Brecha Random", "IC 95 %",
               "Ventaja", "IC 95 % de la ventaja", "p", "Gana/empata/pierde"],
          filas, [0.115, 0.09, 0.115, 0.115, 0.115, 0.075, 0.14, 0.085, 0.15],
          "4 · Significancia de la diferencia",
          nota="«Ventaja»: puntos porcentuales de brecha que TPE ahorra. «p»: valor p del Wilcoxon; menor que 0,05 "
               "indica que la diferencia no se explica por azar, y acá los tres órdenes son ~1e−57.\n"
               "Los IC son por bootstrap de conglomerados (" + str(B_REPLICAS) + " réplicas): se remuestrean "
               "escenarios y luego semillas. Tratar las " + str(N) + " corridas como independientes daría intervalos "
               "demasiado estrechos,\nporque un escenario entero puede ser fácil o difícil y esa es la fuente "
               "dominante de incertidumbre. El IC de la ventaja no toca el cero en ningún presupuesto.")

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.32])
    d = [(CURVA["tpe"][p][-1] - CURVA["random_search"][p][-1]) / 1e6 for p in PARES]
    ax.hist(d, bins=40, color=COLOR["tpe"], edgecolor="none", zorder=3)
    ax.axvline(0, color=TINTA_3, lw=0.9, zorder=4)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("VAN de TPE − VAN de Random (MUSD)", labelpad=4)
    ax.set_ylabel("corridas", labelpad=6)
    panel(ax, f"Diferencia par a par tras {TRIALS} evaluaciones",
          f"a la derecha del cero gana TPE · {sum(1 for x in d if x > 0)} de {N}")

    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.32])
    for k in ("tpe", "random_search"):
        g = sorted(brecha(k, p) for p in PARES)
        ax2.plot(g, [100 * i / len(g) for i in range(len(g))], color=COLOR[k],
                 lw=1.8, label=METODOS[k], zorder=3)
    ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax2.xaxis.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax2.set_axisbelow(True); ax2.tick_params(length=0)
    ax2.set_xlabel("brecha al óptimo (%)", labelpad=4)
    ax2.set_ylabel("% de corridas por debajo", labelpad=6)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}".replace(".", ",")))
    panel(ax2, "Distribución acumulada de la brecha",
          "más arriba y a la izquierda es mejor")
    lg = ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------ 5. curva de convergencia
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "Convergencia: cuántas evaluaciones hace falta",
               f"Brecha media al óptimo exacto en cada trial, promediada sobre las {N} corridas.",
               "Es la comparación que importa cuando cada evaluación cuesta ~2,5 s de mineplan.")

    MT = [st.mean([100 * (OPT[p[0]] - CURVA["tpe"][p][t]) / OPT[p[0]] for p in PARES])
          for t in range(TRIALS)]
    MR = [st.mean([100 * (OPT[p[0]] - CURVA["random_search"][p][t]) / OPT[p[0]] for p in PARES])
          for t in range(TRIALS)]
    objetivo = MR[-1]
    alcanza = next((t for t in range(TRIALS) if MT[t] <= objetivo), None)

    ax = fig.add_axes([0.075, 0.47, 0.40, 0.34])
    ax.plot(range(1, TRIALS + 1), MT, color=COLOR["tpe"], lw=2, label="TPE", zorder=4)
    ax.plot(range(1, TRIALS + 1), MR, color=COLOR["random_search"], lw=2,
            label="Random Search", zorder=4)
    if alcanza is not None:
        ax.axhline(objetivo, color=TINTA_3, lw=0.7, ls=(0, (4, 3)), zorder=2)
        ax.plot([alcanza + 1], [MT[alcanza]], "o", ms=6, mfc=SUPERFICIE,
                mec=COLOR["tpe"], mew=1.8, zorder=6)
        # Con el texto pegado al punto caia encima de la curva de Random.
        # Se aleja y se une con una linea fina.
        ax.annotate(f"TPE iguala en {alcanza+1} evaluaciones\nlo que Random logra en {TRIALS}",
                    (alcanza + 1, MT[alcanza]), textcoords="offset points",
                    xytext=(78, 36), fontsize=7.8, color=TINTA_2,
                    arrowprops=dict(arrowstyle="-", color=TINTA_3, lw=0.7,
                                    shrinkA=2, shrinkB=5))
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("evaluaciones de mineplan", labelpad=4)
    ax.set_ylabel("brecha al óptimo (%)", labelpad=6)
    ax.set_ylim(0, max(MR + MT) * 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}".replace(".", ",")))
    panel(ax, "Brecha al óptimo por presupuesto", "menos es mejor · eje desde cero")
    leyenda(fig, ax, 0.385, n=2)

    ax2 = fig.add_axes([0.58, 0.43, 0.375, 0.38])
    filas = [[str(t), pct(MT[t - 1]), pct(MR[t - 1]),
              f"{MR[t-1]/MT[t-1]:.1f}×".replace(".", ",") if MT[t - 1] else "—"]
             for t in (1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60) if t <= TRIALS]
    tabla(ax2, ["Eval.", "TPE", "Random", "Razón"], filas,
          [0.17, 0.29, 0.29, 0.25],
          "5 · Brecha trial a trial",
          nota="«Razón»: brecha de Random dividida por la de TPE al mismo presupuesto.")

    ax3 = fig.add_axes([0.075, 0.075, 0.88, 0.235])
    ax3.plot(range(1, TRIALS + 1), [MR[t] / MT[t] for t in range(TRIALS)],
             color=COLOR["tpe"], lw=2, zorder=4)
    ax3.axhline(1, color=TINTA_3, lw=0.8, zorder=2)
    ax3.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax3.set_axisbelow(True)
    ax3.tick_params(length=0)
    ax3.set_xlabel("evaluaciones de mineplan", labelpad=4)
    ax3.set_ylabel("Random ÷ TPE", labelpad=6)
    ax3.set_ylim(0, None)
    ax3.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}×"))
    panel(ax3, "La ventaja crece con el presupuesto",
          "cuántas veces menor es la brecha de TPE · 1× sería empate")
    pdf.savefig(fig); plt.close(fig)

    # ---------------------------------------------- 6. dispersion y riesgo
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "Dispersión entre semillas",
               f"Las {len(SEM)} semillas de cada escenario miden cuánto depende el resultado del azar.",
               "GridSearch no aparece: no usa semilla, así que su dispersión es exactamente cero "
               "y eso es determinismo, no estabilidad.")

    # Caja mas baja que en las otras paginas: la tabla tiene solo dos filas
    # y tabla() reparte el alto disponible entre ellas, asi que con la
    # altura habitual quedaban separadas por media pagina.
    ax = fig.add_axes([0.05, 0.635, 0.90, 0.205])
    filas = []
    for k in ("tpe", "random_search"):
        g = sorted(brecha(k, p) for p in PARES)
        filas.append([METODOS[k], pct(st.mean(g)), pct(st.median(g)),
                      pct(st.stdev(g)), pct(g[0]), pct(g[int(0.9 * len(g))]), pct(g[-1]),
                      f"{sum(1 for x in g if x == 0)}/{N}"])
    tabla(ax, ["Método", "Media", "Mediana", "Desv. estándar", "Mejor",
               "Percentil 90", "Peor", "Brecha cero"],
          filas, [0.155, 0.115, 0.115, 0.14, 0.115, 0.13, 0.115, 0.115],
          f"6 · Distribución de la brecha tras {TRIALS} evaluaciones",
          nota="«Percentil 90»: el 90 % de las corridas quedó por debajo de este valor. "
               "«Brecha cero»: corridas que hallaron el óptimo exacto.", resaltar=(0,))

    ax = fig.add_axes([0.095, 0.10, 0.375, 0.39])
    datos = [[brecha(k, (e, s)) for s in SEM] for e in ESC for k in ("tpe", "random_search")]
    pos, colores = [], []
    for i in range(len(ESC)):
        pos += [i * 1.0 - 0.17, i * 1.0 + 0.17]
        colores += [COLOR["tpe"], COLOR["random_search"]]
    bp = ax.boxplot(datos, positions=pos, widths=0.3, patch_artist=True,
                    medianprops=dict(color=SUPERFICIE, lw=1.3),
                    flierprops=dict(marker="o", ms=2.5, mfc=TINTA_3, mec="none"),
                    whiskerprops=dict(color=TINTA_3, lw=0.8),
                    capprops=dict(color=TINTA_3, lw=0.8))
    for caja, c in zip(bp["boxes"], colores):
        caja.set(facecolor=c, edgecolor="none")
    ax.set_xticks(range(len(ESC))); ax.set_xticklabels([str(e) for e in ESC])
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("escenario", labelpad=4)
    ax.set_ylabel("brecha al óptimo (%)", labelpad=6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}".replace(".", ",")))
    panel(ax, "Brecha por escenario", f"caja = {len(SEM)} semillas · azul TPE, naranja Random")

    ax2 = fig.add_axes([0.60, 0.10, 0.355, 0.39])
    barras(ax2, [f"{t} eval." for t in CORTES],
           [(METODOS[k], COLOR[k],
             [st.stdev([brecha(k, p, t) for p in PARES]) for t in CORTES])
            for k in ("tpe", "random_search")],
           "desv. estándar (%)", ancho=0.3, fmt=lambda v: f"{v:.1f}".replace(".", ","))
    panel(ax2, "Dispersión por presupuesto", "menos es más predecible · eje desde cero")
    pdf.savefig(fig); plt.close(fig)

    # --------------------------------------------------------- 7. tiempo
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "Tiempo de cómputo",
               "Medido sobre las evaluaciones reales de esta tanda, no estimado.",
               "El tiempo por evaluación no es constante: crece con la capacidad elegida, "
               "así que depende de qué región del espacio explora cada método.")

    ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
    filas = []
    for k in ("tpe", "random_search"):
        tm = [TIEMPO[k][p][0] for p in PARES]
        tt = [TIEMPO[k][p][1] for p in PARES]
        ev = [r[0] for r in con.execute(
            """SELECT wall_s FROM evaluaciones WHERE metodo=? AND wall_s IS NOT NULL
               AND run_id LIKE ?""", (k, f"{ARGS.tanda}_%"))]
        niv = [st.mean(int(x[2:]) for x in r[0].split(";")) for r in con.execute(
            """SELECT ids FROM evaluaciones WHERE metodo=? AND run_id LIKE ?""",
            (k, f"{ARGS.tanda}_%"))]
        filas.append([METODOS[k], f"{st.mean(tm):,.1f} s".replace(".", ","),
                      f"{st.mean(tt):,.1f} s".replace(".", ","),
                      f"{st.mean(tt)-st.mean(tm):+,.2f} s".replace(".", ","),
                      f"{st.mean(ev):.2f} s".replace(".", ","),
                      f"{st.mean(niv):.2f}".replace(".", ","),
                      f"{sum(tm)/3600:,.1f} h".replace(".", ",")])
    ev_g = [r[0] for r in con.execute(
        "SELECT wall_s FROM evaluaciones WHERE run_id LIKE 'enum_sc%' AND wall_s IS NOT NULL")]
    tm_g = [r[0] for r in con.execute("SELECT t_mineplan FROM corridas WHERE tanda='enum'")]
    niv_g = [st.mean(int(x[2:]) for x in r[0].split(";")) for r in con.execute(
        "SELECT ids FROM evaluaciones WHERE run_id LIKE 'enum_sc%'")]
    filas.append([f"GridSearch k={len(POR_H)}", f"{st.mean(tm_g):,.1f} s".replace(".", ","),
                  "—", "—", f"{st.mean(ev_g):.2f} s".replace(".", ","),
                  f"{st.mean(niv_g):.2f}".replace(".", ","),
                  f"{sum(tm_g)/3600:,.1f} h".replace(".", ",")])
    tabla(ax, ["Método", "Por corrida", "Total corrida", "Overhead",
               "Por evaluación", "Nivel medio explorado", "Toda la tanda"],
          filas, [0.175, 0.125, 0.125, 0.115, 0.135, 0.185, 0.14],
          "7 · Dónde se fueron las horas",
          nota="«Por corrida»: suma de wall_time_s de las " + str(TRIALS) + " evaluaciones (3003 en GridSearch). "
               "«Overhead»: lo que el optimizador gasta en proponer, fuera de mineplan.\n"
               "«Nivel medio explorado»: promedio del número de ID elegido, de 1 a "
               + str(len(POR_H)) + ". Un nivel más alto significa más capacidad y evaluaciones más lentas.")

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.32])
    barras(ax, ["TPE", "Random", f"Grid k={len(POR_H)}"],
           [("Por evaluación", None,
             [st.mean([r[0] for r in con.execute(
                 """SELECT wall_s FROM evaluaciones WHERE metodo=? AND wall_s IS NOT NULL
                    AND run_id LIKE ?""", (k, f"{ARGS.tanda}_%"))]) for k in ("tpe", "random_search")]
            + [st.mean(ev_g)])],
           "segundos", ancho=0.45, fmt=lambda v: f"{v:.1f}".replace(".", ","),
           colores_por_barra=[COLOR["tpe"], COLOR["random_search"], COLOR["gridsearch"]])
    panel(ax, "Segundos por evaluación de mineplan", "eje desde cero")

    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.32])
    niveles = {}
    for k in ("tpe", "random_search"):
        pares_nv = [(st.mean(int(x[2:]) for x in r[0].split(";")), r[1]) for r in con.execute(
            """SELECT ids, wall_s FROM evaluaciones WHERE metodo=? AND wall_s IS NOT NULL
               AND run_id LIKE ?""", (k, f"{ARGS.tanda}_%"))]
        niveles[k] = pares_nv
    cubos = list(range(1, len(POR_H) + 1))
    for k in ("tpe", "random_search"):
        xs, ys = [], []
        for c in cubos:
            v = [w for nv, w in niveles[k] if c - 0.5 <= nv < c + 0.5]
            if len(v) >= 20:
                xs.append(c); ys.append(st.mean(v))
        ax2.plot(xs, ys, "o-", ms=4, lw=1.6, color=COLOR[k], label=METODOS[k], zorder=3)
    ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    ax2.set_xlabel("nivel medio de capacidad de la secuencia", labelpad=4)
    ax2.set_ylabel("segundos", labelpad=6)
    ax2.set_ylim(0, None)
    # Un decimal y localizador entero: con cero decimales, los ticks 0,0 y
    # 0,5 se imprimian los dos como "0".
    ax2.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}".replace(".", ",")))
    lg = ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax2, "El tiempo crece con la capacidad",
          "por eso TPE tarda más por evaluación: explora más arriba")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------ 8. TPE contra GridSearch: tiempo
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "TPE contra GridSearch: el costo de la certeza",
               "GridSearch con k=" + str(len(POR_H)) + " garantiza el óptimo porque evalúa todo. "
               "La pregunta es cuánto cuesta esa garantía.",
               "Todos los tiempos son medidos, no estimados: salen de las "
               + f"{len(ESC)*N_GRID + 2*N*TRIALS:,}".replace(",", ".")
               + " evaluaciones reales de esta tanda.")

    s_tpe = st.mean([r[0] for r in con.execute(
        """SELECT wall_s FROM evaluaciones WHERE metodo='tpe' AND wall_s IS NOT NULL
           AND run_id LIKE ?""", (f"{ARGS.tanda}_%",))])
    s_grid = st.mean([r[0] for r in con.execute(
        "SELECT wall_s FROM evaluaciones WHERE run_id LIKE 'enum_sc%' AND wall_s IS NOT NULL")])
    t_enum = st.mean([r[0] for r in con.execute(
        "SELECT t_mineplan FROM corridas WHERE tanda='enum'")])

    #: La unica comparacion que no depende de como se arme la rejilla: la
    #: rejilla COMPLETA contra TPE. Se invierte la pregunta —en vez de "que
    #: brecha logra cada rejilla", "cuanto tarda TPE en bajar a cada
    #: brecha"— porque asi el eje es el presupuesto y no una resolucion.
    ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
    filas = []
    for objetivo in (2.0, 1.0, 0.5, 0.3, 0.2):
        alc = next((t + 1 for t in range(TRIALS) if MT[t] <= objetivo), None)
        if alc is None:
            continue
        t_tpe = alc * s_tpe
        filas.append([f"bajar del {objetivo:.1f} %".replace(".", ","), str(alc),
                      f"{t_tpe/60:,.1f} min".replace(".", ","),
                      f"{100*alc/N_GRID:.1f} %".replace(".", ","),
                      f"{t_enum/t_tpe:,.0f}×".replace(".", ",")])
    filas.append([f"brecha cero, garantizada", f"{N_GRID:,}".replace(",", "."),
                  f"{t_enum/60:,.0f} min".replace(".", ","), "100,0 %", "—"])
    tabla(ax, ["Objetivo de calidad", "Evaluaciones de TPE", "Tiempo de TPE",
               "Del espacio", "Más rápido que enumerar"],
          filas, [0.26, 0.195, 0.175, 0.17, 0.20],
          "8 · Lo que cuesta cada nivel de calidad",
          nota="Las cuatro primeras filas son TPE: en qué trial su curva media baja de ese umbral. La última es "
               "GridSearch con la rejilla COMPLETA, que no apunta a un umbral sino que garantiza el óptimo "
               "evaluando las " + str(N_GRID) + ".\n"
               "A " + f"{s_tpe:.2f}".replace(".", ",") + " s por evaluación en TPE y "
               + f"{s_grid:.2f}".replace(".", ",") + " s en GridSearch, medidos en esta tanda. No se comparan "
               "rejillas parciales: con k<11 el resultado depende de qué niveles se elijan, no del método.",
          resaltar=(len(filas) - 1,))

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.32])
    ax.plot([(t + 1) * s_tpe / 60 for t in range(TRIALS)], MT, color=COLOR["tpe"],
            lw=2.2, label="TPE", zorder=4)
    ax.plot([t_enum / 60], [0], "o", ms=8, color=COLOR["gridsearch"], zorder=5,
            label=f"GridSearch completo ({N_GRID} puntos)")
    ax.annotate(f"{t_enum/60:.0f} min\npara brecha cero",
                (t_enum / 60, 0), textcoords="offset points", xytext=(-14, 16),
                fontsize=7.5, color=TINTA_3, ha="right")
    ax.set_xscale("log")
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("minutos de mineplan (escala logarítmica)", labelpad=4)
    ax.set_ylabel("brecha al óptimo (%)", labelpad=6)
    # Ticks enteros fijados a mano: con el limite inferior en -0,3 para que
    # el punto de GridSearch no quede pegado al borde, matplotlib metia un
    # tick negativo que el formato de cero decimales imprimia como "0".
    ax.set_ylim(-0.3, max(MT) * 1.08)
    ax.set_yticks(range(0, int(max(MT)) + 2))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: (f"{v:.0f}" if v >= 1 else f"{v:.1f}".replace(".", ",")) if v > 0 else ""))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.0f}".replace(".", ",")))
    lg = ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax, "Calidad por minuto invertido",
          "más abajo y más a la izquierda es mejor · eje x logarítmico")

    #: El otro lado: GridSearch k=11 da el optimo con certeza. TPE no lo
    #: garantiza en una corrida, pero en el mismo tiempo entran muchas.
    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.32])
    caben = t_enum / (TRIALS * s_tpe)
    reinicios = list(range(1, int(caben) + 1))
    for e in ESC:
        p = sum(1 for sm in SEM if brecha("tpe", (e, sm)) == 0) / len(SEM)
        ax2.plot(reinicios, [100 * (1 - (1 - p) ** n) for n in reinicios],
                 lw=1.5, color=COLOR["tpe"], alpha=0.45, zorder=3)
    p_med = st.mean([sum(1 for sm in SEM if brecha("tpe", (e, sm)) == 0) / len(SEM) for e in ESC])
    ax2.plot(reinicios, [100 * (1 - (1 - p_med) ** n) for n in reinicios],
             lw=2.4, color=COLOR["tpe"], zorder=5, label="media de los escenarios")
    ax2.axhline(100, color=COLOR["gridsearch"], lw=2, zorder=4,
                label=f"GridSearch completo ({t_enum/60:.0f} min)")
    ax2.set_ylim(0, 108)
    ax2.set_xlim(1, int(caben))
    ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    ax2.set_xlabel(f"corridas de TPE con semillas distintas (caben {int(caben)} en ese tiempo)",
                   labelpad=4)
    ax2.set_ylabel("% de hallar el óptimo exacto", labelpad=6)
    lg = ax2.legend(frameon=False, fontsize=8, loc="lower right")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax2, "Reiniciar TPE en vez de enumerar",
          "una línea tenue por escenario · medido sobre las "
          + str(len(SEM)) + " semillas de cada uno")
    pdf.savefig(fig); plt.close(fig)

    # --------------------- 9. TPE contra GridSearch: tiempo medido
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "TPE contra GridSearch: el tiempo, escenario por escenario",
               "Dónde se fueron las horas de la tanda. Todos los tiempos son wall_time_s de "
               "mineplan, medidos en esta corrida; ninguno es estimado.",
               "Una corrida de TPE son " + str(TRIALS) + " evaluaciones; una de GridSearch, las "
               + str(N_GRID) + ". La comparación de abajo pone las dos cosas en minutos.")

    T_G = {e: con.execute("SELECT t_mineplan FROM corridas WHERE tanda='enum' AND escenario=?",
                          (e,)).fetchone()[0] for e in ESC}
    T_T = {e: [r[0] for r in con.execute(
        """SELECT t_mineplan FROM corridas WHERE tanda=? AND metodo='tpe' AND escenario=?""",
        (ARGS.tanda, e))] for e in ESC}
    T_R = {e: [r[0] for r in con.execute(
        """SELECT t_mineplan FROM corridas WHERE tanda=? AND metodo='random_search' AND escenario=?""",
        (ARGS.tanda, e))] for e in ESC}

    #: Segundos acumulados hasta la evaluacion en que la corrida TOCA por
    #: primera vez el optimo. Solo de las que lo tocan: en las que no, el
    #: dato no existe y promediarlo con un cero o con el total mentiria.
    HASTA = {}
    for e in ESC:
        tiempos = []
        for sm in SEM:
            acum = 0.0
            for npv, w in con.execute(
                    """SELECT npv, wall_s FROM evaluaciones WHERE run_id=? AND metodo='tpe'
                       ORDER BY trial""", (f"{ARGS.tanda}_sc{e}_s{sm}",)):
                acum += w or 0.0
                if npv >= OPT[e]:
                    tiempos.append(acum)
                    break
        HASTA[e] = tiempos

    #: Lo mismo para la enumeracion. Ojo con interpretarlo: GridSearch toca
    #: el optimo y NO LO SABE. Su orden de recorrido es el canonico, que
    #: deja la capacidad alta para el final, asi que ademas lo toca casi al
    #: terminar; pero aunque lo tocara en la primera evaluacion, no podria
    #: detenerse, porque sin haber visto las 3003 no hay forma de afirmar
    #: que esa es la mejor. Por eso el tiempo que cuenta para GridSearch es
    #: el total, y el de TPE es el de tocarlo.
    HASTA_G = {}
    for e in ESC:
        acum = 0.0
        for npv, w in con.execute(
                "SELECT npv, wall_s FROM evaluaciones WHERE run_id=? ORDER BY trial",
                (f"enum_sc{e}",)):
            acum += w or 0.0
            if npv >= OPT[e]:
                HASTA_G[e] = acum
                break

    ax = fig.add_axes([0.05, 0.47, 0.90, 0.37])
    filas = []
    for e in ESC:
        filas.append([str(e), f"{T_G[e]/60:,.1f} min".replace(".", ","),
                      f"{T_G[e]/N_GRID:.2f} s".replace(".", ","),
                      f"{st.mean(T_T[e]):,.1f} s".replace(".", ","),
                      f"{st.mean(T_T[e])/TRIALS:.2f} s".replace(".", ","),
                      f"{st.mean(HASTA[e]):,.0f} s".replace(".", ","),
                      f"{min(HASTA[e]):,.1f} s".replace(".", ","),
                      f"{len(HASTA[e])}/{len(SEM)}"])
    filas.append(["Todos", f"{sum(T_G.values())/3600:,.1f} h".replace(".", ","),
                  f"{sum(T_G.values())/(len(ESC)*N_GRID):.2f} s".replace(".", ","),
                  f"{st.mean([x for v in T_T.values() for x in v]):,.1f} s".replace(".", ","),
                  f"{st.mean([x for v in T_T.values() for x in v])/TRIALS:.2f} s".replace(".", ","),
                  f"{st.mean([x for v in HASTA.values() for x in v]):,.0f} s".replace(".", ","),
                  f"{min(x for v in HASTA.values() for x in v):,.1f} s".replace(".", ","),
                  f"{sum(len(v) for v in HASTA.values())}/{N}"])
    tabla(ax, ["Esc.", "GridSearch completo", "Por evaluación",
               "1 corrida de TPE", "Por evaluación",
               "TPE hasta el óptimo", "La más rápida", "Lo logran"],
          filas, [0.075, 0.155, 0.12, 0.14, 0.12, 0.165, 0.125, 0.10],
          "9 · El tiempo de mineplan, por escenario",
          nota="«GridSearch completo»: las " + str(N_GRID) + " secuencias del escenario, una sola vez porque es "
               "determinista. «1 corrida de TPE»: media de las " + str(len(SEM)) + " semillas, "
               + str(TRIALS) + " evaluaciones cada una.\n"
               "«TPE hasta el óptimo»: segundos hasta la evaluación en que TPE toca por primera vez la mejor "
               "secuencia, promediados sobre las semillas que la encuentran; las que no, no entran en el "
               "promedio.\n"
               "GridSearch no tiene columna equivalente a propósito: toca el óptimo y NO LO SABE. Sin haber "
               "visto las " + str(N_GRID) + " no puede afirmar que sea el mejor, así que su tiempo es siempre "
               "el total.",
          resaltar=(len(filas) - 1,))

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.31])
    barras(ax, [str(e) for e in ESC],
           [("GridSearch completo", COLOR["gridsearch"], [T_G[e] / 60 for e in ESC]),
            (f"Las {len(SEM)} corridas de TPE", COLOR["tpe"], [sum(T_T[e]) / 60 for e in ESC]),
            (f"Las {len(SEM)} de Random", COLOR["random_search"], [sum(T_R[e]) / 60 for e in ESC])],
           "minutos", ancho=0.24, fmt=lambda v: f"{v:.0f}")
    ax.set_xlabel("escenario", labelpad=4)
    panel(ax, "Lo que costó cada escenario",
          f"una enumeración contra las {len(SEM)} corridas de cada método · eje desde cero")
    leyenda(fig, ax, 0.012, n=3)

    #: Cuanto tarda cada uno en LLEGAR al optimo, en escala logaritmica
    #: porque son tres ordenes de magnitud. La barra de GridSearch es su
    #: tiempo total y no el de tocarlo, por la razon de la nota: tocarlo sin
    #: saberlo no sirve de nada.
    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.31])
    pos = list(range(len(ESC)))
    ax2.bar([p - 0.28 for p in pos], [T_G[e] for e in ESC], width=0.26,
            color=COLOR["gridsearch"], edgecolor="none", zorder=3,
            label="GridSearch: enumerar todo")
    ax2.bar(pos, [st.mean(HASTA[e]) for e in ESC], width=0.26, color=COLOR["tpe"],
            edgecolor="none", zorder=3, label="TPE: semilla media")
    ax2.bar([p + 0.28 for p in pos], [min(HASTA[e]) for e in ESC], width=0.26,
            color=COLOR["tpe"], alpha=0.42, edgecolor="none", zorder=3,
            label="TPE: la más rápida")
    ax2.set_yscale("log")
    ax2.set_xticks(pos); ax2.set_xticklabels([str(e) for e in ESC])
    ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    ax2.set_xlabel("escenario", labelpad=4)
    ax2.set_ylabel("segundos hasta el óptimo", labelpad=6)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}".replace(",", ".") if v >= 1 else ""))
    # Techo generoso: en escala logaritmica el espacio extra cuesta poco y
    # sin el la leyenda cae encima de las barras mas altas.
    ax2.set_ylim(1, max(T_G.values()) * 25)
    lg = ax2.legend(frameon=False, fontsize=7.6, loc="upper right", ncol=1)
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax2, "Cuánto tardó en llegar al óptimo",
          "escala logarítmica: son tres órdenes de magnitud")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------ 10. puesto alcanzado dentro de las 3003
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "En qué puesto de las 3003 termina cada corrida",
               "La enumeración ordena las " + str(len(ENUM_NPV[ESC[0]]))
               + " secuencias de cada escenario, así que cada corrida no es sólo «acertó o no»: "
                 "tiene un puesto.",
               "El puesto es exacto, no aproximado: en las 84.000 veces que una misma secuencia "
               "se evaluó dos veces, la diferencia de VAN fue cero en el 100 %.")

    #: puesto_de() consulta la base, asi que se cachea: son 350 corridas x
    #: 3 presupuestos x 2 metodos.
    PU = {(k, t): [puesto_de(k, p, t) for p in PARES]
          for k in ("tpe", "random_search") for t in CORTES}

    #: Los puestos del 1 al 10 van uno por uno y la cola agrupada: hay 36
    #: puestos distintos entre los tres presupuestos y listarlos todos daria
    #: una tabla de pura fila vacia.
    TRAMOS = ([(p, p, f"{p}.º" + (" (el máximo)" if p == 1 else "")) for p in range(1, 11)]
              + [(11, 25, "11.º – 25.º"), (26, 50, "26.º – 50.º"),
                 (51, 10 ** 9, "51.º o peor")])

    ax = fig.add_axes([0.05, 0.435, 0.485, 0.405])
    filas, acum = [], {t: 0 for t in CORTES}
    for lo_p, hi_p, etq in TRAMOS:
        fila = [etq]
        for t in CORTES:
            c = sum(1 for x in PU[("tpe", t)] if lo_p <= x <= hi_p)
            acum[t] += c
            fila += [str(c) if c else "—", f"{100*acum[t]/N:.1f} %".replace(".", ",")]
        filas.append(fila)
    tabla(ax, ["Puesto"] + [x for t in CORTES for x in (f"{t} ev.", "acum.")],
          filas, [0.235, 0.105, 0.145, 0.105, 0.145, 0.105, 0.16],
          "9 · TPE · puesto alcanzado, por presupuesto",
          nota="«acum.»: corridas en ese puesto o mejor.\n"
               "Mediana: " + " · ".join(f"{t} ev. → {st.median(PU[('tpe', t)]):.0f}.º" for t in CORTES)
               + "\nPeor caso: "
               + " · ".join(f"{t} ev. → {max(PU[('tpe', t)])}.º" for t in CORTES),
          resaltar=(0,))

    ax2 = fig.add_axes([0.585, 0.435, 0.37, 0.405])
    filas = []
    for etq, corte in (("1.º", 1), ("Top-3", 3), ("Top-10", 10), ("Top-25", 25)):
        fila = [etq]
        for t in CORTES:
            c = sum(1 for x in PU[("tpe", t)] if x <= corte)
            fila.append(f"{100*c/N:.1f} %".replace(".", ","))
        c60 = sum(1 for x in PU[("tpe", TRIALS)] if x <= corte)
        lo, hi = ic_wilson(c60, N)
        r60 = sum(1 for x in PU[("random_search", TRIALS)] if x <= corte)
        fila += [fmt_ic(100 * lo, 100 * hi, 1, suf=""), f"{100*r60/N:.1f} %".replace(".", ",")]
        filas.append(fila)
    tabla(ax2, ["Corte"] + [f"{t} ev." for t in CORTES]
          + [f"IC 95 % ({TRIALS} ev.)", f"Random {TRIALS}"],
          filas, [0.135, 0.125, 0.125, 0.125, 0.275, 0.215],
          "Por corte, y contra Random",
          nota="«Top-N»: el mejor resultado está entre\nlas N mejores del escenario.\n"
               "IC de Wilson sobre el presupuesto completo.",
          resaltar=(0,))

    ax3 = fig.add_axes([0.095, 0.075, 0.375, 0.26])
    cortes = [1, 3, 10, 25, 50, 100]
    for t, alfa in zip(CORTES, (0.35, 0.62, 1.0)):
        ys = [100 * sum(1 for x in PU[("tpe", t)] if x <= c) / N for c in cortes]
        ax3.plot(range(len(cortes)), ys, "o-", ms=4.5, lw=1.8, color=COLOR["tpe"],
                 alpha=alfa, label=f"TPE · {t} eval.", zorder=4)
    ys = [100 * sum(1 for x in PU[("random_search", TRIALS)] if x <= c) / N for c in cortes]
    ax3.plot(range(len(cortes)), ys, "o-", ms=4.5, lw=1.8, color=COLOR["random_search"],
             label=f"Random · {TRIALS} eval.", zorder=4)
    for i, c in enumerate(cortes):
        lo, hi = ic_wilson(sum(1 for x in PU[("tpe", TRIALS)] if x <= c), N)
        ax3.plot([i, i], [100 * lo, 100 * hi], color=COLOR["tpe"], lw=1.1, alpha=0.5, zorder=3)
    ax3.set_xticks(range(len(cortes)))
    ax3.set_xticklabels([f"top-{c}" if c > 1 else "1.º" for c in cortes])
    ax3.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax3.set_axisbelow(True)
    ax3.tick_params(length=0)
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("% de corridas", labelpad=6)
    lg = ax3.legend(frameon=False, fontsize=7.8, loc="lower right", ncol=2)
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax3, "Cuántas corridas llegan a cada corte",
          "barras verticales: IC 95 % de Wilson sobre " + str(TRIALS) + " eval. · eje desde cero")

    ax4 = fig.add_axes([0.60, 0.075, 0.355, 0.26])
    bordes = [0.5, 1.5, 3.5, 10.5, 25.5, 10 ** 9]
    etiquetas = ["1.º", "2.º–3.º", "4.º–10.º", "11.º–25.º", "26.º o peor"]
    for j, t in enumerate(CORTES):
        alturas = [100 * sum(1 for x in PU[("tpe", t)] if a < x <= b) / N
                   for a, b in zip(bordes, bordes[1:])]
        off = (j - 1) * 0.28
        ax4.bar([i + off for i in range(len(alturas))], alturas, width=0.26,
                color=COLOR["tpe"], alpha=(0.35, 0.62, 1.0)[j],
                edgecolor="none", label=f"{t} eval.", zorder=3)
    ax4.set_xticks(range(len(etiquetas)))
    ax4.set_xticklabels(etiquetas, fontsize=7.8)
    ax4.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax4.set_axisbelow(True)
    ax4.tick_params(length=0)
    ax4.set_ylabel("% de corridas", labelpad=6)
    lg = ax4.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax4, "Cómo se corre el reparto al dar más presupuesto",
          "cada grupo suma 100 % · eje desde cero")
    pdf.savefig(fig); plt.close(fig)

    # ------------------- 11. regresion: evaluaciones contra aciertos
    fig = plt.figure(figsize=APAISADO)
    encabezado(fig, "¿Cuántas evaluaciones harían falta para acertar siempre?",
               "Regresión de las corridas que llegaron a la mejor configuración (y) contra "
               "las evaluaciones gastadas (x), sobre los " + str(TRIALS) + " trials medidos.",
               "Los dos modelos ajustan parecido dentro del rango medido y dicen cosas opuestas "
               "fuera de él. El techo del 100 % no es supuesto: es una cota dura.")

    #: Trial en que cada corrida toco por primera vez el optimo exacto
    #: (None si no lo toco en los TRIALS medidos).
    PRIMERO = []
    for p in PARES:
        e = p[0]
        v = [r[0] for r in con.execute(
            """SELECT npv FROM evaluaciones WHERE run_id=? AND metodo='tpe' ORDER BY trial""",
            (f"{ARGS.tanda}_sc{p[0]}_s{p[1]}",))]
        PRIMERO.append(next((i for i, x in enumerate(v, 1) if x >= OPT[e]), None))

    X = np.arange(1, TRIALS + 1, dtype=float)
    Y = np.array([sum(1 for h in PRIMERO if h and h <= t) for t in X])

    lin = linregress(X, Y)
    y_lin = lin.intercept + lin.slope * X

    #: Modelo de RIESGO CONSTANTE, con el techo forzado en las N corridas:
    #:
    #:     y = N − (N − y₀)·e^(−λ(x − x₀))
    #:
    #: El techo no es una eleccion de ajuste, es una cota dura. --trials
    #: cuenta secuencias DISTINTAS (optimizer_tpe.py usa CachedEvaluator y
    #: no evalua dos veces la misma), asi que en x = 3003 una corrida ya
    #: recorrio el espacio entero y tiene el optimo con certeza. Cualquier
    #: modelo que se estanque por debajo del 100 % es falso por
    #: construccion, y ese es el motivo para no dejar el techo libre: un
    #: y = N·c·(1−e^(−λx)) con c libre ajusta algo mejor dentro del rango
    #: medido (R² 0,976) y predice que TPE NUNCA converge, lo que
    #: contradice la cota.
    #:
    #: Se ajusta solo con los trials >= X0_RIESGO: antes la tasa todavia
    #: esta cayendo (2,21 % por trial en el primer tramo, 1,82 % en el
    #: segundo) porque el diseno inicial cubre lo facil. De ahi en adelante
    #: se estabiliza entre 0,89 % y 1,62 % por trial, y esa es la parte que
    #: sirve para extrapolar.
    X0_RIESGO = 21

    def riesgo(x, lam, y0=None, x0=X0_RIESGO):
        y0 = Y[X0_RIESGO - 1] if y0 is None else y0
        return N - (N - y0) * np.exp(-lam * (x - x0))

    estable = X >= X0_RIESGO
    (LAM,), _ = optimize.curve_fit(lambda x, l: riesgo(x, l), X[estable], Y[estable],
                                   p0=[0.01], maxfev=20000)
    y_sat = riesgo(X, LAM)

    def evals_para(objetivo):
        """Evaluaciones que el modelo de riesgo pide para que una fraccion
        `objetivo` de las corridas haya dado con el optimo."""
        y0 = Y[X0_RIESGO - 1]
        return X0_RIESGO - np.log((1 - objetivo) * N / (N - y0)) / LAM

    def r2(y, ajuste):
        return 1 - ((y - ajuste) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    res = Y - y_lin
    dw = (np.diff(res) ** 2).sum() / (res ** 2).sum()
    cruce = (N - lin.intercept) / lin.slope

    # Caja baja: la tabla tiene dos filas y tabla() reparte el alto entre
    # ellas, asi que con la altura habitual quedan separadisimas.
    ax = fig.add_axes([0.05, 0.635, 0.90, 0.205])
    filas = [
        ["Pendiente b", f"{lin.slope:.4f}".replace(".", ",") + " corridas por evaluación",
         fmt_ic(lin.slope - 1.96 * lin.stderr, lin.slope + 1.96 * lin.stderr, 4, suf=""),
         f"{r2(Y, y_lin):.4f}".replace(".", ","), f"{dw:.3f}".replace(".", ","),
         f"{100*(lin.intercept+lin.slope*80)/N:.1f} %".replace(".", ","),
         f"{100*(lin.intercept+lin.slope*100)/N:.1f} %".replace(".", ","),
         f"{100*(lin.intercept+lin.slope*150)/N:.1f} %".replace(".", ",")],
        ["Intercepto a", f"{lin.intercept:.3f}".replace(".", ",") + " corridas",
         fmt_ic(lin.intercept - 1.96 * lin.intercept_stderr,
                lin.intercept + 1.96 * lin.intercept_stderr, 3, suf=""), "", "", "", "", ""],
    ]
    filas.append(["Riesgo constante · λ",
                  f"{LAM:.5f}".replace(".", ",") + " por evaluación", "",
                  f"{r2(Y[estable], y_sat[estable]):.4f}".replace(".", ","), "",
                  f"{100*riesgo(80.0, LAM)/N:.1f} %".replace(".", ","),
                  f"{100*riesgo(100.0, LAM)/N:.1f} %".replace(".", ","),
                  f"{100*riesgo(150.0, LAM)/N:.1f} %".replace(".", ",")])
    tabla(ax, ["Modelo y parámetro", "Estimación", "IC 95 %", "R²",
               "Durbin-Watson", "x=80", "x=100", "x=150"],
          filas, [0.225, 0.235, 0.17, 0.085, 0.115, 0.055, 0.06, 0.055],
          "11 · La recta, y por qué no se puede extrapolar",
          nota="Las tres últimas columnas son la PREDICCIÓN de cada modelo, en % de las " + str(N) + " corridas.\n"
               "La recta da a x=150 un " + f"{100*(lin.intercept+lin.slope*150)/N:.1f}".replace(".", ",")
               + " %: más corridas de las que existen. Su Durbin-Watson es "
               + f"{dw:.3f}".replace(".", ",") + " donde 2 sería lo esperado, y su residuo en x=1 es de "
               + f"{res[0]:.1f}".replace(".", ",") + " corridas.\n"
               "El R² alto no lo salva: la curva es creciente pero CÓNCAVA. El modelo de riesgo se ajusta "
               "sólo con los trials ≥ " + str(X0_RIESGO) + ", donde la tasa ya se estabilizó.\n"
               "Su techo del 100 % no se eligió para que ajustara: «--trials» cuenta secuencias DISTINTAS, "
               "así que en x=3003 ya se recorrió el espacio entero.",
          resaltar=(0,))

    ax = fig.add_axes([0.095, 0.10, 0.375, 0.39])
    XE = np.arange(1, 161, dtype=float)
    ax.axhline(100, color=TINTA_3, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.text(158, 101.5, f"las {N} corridas", fontsize=7.5, color=TINTA_3, ha="right")
    ax.plot(XE, 100 * (lin.intercept + lin.slope * XE) / N, color=COLOR["random_search"],
            lw=1.8, ls=(0, (5, 2)), label="recta ajustada", zorder=4)
    ax.plot(XE, 100 * riesgo(XE, LAM) / N, color=COLOR["gridsearch"], lw=1.8,
            ls=(0, (5, 2)), label="riesgo constante", zorder=4)
    ax.plot(X, 100 * Y / N, color=COLOR["tpe"], lw=2.4, label="observado", zorder=5)
    ax.axvline(TRIALS, color=TINTA_3, lw=0.7, zorder=2)
    ax.text(TRIALS + 3, 8, "fin de lo medido", fontsize=7.5, color=TINTA_3, rotation=90)
    ax.set_ylim(0, 150); ax.set_xlim(0, 160)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("evaluaciones de mineplan", labelpad=4)
    ax.set_ylabel("% de corridas en el óptimo", labelpad=6)
    lg = ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax, "Las dos extrapolaciones",
          f"la recta cruza el 100 % en x≈{cruce:.0f} y sigue subiendo; "
          f"el de riesgo llega al 99 % en x≈{evals_para(0.99):.0f}")

    ax2 = fig.add_axes([0.60, 0.10, 0.355, 0.39])
    ax2.axhline(0, color=TINTA_3, lw=0.8, zorder=2)
    ax2.plot(X, res, color=COLOR["random_search"], lw=1.8, label="recta", zorder=4)
    # Solo desde X0_RIESGO: antes de ahi el modelo no se ajusto, y dibujar
    # su residuo seria reprocharle una zona que no pretende describir.
    ax2.plot(X[estable], (Y - y_sat)[estable], color=COLOR["gridsearch"], lw=1.8,
             label=f"riesgo constante (x ≥ {X0_RIESGO})", zorder=4)
    ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    ax2.set_xlabel("evaluaciones de mineplan", labelpad=4)
    ax2.set_ylabel("observado − ajustado (corridas)", labelpad=6)
    lg = ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    for t in lg.get_texts():
        t.set_color(TINTA_2)
    panel(ax2, "Residuos: dónde falla cada modelo",
          "una nube alrededor del cero es lo correcto · la recta dibuja una curva")
    pdf.savefig(fig); plt.close(fig)

    # ----------------------------------------- 12. una pagina por escenario
    for e in ESC:
        fig = plt.figure(figsize=APAISADO)
        encabezado(fig, f"Escenario {e}",
                   f"Óptimo exacto {mil(OPT[e]/1e6, 3)} MUSD con {OPT_IDS[e]} · "
                   f"{len(SEM)} semillas × {TRIALS} trials",
                   f"Rango del espacio: {pct(100*(OPT[e]-PEOR[e])/OPT[e], 1)} entre la mejor "
                   f"y la peor de las {len(ENUM_NPV[e])} secuencias válidas.")
        ps = [(e, s) for s in SEM]

        ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
        filas = []
        for k in ("tpe", "random_search"):
            g = sorted(brecha(k, p) for p in ps)
            filas.append([METODOS[k], pct(st.mean([brecha(k, p, 20) for p in ps])),
                          pct(st.mean([brecha(k, p, 40) for p in ps])),
                          pct(st.mean(g)), pct(st.stdev(g)), pct(g[0]), pct(g[-1]),
                          f"{sum(1 for x in g if x == 0)}/{len(SEM)}"])
        filas.append([f"GridSearch completo ({N_GRID} pts)", "—", "—",
                      "0,000 %", "0,000 %", "0,000 %", "0,000 %", "1/1"])
        tabla(ax, ["Método", "Brecha 20", "Brecha 40", f"Brecha {TRIALS}",
                   "Desv. est.", "Mejor", "Peor", "Brecha cero"],
              filas, [0.215, 0.11, 0.11, 0.115, 0.115, 0.11, 0.11, 0.115],
              f"Escenario {e} · brecha al óptimo exacto",
              nota="GridSearch evalúa las " + str(N_GRID) + " secuencias, así que acierta siempre y no tiene "
                   "dispersión entre semillas; gasta " + f"{N_GRID/TRIALS:.0f}".replace(".", ",")
                   + " veces el presupuesto de los otros dos.",
              resaltar=(0,))

        ax = fig.add_axes([0.095, 0.085, 0.375, 0.32])
        mt = [st.mean([100 * (OPT[e] - CURVA["tpe"][p][t]) / OPT[e] for p in ps])
              for t in range(TRIALS)]
        mr = [st.mean([100 * (OPT[e] - CURVA["random_search"][p][t]) / OPT[e] for p in ps])
              for t in range(TRIALS)]
        ax.plot(range(1, TRIALS + 1), mt, color=COLOR["tpe"], lw=2, label="TPE", zorder=4)
        ax.plot(range(1, TRIALS + 1), mr, color=COLOR["random_search"], lw=2,
                label="Random Search", zorder=4)
        ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlabel("evaluaciones de mineplan", labelpad=4)
        ax.set_ylabel("brecha al óptimo (%)", labelpad=6)
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:.0f}".replace(".", ",")))
        panel(ax, "Convergencia", "promedio de las semillas · eje desde cero")
        leyenda(fig, ax, 0.012, n=2)

        ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.32])
        ax2.hist([brecha("random_search", p) for p in ps], bins=18,
                 color=COLOR["random_search"], alpha=0.85, edgecolor="none",
                 label="Random Search", zorder=3)
        ax2.hist([brecha("tpe", p) for p in ps], bins=18, color=COLOR["tpe"],
                 alpha=0.85, edgecolor="none", label="TPE", zorder=4)
        ax2.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax2.set_axisbelow(True)
        ax2.tick_params(length=0)
        ax2.set_xlabel("brecha al óptimo (%)", labelpad=4)
        ax2.set_ylabel("semillas", labelpad=6)
        ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:.1f}".replace(".", ",")))
        lg = ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
        for t in lg.get_texts():
            t.set_color(TINTA_2)
        panel(ax2, f"Reparto de las {len(SEM)} semillas", "más a la izquierda es mejor")
        pdf.savefig(fig); plt.close(fig)

    d = pdf.infodict()
    d["Title"] = "TPE vs Random Search vs GridSearch"
    d["Subject"] = (f"{len(ESC)} escenarios x {len(SEM)} semillas x {TRIALS} trials, "
                    f"con enumeracion completa del espacio")

# ================================================================== CSV
with (SALIDA / "optimos_exactos.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["escenario", "optimo_npv", "secuencia_optima", "peor_npv",
                "media_espacio", "rango_pct", "n_secuencias"])
    for e in ESC:
        w.writerow([e, f"{OPT[e]:.6f}", OPT_IDS[e], f"{PEOR[e]:.6f}",
                    f"{st.mean(ENUM_NPV[e].values()):.6f}",
                    f"{100*(OPT[e]-PEOR[e])/OPT[e]:.6f}", len(ENUM_NPV[e])])

with (SALIDA / "corridas.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["escenario", "semilla", "metodo"]
               + [f"mejor_npv_trial{t}" for t in CORTES]
               + [f"brecha_pct_trial{t}" for t in CORTES]
               + ["halla_optimo", "t_mineplan_s", "t_total_s", "secuencia_del_mejor"])
    for e in ESC:
        for s in SEM:
            for k in ("tpe", "random_search"):
                p = (e, s)
                rid = f"{ARGS.tanda}_sc{e}_s{s}"
                ids = con.execute("""SELECT ids FROM evaluaciones WHERE run_id=? AND metodo=?
                                     ORDER BY npv DESC LIMIT 1""", (rid, k)).fetchone()[0]
                w.writerow([e, s, METODOS[k]]
                           + [f"{CURVA[k][p][t-1]:.6f}" for t in CORTES]
                           + [f"{brecha(k, p, t):.6f}" for t in CORTES]
                           + [int(brecha(k, p) == 0), f"{TIEMPO[k][p][0]:.3f}",
                              f"{TIEMPO[k][p][1]:.3f}", ids])

with (SALIDA / "convergencia.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["trial", "brecha_pct_tpe", "brecha_pct_random", "razon"])
    for t in range(TRIALS):
        a = st.mean([100 * (OPT[p[0]] - CURVA["tpe"][p][t]) / OPT[p[0]] for p in PARES])
        b = st.mean([100 * (OPT[p[0]] - CURVA["random_search"][p][t]) / OPT[p[0]] for p in PARES])
        w.writerow([t + 1, f"{a:.6f}", f"{b:.6f}", f"{b/a:.4f}" if a else ""])

with (SALIDA / "puestos.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "puesto", "corridas", "pct", "acumulado_pct",
                "ic95_acum_inf", "ic95_acum_sup"])
    for k in ("tpe", "random_search"):
        cuenta = collections.Counter(puesto_de(k, p) for p in PARES)
        acum = 0
        for pu in sorted(cuenta):
            acum += cuenta[pu]
            lo, hi = ic_wilson(acum, N)
            w.writerow([METODOS[k], pu, cuenta[pu], f"{100*cuenta[pu]/N:.4f}",
                        f"{100*acum/N:.4f}", f"{100*lo:.4f}", f"{100*hi:.4f}"])

with (SALIDA / "puestos_por_corrida.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["escenario", "semilla", "metodo"]
               + [f"puesto_trial{t}" for t in CORTES] + ["n_secuencias"])
    for e in ESC:
        for sm in SEM:
            for k in ("tpe", "random_search"):
                w.writerow([e, sm, METODOS[k]]
                           + [puesto_de(k, (e, sm), t) for t in CORTES]
                           + [len(ENUM_NPV[e])])

with (SALIDA / "regresion_aciertos.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["evaluaciones", "corridas_en_optimo", "pct_observado",
                "ajuste_lineal", "residuo_lineal", "ajuste_riesgo", "residuo_riesgo"])
    for i, t in enumerate(X):
        w.writerow([int(t), int(Y[i]), f"{100*Y[i]/N:.4f}", f"{y_lin[i]:.4f}",
                    f"{Y[i]-y_lin[i]:.4f}", f"{y_sat[i]:.4f}", f"{Y[i]-y_sat[i]:.4f}"])

with (SALIDA / "regresion_coeficientes.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["modelo", "parametro", "valor", "ee", "ic95_inf", "ic95_sup"])
    w.writerow(["lineal", "pendiente_b", f"{lin.slope:.6f}", f"{lin.stderr:.6f}",
                f"{lin.slope-1.96*lin.stderr:.6f}", f"{lin.slope+1.96*lin.stderr:.6f}"])
    w.writerow(["lineal", "intercepto_a", f"{lin.intercept:.6f}", f"{lin.intercept_stderr:.6f}",
                f"{lin.intercept-1.96*lin.intercept_stderr:.6f}",
                f"{lin.intercept+1.96*lin.intercept_stderr:.6f}"])
    w.writerow(["lineal", "r2", f"{r2(Y, y_lin):.6f}", "", "", ""])
    w.writerow(["lineal", "durbin_watson", f"{dw:.6f}", "", "", ""])
    w.writerow(["lineal", "p_valor", f"{lin.pvalue:.6e}", "", "", ""])
    w.writerow(["lineal", "cruza_100pct_en_x", f"{cruce:.4f}", "", "", ""])
    w.writerow(["riesgo_constante", "lambda", f"{LAM:.6f}", "", "", ""])
    w.writerow(["riesgo_constante", "r2_tramo_estable", f"{r2(Y[estable], y_sat[estable]):.6f}",
                "", "", ""])
    w.writerow(["riesgo_constante", "x0_ajuste", str(X0_RIESGO), "", "", ""])
    w.writerow(["riesgo_constante", "techo", str(N), "", "", ""])
    for t in (80, 100, 120, 150, 200, 300):
        w.writerow(["lineal", f"prediccion_x{t}_pct",
                    f"{100*(lin.intercept+lin.slope*t)/N:.4f}", "", "", ""])
        w.writerow(["riesgo_constante", f"prediccion_x{t}_pct",
                    f"{100*riesgo(float(t), LAM)/N:.4f}", "", "", ""])
    for obj in (0.90, 0.95, 0.99):
        w.writerow(["riesgo_constante", f"evals_para_{int(100*obj)}pct",
                    f"{evals_para(obj):.2f}", "", "", ""])

with (SALIDA / "wilcoxon.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["presupuesto", "n_pares", "brecha_tpe_pct", "brecha_random_pct",
                "ventaja_pp", "ic95_ventaja_inf", "ic95_ventaja_sup",
                "dif_media_npv", "dif_mediana_npv", "estadistico_W",
                "p_valor", "gana_tpe", "empata", "pierde_tpe"])
    for t in CORTES:
        dd = [CURVA["tpe"][p][t - 1] - CURVA["random_search"][p][t - 1] for p in PARES]
        W = wilcoxon(dd, alternative="greater")
        bt = st.mean([brecha("tpe", p, t) for p in PARES])
        br = st.mean([brecha("random_search", p, t) for p in PARES])
        w.writerow([t, N, f"{bt:.6f}", f"{br:.6f}", f"{br-bt:.6f}",
                    f"{IC_VENT[t][0]:.6f}", f"{IC_VENT[t][1]:.6f}",
                    f"{st.mean(dd):.6f}", f"{st.median(dd):.6f}",
                    f"{W.statistic:.1f}", f"{W.pvalue:.6e}",
                    sum(1 for x in dd if x > 0), sum(1 for x in dd if x == 0),
                    sum(1 for x in dd if x < 0)])

print(f"PDF  -> {pdf_path}")
for f in sorted(SALIDA.glob("*.csv")):
    print(f"CSV  -> {f}")
