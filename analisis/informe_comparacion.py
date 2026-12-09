#!/usr/bin/env python3
"""Informe de la comparacion de los 4 optimizadores sobre 5 escenarios x 10 semillas.

Solo datos: tablas y graficos, sin interpretacion. Las definiciones de cada
columna van al pie de su tabla.

    python3 analisis/informe_comparacion.py [--salida ~/Desktop/informe_comparacion]
"""
import argparse
import collections
import csv
import glob
import re
import statistics as st
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="esc",
                help="Prefijo de la tanda en resultados/runs/ (default: %(default)s). "
                     "Las carpetas son <prefijo>_sc<escenario>_s<semilla>.")
ap.add_argument("--salida", default=None)
ap.add_argument("--titulo", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop/informe_comparacion"

METODOS = {"tpe": "TPE", "bo_gp": "BO-GP", "combo": "COMBO", "smac": "SMAC3"}
CLAVES = list(METODOS)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
COLOR = {c: SERIES[i] for i, c in enumerate(CLAVES)}
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE = "#e8e8e4", "#fcfcfb"
TRIALS = 20   # se recalcula con los datos leidos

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


# ------------------------------------------------------------------- datos
NPV, WALL, ELAPSED, IDS = (collections.defaultdict(dict) for _ in range(4))
for d in glob.glob(str(RAIZ / f"resultados/runs/{ARGS.runs}_sc*_s*")):
    m = re.search(r"_sc(\d+)_s(\d+)$", d)
    clave = (int(m.group(1)), int(m.group(2)))
    for k in METODOS:
        filas = list(csv.DictReader(open(f"{d}/resultados_{k}.csv")))
        NPV[k][clave] = [float(r["npv"]) for r in filas]
        IDS[k][clave] = [r["ids"] for r in filas]
        WALL[k][clave] = sum(float(r["wall_time_s"]) for r in filas)
        ELAPSED[k][clave] = float(filas[-1]["elapsed_s"])

if not NPV["tpe"]:
    raise SystemExit(f"No hay corridas en resultados/runs/{ARGS.runs}_sc*_s*")
TRIALS = len(next(iter(NPV["tpe"].values())))
#: Cortes de presupuesto para la convergencia. Con 20 trials son 5/10/20;
#: con 60, 20/40/60.
CORTES = (5, 10, 20) if TRIALS <= 20 else (20, TRIALS // 2, TRIALS)

ESC = sorted({a for a, _ in NPV["tpe"]})
SEM = sorted({b for _, b in NPV["tpe"]})
PARES = [(e, s) for e in ESC for s in SEM]


def mejor(k, p, hasta=TRIALS):
    return max(NPV[k][p][:hasta])


# ------------------------------------------------------------------- tabla
def tabla(ax, encabezados, filas, anchos, titulo="", nota=None, resaltar=()):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    if titulo:
        ax.text(0, 0.99, titulo, fontsize=11, fontweight="bold", color=TINTA, va="top")
    y_enc = 0.80 if titulo else 0.96
    tope = y_enc - 0.09
    piso = 0.14 if nota else 0.03
    n = len(filas)
    alto = (tope - piso) / max(n, 1)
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


def barras(ax, categorias, series, ylabel, desde_cero=False, ancho=0.2, fmt=mil):
    pos = list(range(len(categorias)))
    vals = []
    for k, (etq, color, v) in enumerate(series):
        off = (k - (len(series) - 1) / 2) * (ancho * 1.08)
        ax.bar([i + off for i in pos], v, width=ancho, color=color,
               edgecolor="none", label=etq, zorder=3)
        vals += list(v)
    ax.set_xticks(pos); ax.set_xticklabels(categorias, fontsize=9)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    ax.set_ylabel(ylabel, labelpad=6)
    lo, hi = min(vals), max(vals)
    if desde_cero:
        ax.set_ylim(0, hi * 1.16)
    else:
        piso = lo - (hi - lo) * 0.35
        ax.set_ylim(piso, hi + (hi - piso) * 0.14)
        ax.plot([0, 0], [0, 0.022], transform=ax.transAxes, color=SUPERFICIE,
                lw=3.5, clip_on=False, zorder=5)
        for dy in (0.012, 0.022):
            ax.plot([-0.022, 0.022], [dy - 0.006, dy + 0.006], transform=ax.transAxes,
                    color=TINTA_3, lw=0.9, clip_on=False, zorder=6)
    return vals


def panel(ax, titulo, subtitulo):
    ax.text(0, 1.10, titulo, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color=TINTA, va="baseline")
    ax.text(0, 1.035, subtitulo, transform=ax.transAxes, fontsize=7.8,
            color=TINTA_3, va="baseline")


def leyenda(fig, ax, y):
    man, etq = ax.get_legend_handles_labels()
    lg = fig.legend(man, etq, frameon=False, fontsize=8.5, ncol=len(CLAVES),
                    loc="lower left", bbox_to_anchor=(0.113, y))
    for t in lg.get_texts():
        t.set_color(TINTA_2)


# ================================================================== el PDF
SALIDA.mkdir(parents=True, exist_ok=True)
pdf_path = SALIDA / "comparacion_optimizadores.pdf"

with PdfPages(pdf_path) as pdf:

    # ---------------------------------------------------- 1. resumen global
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.955, ARGS.titulo or "Comparación de optimizadores", fontsize=18,
             fontweight="bold", color=TINTA)
    fig.text(0.05, 0.925,
             f"4 métodos · {len(ESC)} escenarios × {len(SEM)} semillas × {TRIALS} trials · "
             f"{len(CLAVES)*len(PARES)*TRIALS:,}".replace(",", ".") +
             f" evaluaciones de mineplan en {len(CLAVES)*len(PARES)} corridas",
             fontsize=9.5, color=TINTA_2)
    fig.text(0.05, 0.905, f"Escenarios: {' · '.join(str(e) for e in ESC)}    "
             f"Semillas: {' · '.join(str(s) for s in SEM)}",
             fontsize=8, color=TINTA_3)

    ax = fig.add_axes([0.05, 0.50, 0.90, 0.34])
    filas = []
    for k in CLAVES:
        t5 = st.mean([mejor(k, p, CORTES[0]) for p in PARES])
        t10 = st.mean([mejor(k, p, CORTES[1]) for p in PARES])
        t20 = st.mean([mejor(k, p) for p in PARES])
        w = st.mean([WALL[k][p] for p in PARES])
        el = st.mean([ELAPSED[k][p] for p in PARES])
        filas.append([METODOS[k], mil(t5), mil(t10), mil(t20),
                      mil(t20 - t5), f"{w:,.1f} s".replace(".", ","),
                      f"{el:,.1f} s".replace(".", ","),
                      f"{el - w:+,.1f} s".replace(".", ",")])
    tabla(ax, ["Método", f"Trial {CORTES[0]}", f"Trial {CORTES[1]}", f"Trial {CORTES[2]}", f"Δ {CORTES[0]}→{CORTES[2]}",
               "Sólo mineplan", "Total corrida", "Overhead"],
          filas, [0.13, 0.135, 0.135, 0.135, 0.12, 0.115, 0.115, 0.115],
          "1 · Resumen global (media de las 50 corridas)",
          nota="«Trial N»: mejor VAN acumulado tras N evaluaciones. «Sólo mineplan»: suma de wall_time_s.\n"
               "«Total corrida»: elapsed_s del último trial, que incluye el tiempo que el optimizador usa "
               "en proponer. «Overhead»: la diferencia.")

    ax = fig.add_axes([0.095, 0.085, 0.375, 0.33])
    barras(ax, [f"Trial {c}" for c in CORTES],
           [(METODOS[k], COLOR[k],
             [st.mean([mejor(k, p, t) for p in PARES]) for t in CORTES]) for k in CLAVES],
           "VAN")
    panel(ax, "Mejor VAN acumulado", "eje recortado, no empieza en cero")

    ax2 = fig.add_axes([0.60, 0.085, 0.355, 0.33])
    barras(ax2, ["Sólo mineplan", "Total corrida"],
           [(METODOS[k], COLOR[k],
             [st.mean([WALL[k][p] for p in PARES]), st.mean([ELAPSED[k][p] for p in PARES])])
            for k in CLAVES], "segundos", desde_cero=True, ancho=0.2,
           fmt=lambda v: f"{v:,.0f}".replace(",", "."))
    panel(ax2, "Tiempo por corrida", "eje desde cero")
    leyenda(fig, ax, 0.012)

    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------- 2. gana / empata / pierde
    for rival in [c for c in CLAVES if c != "tpe"]:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.955, f"TPE frente a {METODOS[rival]}", fontsize=17,
                 fontweight="bold", color=TINTA)
        fig.text(0.05, 0.925,
                 f"Comparación semilla a semilla del mejor VAN tras {TRIALS} evaluaciones. "
                 f"{len(SEM)} semillas por escenario.",
                 fontsize=9.5, color=TINTA_2)

        filas, tg, te, tp = [], 0, 0, 0
        for e in ESC:
            g = t_ = p_ = 0; difs = []
            for s in SEM:
                a, b = mejor("tpe", (e, s)), mejor(rival, (e, s))
                difs.append(a - b)
                if a > b: g += 1
                elif a < b: p_ += 1
                else: t_ += 1
            tg += g; te += t_; tp += p_
            filas.append([f"escenario {e}", str(g), str(t_), str(p_),
                          mil(st.mean(difs)), mil(min(difs)), mil(max(difs))])
        filas.append(["TOTAL", str(tg), str(te), str(tp), "", "", ""])
        ax = fig.add_axes([0.05, 0.52, 0.90, 0.33])
        tabla(ax, ["Escenario", "TPE gana", "Empata", "TPE pierde",
                   "Dif. media", "Dif. mínima", "Dif. máxima"],
              filas, [0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14],
              f"Resultado por escenario  ·  {METODOS['tpe']} vs {METODOS[rival]}",
              nota="«Dif.»: VAN de TPE menos VAN del rival, en el mismo escenario y semilla. "
                   "Negativa = gana el rival.",
              resaltar=(len(filas) - 1,))

        ax = fig.add_axes([0.08, 0.10, 0.40, 0.32])
        pos = list(range(len(ESC)))
        g = [sum(1 for s in SEM if mejor("tpe", (e, s)) > mejor(rival, (e, s))) for e in ESC]
        t_ = [sum(1 for s in SEM if mejor("tpe", (e, s)) == mejor(rival, (e, s))) for e in ESC]
        p_ = [sum(1 for s in SEM if mejor("tpe", (e, s)) < mejor(rival, (e, s))) for e in ESC]
        ax.bar(pos, g, 0.6, color="#2a78d6", label="TPE gana", zorder=3)
        ax.bar(pos, t_, 0.6, bottom=g, color="#b7b7b2", label="Empata", zorder=3)
        ax.bar(pos, p_, 0.6, bottom=[a + b for a, b in zip(g, t_)],
               color="#eb6834", label="TPE pierde", zorder=3)
        ax.set_xticks(pos); ax.set_xticklabels([f"esc {e}" for e in ESC])
        ax.set_ylim(0, len(SEM)); ax.set_ylabel("semillas", labelpad=6)
        ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(length=0)
        panel(ax, "Reparto de las 10 semillas", "")
        lg = ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left",
                       bbox_to_anchor=(0, -0.21))
        for x in lg.get_texts(): x.set_color(TINTA_2)

        ax = fig.add_axes([0.58, 0.10, 0.38, 0.32])
        difs = [[mejor("tpe", (e, s)) - mejor(rival, (e, s)) for s in SEM] for e in ESC]
        bp = ax.boxplot(difs, patch_artist=True, widths=0.5,
                        medianprops=dict(color=TINTA, lw=1.2),
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor=TINTA_3, markeredgecolor="none"))
        for caja in bp["boxes"]:
            caja.set(facecolor="#cde2fb", edgecolor=TINTA_3, lw=0.8)
        for parte in ("whiskers", "caps"):
            for x in bp[parte]: x.set(color=TINTA_3, lw=0.8)
        ax.axhline(0, color=TINTA_3, lw=0.9)
        ax.set_xticklabels([f"esc {e}" for e in ESC])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: mil(v)))
        ax.yaxis.grid(True, color=REJILLA, lw=0.7); ax.set_axisbelow(True)
        ax.tick_params(length=0); ax.set_ylabel("VAN TPE − rival", labelpad=6)
        panel(ax, "Diferencia por semilla", "la línea en 0 separa ganar de perder")
        pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------- 3. convergencia por escenario
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.967, f"Mejor VAN acumulado tras {CORTES[0]}, {CORTES[1]} y {CORTES[2]} evaluaciones",
             fontsize=15, fontweight="bold", color=TINTA)
    fig.text(0.07, 0.948,
             "Media de las 10 semillas de cada escenario. Un panel por escenario, "
             "eje recortado.", fontsize=8.5, color=TINTA_2)
    primero = None
    for i, e in enumerate(ESC):
        # Arrancan en 0.775, no en 0.845: el titulo de cada panel se dibuja un
        # 10% de su alto por encima y chocaba con el titulo de la pagina.
        y = 0.775 - 0.163 * i
        ax = fig.add_axes([0.125, y, 0.835, 0.108])
        if primero is None:
            primero = ax
        barras(ax, [f"Trial {c}" for c in CORTES],
               [(METODOS[k], COLOR[k],
                 [st.mean([mejor(k, (e, s), t) for s in SEM]) for t in CORTES])
                for k in CLAVES], "VAN")
        panel(ax, f"Escenario {e}", "")
    leyenda(fig, primero, 0.902)
    pdf.savefig(fig); plt.close(fig)

    # tabla de la convergencia
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.955, "Mejor VAN acumulado · tabla", fontsize=17,
             fontweight="bold", color=TINTA)
    fig.text(0.05, 0.928, "Media de las 10 semillas de cada escenario.",
             fontsize=9.5, color=TINTA_2)
    filas = []
    for e in ESC:
        for k in CLAVES:
            v = [st.mean([mejor(k, (e, s), t) for s in SEM]) for t in CORTES]
            filas.append([f"escenario {e} · {METODOS[k]}"] + [mil(x) for x in v]
                         + [mil(v[2] - v[0])])
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    tabla(ax, ["Escenario · método", f"Trial {CORTES[0]}", f"Trial {CORTES[1]}", f"Trial {CORTES[2]}", f"Δ {CORTES[0]}→{CORTES[2]}"],
          filas, [0.28, 0.18, 0.18, 0.18, 0.18],
          nota="«Δ 5→20»: cuánto mejora el método entre el trial 5 y el 20.")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 4. tiempos por escenario
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.955, "Tiempo por corrida", fontsize=17, fontweight="bold", color=TINTA)
    fig.text(0.05, 0.928,
             "Media de las 10 semillas de cada escenario. Una corrida son "
             f"{TRIALS} evaluaciones.", fontsize=9.5, color=TINTA_2)
    filas = []
    for e in ESC:
        for k in CLAVES:
            w = st.mean([WALL[k][(e, s)] for s in SEM])
            el = st.mean([ELAPSED[k][(e, s)] for s in SEM])
            filas.append([f"escenario {e} · {METODOS[k]}",
                          f"{w:,.1f}".replace(".", ","), f"{el:,.1f}".replace(".", ","),
                          f"{el - w:+,.1f}".replace(".", ","),
                          f"{w / TRIALS:,.2f}".replace(".", ",")])
    ax = fig.add_axes([0.05, 0.42, 0.52, 0.47])
    tabla(ax, ["Escenario · método", "Mineplan (s)", "Total (s)", "Overhead (s)", "s/evaluación"],
          filas, [0.30, 0.18, 0.17, 0.18, 0.17],
          nota="«Total» es elapsed_s e incluye el tiempo del optimizador.")
    ax = fig.add_axes([0.65, 0.47, 0.31, 0.37])
    barras(ax, [f"esc {e}" for e in ESC],
           [(METODOS[k], COLOR[k], [st.mean([ELAPSED[k][(e, s)] for s in SEM]) for e in ESC])
            for k in CLAVES], "segundos", desde_cero=True,
           fmt=lambda v: f"{v:,.0f}".replace(",", "."))
    panel(ax, "Tiempo total por corrida", "incluye el overhead del optimizador")
    leyenda(fig, ax, 0.40)
    pdf.savefig(fig); plt.close(fig)

    # ---------------------------------------- 5. la tabla completa, 50 corridas
    for k in CLAVES:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.955, f"Detalle completo · {METODOS[k]}", fontsize=17,
                 fontweight="bold", color=TINTA)
        fig.text(0.05, 0.928,
                 "Mejor VAN tras 20 evaluaciones, una fila por escenario y una "
                 "columna por semilla.", fontsize=9.5, color=TINTA_2)
        filas = []
        for e in ESC:
            filas.append([f"escenario {e}"] + [mil(mejor(k, (e, s))) for s in SEM])
        ax = fig.add_axes([0.04, 0.50, 0.93, 0.38])
        tabla(ax, ["Escenario"] + [str(s) for s in SEM], filas,
              [0.10] + [0.09] * len(SEM), "Mejor VAN por corrida")
        filas = []
        for e in ESC:
            filas.append([f"escenario {e}"] + [f"{ELAPSED[k][(e, s)]:,.1f}".replace(".", ",")
                                            for s in SEM])
        ax = fig.add_axes([0.04, 0.07, 0.93, 0.36])
        tabla(ax, ["Escenario"] + [str(s) for s in SEM], filas,
              [0.10] + [0.09] * len(SEM), "Tiempo total de la corrida (s)",
              nota="Incluye el tiempo que el optimizador usa en proponer.")
        pdf.savefig(fig); plt.close(fig)

    d = pdf.infodict()
    d["Title"] = "Comparacion de optimizadores"
    d["Subject"] = f"{len(ESC)} escenarios x {len(SEM)} semillas x {TRIALS} trials"

# ------------------------------------------------------------------- CSV
with (SALIDA / "corridas.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["escenario", "semilla", "metodo", f"mejor_trial{CORTES[0]}", f"mejor_trial{CORTES[1]}",
                f"mejor_trial{CORTES[2]}", "t_mineplan_s", "t_total_s", "overhead_s",
                "secuencia_del_mejor"])
    for e in ESC:
        for s in SEM:
            for k in CLAVES:
                p = (e, s); v = NPV[k][p]
                i = max(range(len(v)), key=v.__getitem__)
                w.writerow([e, s, METODOS[k], f"{mejor(k,p,CORTES[0]):.6f}", f"{mejor(k,p,CORTES[1]):.6f}",
                            f"{mejor(k,p):.6f}", f"{WALL[k][p]:.3f}", f"{ELAPSED[k][p]:.3f}",
                            f"{ELAPSED[k][p]-WALL[k][p]:.3f}", IDS[k][p][i]])

with (SALIDA / "gana_empata_pierde.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["rival", "escenario", "tpe_gana", "empata", "tpe_pierde",
                "dif_media", "dif_min", "dif_max"])
    for rival in [c for c in CLAVES if c != "tpe"]:
        for e in ESC:
            difs = [mejor("tpe", (e, s)) - mejor(rival, (e, s)) for s in SEM]
            w.writerow([METODOS[rival], e, sum(1 for x in difs if x > 0),
                        sum(1 for x in difs if x == 0), sum(1 for x in difs if x < 0),
                        f"{st.mean(difs):.6f}", f"{min(difs):.6f}", f"{max(difs):.6f}"])

print(f"PDF  -> {pdf_path}")
for f in sorted(SALIDA.glob("*.csv")):
    print(f"CSV  -> {f}")
