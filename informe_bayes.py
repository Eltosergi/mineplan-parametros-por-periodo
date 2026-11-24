#!/usr/bin/env python3
"""Informe de la prueba de optimizadores bayesianos: PDF con tablas y barras.

Lee resultados/runs/bayes_s*/resultados_<metodo>.csv y deja en el escritorio
el PDF y las tablas en CSV (numeros crudos, para abrirlos en una planilla).

Decision de forma: el NPV ronda 5,2e7 y los metodos se separan ~1%. Una barra
desde cero deja las cuatro iguales, y truncar el eje de una barra miente sobre
la proporcion. Por eso maximo y promedio van como DELTA respecto al mejor NPV
encontrado (barra desde cero en espacio delta, con el absoluto etiquetado), y
la desviacion estandar como barra normal, que si es una magnitud desde cero.
"""
import csv
import glob
import re
import statistics as st
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

RAIZ = Path(__file__).resolve().parent
SALIDA = Path("/Users/eltosergi/Desktop/informe_bayes")

METODOS = {"bo_gp": "BO-GP", "combo": "COMBO", "smac": "SMAC3", "tpe": "TPE"}
TRIALS, ESCENARIOS = 20, 1

# Paleta del sistema de diseno, slots 1 y 2. Validada: todos los checks PASS
# (CVD protan DeltaE 24.7, vision normal 33.6, contraste >= 3:1).
AZUL, NARANJA = "#2a78d6", "#eb6834"
# Slots 1-4. Validados: CVD protan DeltaE 9.1 el peor par, vision normal 22.9.
# Aqua y amarillo quedan bajo 3:1 contra la superficie -> regla de relieve:
# se compensan con etiqueta directa en cada barra y con las tablas.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE = "#e8e8e4", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
    "axes.edgecolor": REJILLA, "axes.linewidth": 0.8,
    "axes.labelcolor": TINTA_2, "text.color": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def mil(x, decimales=0):
    """Separador de miles a la espanola: 52.777.051."""
    s = f"{abs(x):,.{decimales}f}".replace(",", "@").replace(".", ",").replace("@", ".")
    return ("\u2212" if x < 0 else "") + s


def millones(x):
    """Etiqueta compacta para las barras: 52,777 M. Las etiquetas largas se
    pisaban entre si cuando dos barras quedaban juntas."""
    return f"{abs(x) / 1e6:,.3f}".replace(",", "@").replace(".", ",").replace("@", ".") + " M"


def eje_miles(ax):
    """Ticks legibles. Sin esto matplotlib saca un '1e6' suelto arriba del eje,
    que obliga a multiplicar mentalmente cada tick."""
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: mil(v)))


def titulo_panel(ax, titulo, subtitulo):
    """Titulo ARRIBA y subtitulo debajo. Con ax.set_title(pad=...) el subtitulo
    quedaba por encima del titulo."""
    ax.text(0, 1.105, titulo, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color=TINTA, va="baseline")
    ax.text(0, 1.035, subtitulo, transform=ax.transAxes, fontsize=7.8,
            color=TINTA_3, va="baseline")


# --------------------------------------------------------------- datos
def leer():
    datos = {}
    for carpeta in sorted(glob.glob(str(RAIZ / "resultados/runs/bayes_*"))):
        semilla = int(re.search(r"bayes_s(\d+)", carpeta).group(1))
        for clave in METODOS:
            archivo = Path(carpeta) / f"resultados_{clave}.csv"
            if not archivo.exists():
                continue
            with archivo.open() as fh:
                filas = list(csv.DictReader(fh))
            datos.setdefault(clave, {})[semilla] = {
                "npv": [float(f["npv"]) for f in filas],
                "ids": [f["ids"] for f in filas],
            }
    return datos


datos = leer()
semillas = sorted(datos["bo_gp"])
if not semillas:
    raise SystemExit("No se encontraron corridas en resultados/runs/bayes_s*")

# Mejor de cada corrida y la secuencia que lo logro.
mejor_por_corrida = {}
plan_del_mejor = {}
for clave in METODOS:
    mejor_por_corrida[clave] = []
    for s in semillas:
        npvs = datos[clave][s]["npv"]
        i = max(range(len(npvs)), key=npvs.__getitem__)
        mejor_por_corrida[clave].append(npvs[i])
        plan_del_mejor[(clave, s)] = datos[clave][s]["ids"][i]

resumen = {}
for clave in METODOS:
    b = mejor_por_corrida[clave]
    todas = [v for s in semillas for v in datos[clave][s]["npv"]]
    resumen[clave] = {
        "max": max(b), "prom": st.mean(b), "desv": st.stdev(b), "min": min(b),
        "max_todas": max(todas), "prom_todas": st.mean(todas),
        "desv_todas": st.stdev(todas), "n": len(todas),
    }

REFERENCIA = max(r["max"] for r in resumen.values())
CLAVES = list(METODOS)
NOMBRES = [METODOS[c] for c in CLAVES]


# --------------------------------------------------------------- tablas
def tabla(ax, encabezados, filas, anchos, titulo, nota=None, resaltar=None):
    """Tabla legible: cabecera con una regla, filas con tinta de texto (nunca
    el color de una serie) y numeros tabulares para que las columnas cuadren."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Bandas fijas en coordenadas de ejes: titulo, encabezado, filas, nota.
    # Antes las filas arrancaban pegadas al borde y el titulo las pisaba.
    ax.text(0, 0.99, titulo, fontsize=11, fontweight="bold", color=TINTA, va="top")
    n = len(filas)
    y_enc = 0.74
    tope = y_enc - 0.13
    piso = 0.16 if nota else 0.04
    alto = (tope - piso) / max(n, 1)
    y = y_enc

    x = 0.0
    for enc, w in zip(encabezados, anchos):
        ax.text(x + (w - 0.01 if enc != encabezados[0] else 0), y, enc,
                fontsize=8, color=TINTA_2, fontweight="bold",
                ha="right" if enc != encabezados[0] else "left", va="center")
        x += w
    ax.plot([0, 1], [y_enc - 0.055] * 2, color=TINTA_3, lw=0.9, clip_on=False)

    y = tope
    for i, fila in enumerate(filas):
        y -= alto * 0.5 if i == 0 else alto
        if resaltar is not None and i == resaltar:
            ax.add_patch(plt.Rectangle((-0.012, y - alto * 0.42), 1.024, alto * 0.84,
                                       facecolor="#f0f4fa", edgecolor="none", zorder=0))
        x = 0.0
        for j, (celda, w) in enumerate(zip(fila, anchos)):
            negrita = (resaltar is not None and i == resaltar)
            ax.text(x + (w - 0.01 if j else 0), y, celda, fontsize=8.5,
                    color=TINTA if j == 0 or negrita else TINTA_2,
                    fontweight="bold" if negrita else "normal",
                    ha="right" if j else "left", va="center",
                    family="DejaVu Sans Mono" if j else "DejaVu Sans")
            x += w
        ax.plot([0, 1], [y - alto * 0.5] * 2, color=REJILLA, lw=0.6, clip_on=False)

    if nota:
        ax.text(0, piso - 0.03, nota, fontsize=7.5, color=TINTA_3, va="top")


# --------------------------------------------------------------- barras
def piso_recortado(valores):
    """Base del eje cuando los valores son grandes y casi iguales. Devuelve
    None si arrancar en cero ya se lee bien."""
    lo, hi = min(valores), max(valores)
    if lo <= 0 or (hi - lo) / hi > 0.25:
        return None                      # desde cero se distingue solo
    bruto = lo - (hi - lo) * 0.35
    paso = 10 ** (len(str(int(hi - lo))) - 1)
    return max(0.0, (bruto // paso) * paso)


def marca_de_corte(ax):
    """Zigzag en la base del eje Y. El eje recortado exagera la diferencia
    entre barras, asi que hay que decirlo, no esconderlo."""
    ax.plot([0, 0], [0, 0.022], transform=ax.transAxes, color=SUPERFICIE,
            lw=3.5, clip_on=False, zorder=5)
    for dy in (0.012, 0.022):
        ax.plot([-0.022, 0.022], [dy - 0.006, dy + 0.006], transform=ax.transAxes,
                color=TINTA_3, lw=0.9, clip_on=False, zorder=6)


def barras(ax, valores, titulo, subtitulo, formato, piso=None):
    """Valores ABSOLUTOS, una serie sobre 4 categorias nominales -> un solo
    color para todas las barras. Nada de degradado por valor: duplicaria el
    largo de la barra en el tono."""
    pos = list(range(len(valores)))
    ax.bar(pos, valores, width=0.52, color=AZUL, edgecolor="none", zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels(NOMBRES)
    titulo_panel(ax, titulo, subtitulo)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    eje_miles(ax)

    base = piso_recortado(valores) if piso is None else piso
    lo = base if base else 0.0
    hi = max(valores)
    ax.set_ylim(lo, hi + (hi - lo) * 0.22)
    if base:
        marca_de_corte(ax)

    # Etiqueta directa en las cuatro barras: son pocas, y con el eje recortado
    # el valor hay que poder leerlo sin interpolar contra la rejilla.
    for i, v in enumerate(valores):
        ax.text(i, v + (hi - lo) * 0.035, formato(i), ha="center", va="bottom",
                fontsize=8, color=TINTA, fontweight="bold")


# =========================================================== el PDF
SALIDA.mkdir(parents=True, exist_ok=True)
pdf_path = SALIDA / "informe_optimizadores_bayesianos.pdf"

with PdfPages(pdf_path) as pdf:

    # ---------------------------------------------------- pagina 1: tablas
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.955, "Optimizadores bayesianos: comparación", fontsize=18,
             fontweight="bold", color=TINTA)
    fig.text(0.07, 0.934,
             f"{len(METODOS)} métodos · {len(semillas)} semillas independientes · "
             f"{TRIALS} trials · {ESCENARIOS} escenario · "
             f"{len(METODOS)*len(semillas)*TRIALS} evaluaciones de mineplan",
             fontsize=9.5, color=TINTA_2)
    fig.text(0.07, 0.917, "Semillas: " + " · ".join(str(s) for s in semillas),
             fontsize=8, color=TINTA_3)

    orden = sorted(CLAVES, key=lambda c: -resumen[c]["prom"])
    ax = fig.add_axes([0.07, 0.635, 0.86, 0.235])
    tabla(ax,
          ["Método", "Máximo", "Promedio", "Desv. est.", "Mínimo"],
          [[METODOS[c], mil(resumen[c]["max"]), mil(resumen[c]["prom"]),
            mil(resumen[c]["desv"]), mil(resumen[c]["min"])] for c in orden],
          [0.28, 0.18, 0.18, 0.18, 0.18],
          "1 · Resumen sobre las 5 semillas",
          nota="Estadísticos del MEJOR NPV de cada corrida (una corrida = 20 trials). "
               "Ordenado por promedio. Fila resaltada: mejor promedio.",
          resaltar=0)

    ax = fig.add_axes([0.07, 0.395, 0.86, 0.19])
    tabla(ax,
          ["Método"] + [str(s) for s in semillas],
          [[METODOS[c]] + [mil(v) for v in mejor_por_corrida[c]] for c in CLAVES],
          [0.20] + [0.16] * len(semillas),
          "2 · Mejor NPV por corrida",
          nota="Una columna por semilla. Es la materia prima de la tabla 1.")

    ax = fig.add_axes([0.07, 0.135, 0.86, 0.21])
    tabla(ax,
          ["Método", "Máximo", "Promedio", "Desv. est.", "n"],
          [[METODOS[c], mil(resumen[c]["max_todas"]), mil(resumen[c]["prom_todas"]),
            mil(resumen[c]["desv_todas"]), str(resumen[c]["n"])] for c in CLAVES],
          [0.28, 0.18, 0.18, 0.18, 0.18],
          "3 · Sobre todas las evaluaciones",
          nota="Las 100 evaluaciones de cada método (20 trials × 5 semillas), no sólo la mejor de cada\n"
               "corrida. Mide la calidad de la exploración: una desviación alta aquí es un método que\n"
               "prueba lejos, no inestabilidad.")

    fig.text(0.07, 0.065,
             "Nota de lectura: el máximo de un método es el mejor plan que encontró "
             "en cualquiera de sus 5 corridas;\nla desviación estándar mide cuánto "
             "depende de la semilla: más baja es más reproducible.",
             fontsize=7.5, color=TINTA_3, va="top")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------- pagina 2: los tres, por separado
    v_max = [resumen[c]["max"] for c in CLAVES]
    v_prom = [resumen[c]["prom"] for c in CLAVES]
    v_desv = [resumen[c]["desv"] for c in CLAVES]
    PISO = piso_recortado(v_max + v_prom)   # misma base para los dos de NPV

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.945, "Gráficos separados", fontsize=16, fontweight="bold", color=TINTA)
    fig.text(0.05, 0.915,
             "Los mismos números de la tabla 1, uno por panel. El eje de máximo y "
             "promedio NO empieza en cero (marca ≈ en la base): los cuatro métodos se\n"
             "separan ~1% sobre 52 millones y desde cero las barras saldrían idénticas. "
             "La diferencia entre barras se ve exagerada; el valor va etiquetado.",
             fontsize=9, color=TINTA_2, va="top")

    ax = fig.add_axes([0.085, 0.135, 0.225, 0.60])
    barras(ax, v_max, "Máximo", "mejor NPV de las 5 corridas · etiqueta en millones",
           lambda i: millones(v_max[i]), piso=PISO)
    ax.set_ylabel("NPV", labelpad=6)

    ax = fig.add_axes([0.415, 0.135, 0.225, 0.60])
    barras(ax, v_prom, "Promedio", "media del mejor de cada corrida · etiqueta en millones",
           lambda i: millones(v_prom[i]), piso=PISO)
    ax.set_ylabel("NPV", labelpad=6)

    ax = fig.add_axes([0.745, 0.135, 0.225, 0.60])
    barras(ax, v_desv, "Desviación estándar", "eje desde cero · menos es mejor",
           lambda i: mil(v_desv[i]), piso=0)
    ax.set_ylabel("NPV", labelpad=6)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------- pagina 3: junto
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.945, "Gráficos juntos", fontsize=16, fontweight="bold", color=TINTA)
    fig.text(0.05, 0.915,
             "Máximo y promedio comparten unidad y eje, así que van agrupados. La "
             "desviación estándar va en su propio panel: su escala es otra\n"
             "(centenas de miles contra decenas de millones) y meterla en un segundo "
             "eje inventaría una comparación que no existe.",
             fontsize=9, color=TINTA_2, va="top")

    ax = fig.add_axes([0.085, 0.145, 0.535, 0.58])
    ancho, pos = 0.3, list(range(len(CLAVES)))
    ax.bar([p - ancho * 0.55 for p in pos], v_max, width=ancho, color=AZUL,
           edgecolor="none", label="Máximo", zorder=3)
    ax.bar([p + ancho * 0.55 for p in pos], v_prom, width=ancho, color=NARANJA,
           edgecolor="none", label="Promedio", zorder=3)
    ax.set_xticks(pos); ax.set_xticklabels(NOMBRES, fontsize=10)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0); eje_miles(ax)
    ax.set_ylabel("NPV", labelpad=6)
    titulo_panel(ax, "Máximo y promedio",
                 "eje recortado, no empieza en cero · etiquetas en millones")
    hi = max(v_max)
    ax.set_ylim(PISO, hi + (hi - PISO) * 0.24)
    marca_de_corte(ax)
    leg = ax.legend(frameon=False, loc="lower left", fontsize=9, ncol=2,
                    bbox_to_anchor=(0, -0.145))
    for x in leg.get_texts():
        x.set_color(TINTA_2)
    for p_, v in zip(pos, v_max):
        ax.text(p_ - ancho * 0.55, v + (hi - PISO) * 0.03, millones(v), ha="center",
                va="bottom", fontsize=7.5, color=TINTA_2)
    for p_, v in zip(pos, v_prom):
        ax.text(p_ + ancho * 0.55, v + (hi - PISO) * 0.03, millones(v), ha="center",
                va="bottom", fontsize=7.5, color=TINTA_2)

    ax = fig.add_axes([0.725, 0.145, 0.245, 0.58])
    barras(ax, v_desv, "Desviación estándar", "otra unidad · panel aparte",
           lambda i: mil(v_desv[i]), piso=0)
    ax.set_ylabel("NPV", labelpad=6)
    pdf.savefig(fig); plt.close(fig)

    # --------------------------------- pagina 4: la tabla 2, como grafico
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.945, "Mejor NPV por corrida", fontsize=16, fontweight="bold",
             color=TINTA)
    fig.text(0.05, 0.915,
             "La tabla 2 como gráfico: las 20 corridas, agrupadas por semilla. Es de "
             "donde salen el máximo, el promedio y la desviación de las otras\n"
             "páginas. Eje recortado igual que antes. Cada método conserva su color "
             "en toda la página.",
             fontsize=9, color=TINTA_2, va="top")

    ax = fig.add_axes([0.105, 0.16, 0.865, 0.57])
    todos = [v for c in CLAVES for v in mejor_por_corrida[c]]
    piso2 = piso_recortado(todos)
    ancho = 0.2
    for k, c in enumerate(CLAVES):
        desplaz = (k - (len(CLAVES) - 1) / 2) * (ancho * 1.08)
        ax.bar([i + desplaz for i in range(len(semillas))], mejor_por_corrida[c],
               width=ancho, color=SERIES[k], edgecolor="none",
               label=METODOS[c], zorder=3)
    ax.set_xticks(range(len(semillas)))
    ax.set_xticklabels([f"semilla {s}" for s in semillas], fontsize=9.5)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0); eje_miles(ax)
    ax.set_ylabel("NPV", labelpad=6)
    hi2 = max(todos)
    ax.set_ylim(piso2, hi2 + (hi2 - piso2) * 0.18)
    marca_de_corte(ax)
    titulo_panel(ax, "Mejor NPV de cada corrida",
                 "4 métodos × 5 semillas = 20 corridas de 20 trials")
    leg = ax.legend(frameon=False, loc="lower left", fontsize=9, ncol=4,
                    bbox_to_anchor=(0, -0.155))
    for x in leg.get_texts():
        x.set_color(TINTA_2)
    pdf.savefig(fig); plt.close(fig)

    d = pdf.infodict()
    d["Title"] = "Optimizadores bayesianos: comparacion"
    d["Subject"] = (f"{len(METODOS)} metodos x {len(semillas)} semillas x {TRIALS} trials, "
                    f"{ESCENARIOS} escenario")

# --------------------------------------------------------------- CSV
# Numeros CRUDOS, con punto decimal y sin separador de miles: asi la planilla
# los lee como numeros en cualquier configuracion regional.
with (SALIDA / "tabla_resumen.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "maximo", "promedio", "desv_estandar", "minimo",
                "max_todas", "prom_todas", "desv_todas", "n_evaluaciones"])
    for c in CLAVES:
        r = resumen[c]
        w.writerow([METODOS[c], f"{r['max']:.6f}", f"{r['prom']:.6f}",
                    f"{r['desv']:.6f}", f"{r['min']:.6f}", f"{r['max_todas']:.6f}",
                    f"{r['prom_todas']:.6f}", f"{r['desv_todas']:.6f}", r["n"]])

with (SALIDA / "tabla_por_semilla.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "semilla", "mejor_npv", "secuencia_del_mejor"])
    for c in CLAVES:
        for s, v in zip(semillas, mejor_por_corrida[c]):
            w.writerow([METODOS[c], s, f"{v:.6f}", plan_del_mejor[(c, s)]])

print(f"PDF  -> {pdf_path}")
for f in sorted(SALIDA.glob("*.csv")):
    print(f"CSV  -> {f}")
