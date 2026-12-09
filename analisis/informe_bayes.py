#!/usr/bin/env python3
"""Informe de la prueba de optimizadores bayesianos: PDF con tablas y barras.

Lee resultados/runs/<patron>/resultados_<metodo>.csv y deja el PDF y las
tablas en CSV (numeros crudos, para abrirlos en una planilla).

    python3 analisis/informe_bayes.py                       todas las tandas
    python3 analisis/informe_bayes.py --runs 'bayes_s67*'   solo la de la semilla 67
    python3 analisis/informe_bayes.py --runs 'bayes_s67*' --salida ~/Desktop/informe_s67

Si una misma semilla se repite (--seed fija en prueba_bayes.sh), el informe lo
detecta y cambia de registro: ahi la desviacion estandar ya NO mide
sensibilidad a la semilla sino falta de determinismo, y presentarla como lo
primero seria enganoso.

Decision de forma: el NPV ronda 5,2e7 y los metodos se separan ~1%. Una barra
desde cero deja las cuatro iguales, y truncar el eje de una barra miente sobre
la proporcion. Por eso maximo y promedio van como DELTA respecto al mejor NPV
encontrado (barra desde cero en espacio delta, con el absoluto etiquetado), y
la desviacion estandar como barra normal, que si es una magnitud desde cero.
"""
import argparse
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

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent

_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_ap.add_argument("--runs", default="bayes_*",
                 help="Patron de las carpetas en resultados/runs/ (default: %(default)s).")
_ap.add_argument("--excluir", default=None,
                 help="Patron de carpetas a dejar FUERA, para separar tandas que "
                      "comparten prefijo (p.ej. --runs 'bayes_*' --excluir 'bayes_s67*').")
_ap.add_argument("--salida", default=None,
                 help="Carpeta donde dejar el PDF y los CSV (default: ~/Desktop/informe_bayes).")
_ap.add_argument("--titulo", default=None, help="Titulo de la portada.")
ARGS = _ap.parse_args()

SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop/informe_bayes"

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


def seg(x, decimales=1):
    """Segundos con coma decimal: 2,4 s."""
    return f"{x:,.{decimales}f}".replace(",", "@").replace(".", ",").replace("@", ".") + " s"


def eje_segundos(ax):
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: seg(v, 1)))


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
#
# Las corridas se agrupan en COLUMNAS del informe. Hay dos formas de nombrar
# una carpeta y cada una define su propio agrupamiento:
#
#   esc_sc<escenario>_s<semilla>   -> una columna por ESCENARIO (realizacion
#                                  geologica), con todas sus semillas dentro.
#                                  Es el experimento de escenarios.
#   bayes_s<semilla>[_r<n>]     -> una columna por CARPETA, que es un intento.
#
# Agrupar importa: los escenarios son problemas DISTINTOS (el NPV del escenario 9
# ronda 63M y el de la 106, 56M), asi que comparar metodos solo tiene sentido
# dentro de un escenario.

RE_ESCENA = re.compile(r"_sc(\d+)_s(\d+)$")
RE_INTENTO = re.compile(r"_s(\d+)(?:_r(\d+))?$")


def partes(nombre):
    """(clave_de_grupo, sub) para ordenar y agrupar."""
    m = RE_ESCENA.search(nombre)
    if m:
        return ("escenario", int(m.group(1)), int(m.group(2)))
    m = RE_INTENTO.search(nombre)
    if m:
        return ("intento", int(m.group(1)), int(m.group(2) or 1))
    return ("otro", 0, 0)


def leer(patron, excluir=None):
    fuera = ({Path(x).name for x in glob.glob(str(RAIZ / "resultados/runs" / excluir))}
             if excluir else set())
    datos, orden = {}, []
    for carpeta in sorted(glob.glob(str(RAIZ / "resultados/runs" / patron)),
                          key=lambda p: partes(Path(p).name)[1:]):
        nombre = Path(carpeta).name
        if nombre in fuera:
            continue
        presentes = [c for c in METODOS if (Path(carpeta) / f"resultados_{c}.csv").exists()]
        if not presentes:
            continue
        orden.append(nombre)
        for clave in presentes:
            with (Path(carpeta) / f"resultados_{clave}.csv").open() as fh:
                filas = list(csv.DictReader(fh))
            datos.setdefault(clave, {})[nombre] = {
                "npv": [float(f["npv"]) for f in filas],
                "ids": [f["ids"] for f in filas],
                # wall_time_s es el tiempo real de CADA evaluacion, en coma
                # flotante. computation_time viene en segundos enteros de
                # mineplan y no distingue 1,5 s de 2,4 s.
                "t": [float(f["wall_time_s"]) for f in filas],
            }
    return datos, orden


datos, carpetas = leer(ARGS.runs, ARGS.excluir)
if not carpetas:
    raise SystemExit(f"No se encontraron corridas en resultados/runs/{ARGS.runs}")

POR_ESCENA = partes(carpetas[0])[0] == "escenario"

if POR_ESCENA:
    GRUPO = "escenario"
    UNIDAD = "escenario"
    grupos = sorted({partes(n)[1] for n in carpetas})
    miembros = {g: [n for n in carpetas if partes(n)[1] == g] for g in grupos}
    ETIQUETAS = [f"escenario {g}" for g in grupos]
    SEMILLA_REPETIDA = False
else:
    GRUPO = "intento"
    UNIDAD = "intento"
    grupos = list(carpetas)
    miembros = {n: [n] for n in carpetas}
    _sem = [partes(n)[1] for n in carpetas]
    # Una misma semilla en varias carpetas = modo --seed fija: las repeticiones
    # deberian salir identicas y la desviacion entre ellas mide otra cosa.
    SEMILLA_REPETIDA = len(set(_sem)) < len(_sem)
    ETIQUETAS = ([f"rep. {partes(n)[2]}" for n in carpetas] if SEMILLA_REPETIDA
                 else [str(partes(n)[1]) for n in carpetas])

#: Articulos que concuerdan con UNIDAD: "escenario" es masculino e "intento"
#: tambien, pero se dejan parametrizados por si UNIDAD vuelve a cambiar.
ART_EL, ART_DEL, ART_ESE = ("el", "del", "ese")

#: NPV de cada grupo (todas las corridas que contiene, concatenadas).
npv_grupo = {
    c: {g: [v for n in miembros[g] for v in datos[c][n]["npv"]] for g in grupos}
    for c in METODOS
}
N_POR_GRUPO = len(next(iter(npv_grupo["bo_gp"].values())))

# ============================================================================
# Estadisticos POR INTENTO, sobre los NPV de TODOS los trials de ese intento.
# ============================================================================
# Un intento = una corrida de TRIALS evaluaciones de mineplan. Para cada uno:
#   maximo   = max de sus TRIALS NPV
#   promedio = suma de sus TRIALS NPV / TRIALS
#   minimo   = min de sus TRIALS NPV
# No es "el mejor de cada corrida y luego estadisticas entre corridas": eso
# daba maximo = promedio = minimo cuando los intentos son identicos, que es lo
# que pasa con --seed fija.

CLAVES = list(METODOS)
NOMBRES = [METODOS[c] for c in CLAVES]
# La UNIDAD de calculo es la CORRIDA, no el grupo. Para cada corrida se saca
# su estadistico sobre los TRIALS NPV que evaluo, y recien despues se resume
# entre las corridas del grupo.
#
# Agrupar primero y calcular despues estaba mal: el maximo de las 200
# evaluaciones de un escenario satura en el optimo global y tres metodos dan el
# MISMO numero, con lo que la columna deja de distinguir. Ademas escondia la
# dimension semilla, que es justo lo que se gano corriendo 10.
#
# El promedio es el unico que no cambia: la media de las medias por corrida es
# la media de todo, porque todas las corridas tienen los mismos TRIALS.

ESTADISTICOS = (
    ("max",  "Máximo",              lambda v: max(v),          True),
    ("prom", "Promedio",            lambda v: sum(v) / len(v), True),
    ("min",  "Mínimo",              lambda v: min(v),          True),
    ("desv", "Desviación estándar", lambda v: st.stdev(v),     False),
)
EN_NPV = [e for e in ESTADISTICOS if e[3]]

#: por_corrida[estadistico][metodo][carpeta] = valor de esa corrida
por_corrida = {
    k: {c: {n: f(datos[c][n]["npv"]) for n in carpetas} for c in CLAVES}
    for k, _, f, _ in ESTADISTICOS
}

#: por_grupo[estadistico][metodo] = [media de las corridas de cada grupo]
por_grupo = {
    k: {c: [st.mean([por_corrida[k][c][n] for n in miembros[g]]) for g in grupos]
        for c in CLAVES}
    for k, _, _f, _ in ESTADISTICOS
}

#: Dispersion ENTRE corridas de un grupo (entre semillas, si el grupo es una
#: escenario): cuanto cambia el MEJOR hallazgo al cambiar solo la semilla. Es la
#: medida de reproducibilidad, y se pierde por completo si se agrupan los NPV
#: antes de calcular.
HAY_REPETICIONES = all(len(miembros[g]) > 1 for g in grupos)
SUBUNIDAD = "semilla" if POR_ESCENA else "corrida"
entre_sub = {
    c: [st.stdev([por_corrida["max"][c][n] for n in miembros[g]]) if len(miembros[g]) > 1 else 0.0
        for g in grupos]
    for c in CLAVES
}

if HAY_REPETICIONES:
    MOSTRAR = ESTADISTICOS + (
        ("entre", f"Dispersión entre {SUBUNIDAD}s", None, False),
    )
else:
    MOSTRAR = ESTADISTICOS

VALORES = {k: por_grupo[k] for k, _, _f, _ in ESTADISTICOS}
VALORES["entre"] = entre_sub

# Agregado sobre TODAS las corridas de cada metodo (media de los por-corrida).
global_ = {k: {c: st.mean([por_corrida[k][c][n] for n in carpetas]) for c in CLAVES}
           for k, _, _f, _ in ESTADISTICOS}
global_["entre"] = {c: st.mean(entre_sub[c]) for c in CLAVES}

# Dispersion ENTRE GRUPOS: desviacion de los promedios de cada grupo.
entre_grupos = {
    c: (st.stdev(por_grupo["prom"][c]) if len(grupos) > 1 else 0.0)
    for c in CLAVES
}

# Victorias: en cuantos grupos el metodo tiene el mejor promedio.
victorias = {c: 0 for c in CLAVES}
for i, _g in enumerate(grupos):
    victorias[max(CLAVES, key=lambda c: por_grupo["prom"][c][i])] += 1

# ---------------------------------------------------------------- tiempos
# Mismo criterio que el NPV: el estadistico se saca POR CORRIDA sobre sus
# TRIALS evaluaciones y recien despues se promedia entre las corridas del
# grupo. El tiempo va en su propia seccion porque la unidad es otra.
TIEMPOS = (
    ("t_max",  "Tiempo máximo",   max),
    ("t_prom", "Tiempo promedio", lambda v: sum(v) / len(v)),
    ("t_min",  "Tiempo mínimo",   min),
)
t_por_corrida = {
    k: {c: {n: f(datos[c][n]["t"]) for n in carpetas} for c in CLAVES}
    for k, _, f in TIEMPOS
}
t_por_grupo = {
    k: {c: [st.mean([t_por_corrida[k][c][n] for n in miembros[g]]) for g in grupos]
        for c in CLAVES}
    for k, _, _f in TIEMPOS
}
t_global = {k: {c: st.mean([t_por_corrida[k][c][n] for n in carpetas]) for c in CLAVES}
            for k, _, _f in TIEMPOS}
#: Tiempo TOTAL de una corrida = suma de sus evaluaciones. Es lo que cuesta
#: lanzar el metodo una vez.
t_total_corrida = {c: {n: sum(datos[c][n]["t"]) for n in carpetas} for c in CLAVES}
t_total = {c: st.mean([t_total_corrida[c][n] for n in carpetas]) for c in CLAVES}

# Mejor plan visto, para la tabla de secuencias.
plan_del_mejor = {}
for c in CLAVES:
    for s in carpetas:
        npvs = datos[c][s]["npv"]
        i = max(range(len(npvs)), key=npvs.__getitem__)
        plan_del_mejor[(c, s)] = (datos[c][s]["ids"][i], npvs[i])



# --------------------------------------------------------------- tablas
def tabla(ax, encabezados, filas, anchos, titulo, nota=None, resaltar=None):
    """Tabla legible: cabecera con una regla, filas con tinta de texto (nunca
    el color de una serie) y numeros tabulares para que las columnas cuadren."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Bandas fijas en coordenadas de ejes: titulo, encabezado, filas, nota.
    # Antes las filas arrancaban pegadas al borde y el titulo las pisaba.
    if titulo:
        ax.text(0, 0.99, titulo, fontsize=11, fontweight="bold", color=TINTA, va="top")
    n = len(filas)
    # Sin titulo no hay que reservarle la banda de arriba.
    y_enc = 0.74 if titulo else 0.95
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
#
# REGLA DE COLOR DE TODO EL INFORME: el color identifica al METODO, siempre el
# mismo en todas las paginas. BO-GP azul, COMBO naranja, SMAC3 verde, TPE
# amarillo. Antes la pagina de "juntos" usaba esos mismos colores para
# maximo/promedio/minimo, asi que el verde era SMAC3 en una pagina y "minimo"
# en la siguiente. El estadistico se distingue por POSICION (que panel, que
# grupo del eje), nunca por color.

SALIDA.mkdir(parents=True, exist_ok=True)
pdf_path = SALIDA / "informe_optimizadores_bayesianos.pdf"
COLOR = {c: SERIES[k] for k, c in enumerate(CLAVES)}


def leyenda_metodos(ax, **kw):
    """Leyenda unica del informe: un color por metodo."""
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=len(CLAVES), **kw)
    for x in leg.get_texts():
        x.set_color(TINTA_2)
    return leg


def grupo_de_barras(ax, categorias, series, ancho=0.2):
    """series = [(etiqueta, color, [valor por categoria])]. Devuelve todos los
    valores dibujados, para fijar el eje."""
    pos = list(range(len(categorias)))
    vals = []
    for k, (etq, color, v) in enumerate(series):
        desplaz = (k - (len(series) - 1) / 2) * (ancho * 1.08)
        ax.bar([i + desplaz for i in pos], v, width=ancho, color=color,
               edgecolor="none", label=etq, zorder=3)
        vals += list(v)
    ax.set_xticks(pos)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    eje_miles(ax)
    return vals


def fijar_eje(ax, vals, holgura=0.14):
    piso = piso_recortado(vals)
    lo = piso if piso else 0.0
    ax.set_ylim(lo, max(vals) + (max(vals) - lo) * holgura)
    if piso:
        marca_de_corte(ax)


with PdfPages(pdf_path) as pdf:

    # ------------------------------------- pagina 1: una tabla por estadistico
    fig = plt.figure(figsize=(8.27, 11.69))
    titulo = ARGS.titulo or ("Optimizadores bayesianos: semilla fija"
                             if SEMILLA_REPETIDA else "Optimizadores bayesianos")
    fig.text(0.07, 0.962, titulo, fontsize=17, fontweight="bold", color=TINTA)
    n_corridas = len(carpetas)
    if POR_ESCENA:
        por_grupo_n = n_corridas // len(grupos)
        que = f"{len(grupos)} escenarios × {por_grupo_n} semillas × {TRIALS} trials"
        detalle = (f"Una columna por escenario. Cada celda se calcula POR CORRIDA sobre "
                   f"sus {TRIALS} NPV y luego se promedia entre las {por_grupo_n} semillas.")
    else:
        que = (f"{len(grupos)} intentos con la MISMA semilla ({partes(carpetas[0])[1]})"
               if SEMILLA_REPETIDA else f"{len(grupos)} intentos, semillas distintas")
        detalle = f"Cada celda sale de los {TRIALS} NPV de ESE intento."
    fig.text(0.07, 0.944,
             f"{len(METODOS)} métodos · {que}\n"
             + f"{len(METODOS) * n_corridas * TRIALS:,} evaluaciones de mineplan en "
               f"{n_corridas} corridas".replace(",", "."),
             fontsize=8.5, color=TINTA_2, va="top", linespacing=1.6)
    fig.text(0.07, 0.905, detalle, fontsize=8, color=TINTA_3)

    corridas_grupo = len(miembros[grupos[0]])
    # Con una sola corrida por columna, la columna ES la corrida y hablar de
    # "media de las corridas" sobra.
    agrup = (f", promediado sobre las {corridas_grupo} corridas de cada {UNIDAD}"
             if corridas_grupo > 1 else "")
    donde = f"cada {UNIDAD}" if corridas_grupo == 1 else "cada corrida"
    notas = {
        "max":  f"Mejor plan que encontró el método en {donde}{agrup}.",
        "prom": f"Suma de los {TRIALS} NPV de {donde} dividida por {TRIALS}{agrup}.",
        "min":  f"Peor plan que llegó a evaluar en {donde}{agrup}.",
        "desv": f"Dispersión de los {TRIALS} NPV DENTRO de {donde}{agrup}. "
                f"Mide cuánto explora.",
        "entre": f"Desviación del máximo entre las {corridas_grupo} {SUBUNIDAD}s de la "
                 f"{UNIDAD}. Mide reproducibilidad: cuánto cambia el mejor hallazgo\n"
                 f"al cambiar sólo la {SUBUNIDAD}. Más baja es más confiable.",
    }
    n_t = len(MOSTRAR)
    tope, piso_p = 0.885, 0.045
    alto_t = (tope - piso_p) / n_t
    for i, (clave, nombre, _f, _e) in enumerate(MOSTRAR):
        y = tope - alto_t * (i + 1)
        ax = fig.add_axes([0.07, y + alto_t * 0.08, 0.86, alto_t * 0.88])
        tabla(ax,
              ["Método"] + ETIQUETAS,
              [[METODOS[c]] + [mil(v) for v in VALORES[clave][c]] for c in CLAVES],
              [0.20] + [0.16] * len(grupos),
              f"{i+1} · {nombre} por {UNIDAD}",
              nota=notas[clave])

    pdf.savefig(fig); plt.close(fig)

    # ------------------------------- pagina 2: un panel por estadistico
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.967, "Gráficos separados", fontsize=16, fontweight="bold", color=TINTA)
    fig.text(0.07, 0.952,
             f"Un panel por estadístico, las {UNIDAD}s en el eje. El color es el "
             "MÉTODO, el mismo en todo el informe.\nLos ejes en escala de NPV no "
             "empiezan en cero (marca ≈ en la base); los de dispersión sí.",
             fontsize=8.5, color=TINTA_2, va="top", linespacing=1.5)

    primero = None
    n_p = len(MOSTRAR)
    tope_p, piso_p2 = 0.875, 0.045
    alto_p = (tope_p - piso_p2) / n_p
    for i, (clave, nombre, _f, en_npv) in enumerate(MOSTRAR):
        y = tope_p - alto_p * (i + 1)
        ax = fig.add_axes([0.115, y + alto_p * 0.26, 0.845, alto_p * 0.70])
        if primero is None:
            primero = ax
        vals = grupo_de_barras(
            ax, ETIQUETAS,
            [(METODOS[c], COLOR[c], VALORES[clave][c]) for c in CLAVES])
        ax.set_xticklabels(ETIQUETAS, fontsize=9)
        ax.set_ylabel("NPV" if en_npv else "NPV (dispersión)", labelpad=6)
        if en_npv:
            fijar_eje(ax, vals)
        else:
            ax.set_ylim(0, max(vals) * 1.16)
        titulo_panel(ax, nombre,
                     (f"desviación entre las {corridas_grupo} {SUBUNIDAD}s"
                      if clave == "entre" else
                      (f"media de las {corridas_grupo} corridas de cada {UNIDAD}"
                       if corridas_grupo > 1 else f"sobre los {TRIALS} NPV del {UNIDAD}"))
                     + ("" if en_npv else " · eje desde cero"))
    manejadores, etiquetas = primero.get_legend_handles_labels()
    leg = fig.legend(manejadores, etiquetas, frameon=False, fontsize=8.5,
                     ncol=len(CLAVES), loc="lower left", bbox_to_anchor=(0.113, 0.897))
    for x in leg.get_texts():
        x.set_color(TINTA_2)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------- tiempo: tablas y paneles
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.962, "Tiempo de ejecución", fontsize=16, fontweight="bold", color=TINTA)
    fig.text(0.07, 0.941,
             f"Segundos de reloj de CADA evaluación de mineplan (columna wall_time_s). "
             f"El estadístico se saca por corrida sobre sus\n{TRIALS} evaluaciones y "
             f"después se promedia"
             + (f" entre las {corridas_grupo} corridas de cada {UNIDAD}." if corridas_grupo > 1 else "."),
             fontsize=8.5, color=TINTA_2, va="top", linespacing=1.5)

    tope_t, piso_t = 0.885, 0.07
    alto_t2 = (tope_t - piso_t) / len(TIEMPOS)
    notas_t = {
        "t_max":  "La evaluación más lenta de cada corrida.",
        "t_prom": f"Suma de los {TRIALS} tiempos dividida por {TRIALS}.",
        "t_min":  "La evaluación más rápida de cada corrida.",
    }
    for i, (clave, nombre, _f) in enumerate(TIEMPOS):
        y = tope_t - alto_t2 * (i + 1)
        ax = fig.add_axes([0.07, y + alto_t2 * 0.10, 0.86, alto_t2 * 0.84])
        tabla(ax,
              ["Método"] + ETIQUETAS,
              [[METODOS[c]] + [seg(v) for v in t_por_grupo[clave][c]] for c in CLAVES],
              [0.20] + [0.16] * len(grupos),
              f"{i+1} · {nombre} por evaluación, por {UNIDAD}",
              nota=notas_t[clave])

    pdf.savefig(fig); plt.close(fig)

    # Los paneles en su propia pagina: apretados debajo de las tablas, el
    # subtitulo de cada panel se montaba sobre su titulo.
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.962, "Tiempo de ejecución · gráficos", fontsize=16,
             fontweight="bold", color=TINTA)
    fig.text(0.07, 0.941,
             "Los mismos números de la página anterior. El tiempo es una magnitud "
             "desde cero, así que\naquí los ejes no se recortan.",
             fontsize=8.5, color=TINTA_2, va="top", linespacing=1.5)

    primero_t = None
    tope_t2, piso_t2 = 0.862, 0.055
    alto_p2 = (tope_t2 - piso_t2) / len(TIEMPOS)
    for i, (clave, nombre, _f) in enumerate(TIEMPOS):
        y = tope_t2 - alto_p2 * (i + 1)
        ax = fig.add_axes([0.115, y + alto_p2 * 0.24, 0.845, alto_p2 * 0.70])
        if primero_t is None:
            primero_t = ax
        vals = grupo_de_barras(
            ax, ETIQUETAS,
            [(METODOS[c], COLOR[c], t_por_grupo[clave][c]) for c in CLAVES])
        ax.set_xticklabels(ETIQUETAS, fontsize=8.5)
        eje_segundos(ax)
        ax.set_ylabel("segundos", labelpad=6)
        # El tiempo es una magnitud desde cero: aqui no hace falta recortar.
        ax.set_ylim(0, max(vals) * 1.18)
        titulo_panel(ax, nombre, "segundos por evaluación · eje desde cero")
    man, etq = primero_t.get_legend_handles_labels()
    leg = fig.legend(man, etq, frameon=False, fontsize=8.5, ncol=len(CLAVES),
                     loc="lower left", bbox_to_anchor=(0.113, 0.886))
    for x in leg.get_texts():
        x.set_color(TINTA_2)
    pdf.savefig(fig); plt.close(fig)

    # --------------------- una pagina por grupo: el detalle, semilla a semilla
    # Las paginas anteriores promedian las corridas de cada grupo. Aqui no se
    # promedia nada: cada barra es UNA corrida (escenario, semilla).
    if HAY_REPETICIONES:
        for gi, g in enumerate(grupos):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.967, f"Detalle · {ETIQUETAS[gi]}", fontsize=16,
                     fontweight="bold", color=TINTA)
            fig.text(0.07, 0.949,
                     f"Las {len(miembros[g])} {SUBUNIDAD}s de esta {UNIDAD}, una por una. "
                     "Cada barra es una corrida completa de\n"
                     f"{TRIALS} trials: aquí no se promedia nada entre {SUBUNIDAD}s.",
                     fontsize=8.5, color=TINTA_2, va="top", linespacing=1.5)

            etq_sub = [str(partes(n)[2]) for n in miembros[g]]
            primero_g = None
            n_p = len(ESTADISTICOS)
            tope_g, piso_g = 0.875, 0.055
            alto_g = (tope_g - piso_g) / n_p
            for i, (clave, nombre, _f, en_npv) in enumerate(ESTADISTICOS):
                y = tope_g - alto_g * (i + 1)
                ax = fig.add_axes([0.115, y + alto_g * 0.26, 0.845, alto_g * 0.70])
                if primero_g is None:
                    primero_g = ax
                vals = grupo_de_barras(
                    ax, etq_sub,
                    [(METODOS[c], COLOR[c], [por_corrida[clave][c][n] for n in miembros[g]])
                     for c in CLAVES], ancho=0.2)
                ax.set_xticklabels(etq_sub, fontsize=8.5)
                ax.set_ylabel("NPV" if en_npv else "NPV (disp.)", labelpad=6)
                if en_npv:
                    fijar_eje(ax, vals)
                else:
                    ax.set_ylim(0, max(vals) * 1.16)
                ax.set_xlabel(f"{SUBUNIDAD}", labelpad=4, fontsize=8)
                titulo_panel(ax, nombre,
                             f"una barra por {SUBUNIDAD}"
                             + ("" if en_npv else " · eje desde cero"))
            man, etq = primero_g.get_legend_handles_labels()
            leg = fig.legend(man, etq, frameon=False, fontsize=8.5, ncol=len(CLAVES),
                             loc="lower left", bbox_to_anchor=(0.113, 0.897))
            for x in leg.get_texts():
                x.set_color(TINTA_2)
            pdf.savefig(fig); plt.close(fig)

        # Tabla del detalle completo: una fila por metodo y grupo, una columna
        # por subunidad. Es el mismo contenido de tabla_por_intento.csv.
        for clave, nombre, _f, _e in ESTADISTICOS:
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.05, 0.955, f"{nombre}: {UNIDAD} × {SUBUNIDAD}", fontsize=16,
                     fontweight="bold", color=TINTA)
            fig.text(0.05, 0.930,
                     f"Sin promediar: el valor de cada una de las {len(carpetas)} corridas.",
                     fontsize=9, color=TINTA_2)
            etq_sub = [str(partes(n)[2]) for n in miembros[grupos[0]]]
            filas = []
            for gi, g in enumerate(grupos):
                for c in CLAVES:
                    filas.append([f"{ETIQUETAS[gi]} · {METODOS[c]}"]
                                 + [mil(por_corrida[clave][c][n]) for n in miembros[g]])
            ax = fig.add_axes([0.05, 0.05, 0.92, 0.84])
            tabla(ax, [f"{UNIDAD.capitalize()} · método"] + etq_sub, filas,
                  [0.19] + [0.081] * len(etq_sub),
                  "", nota=None)
            pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------- pagina 3: los cuatro juntos
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.952, "Gráficos juntos", fontsize=16, fontweight="bold", color=TINTA)
    fig.text(0.05, 0.928,
             f"Cada estadístico se calcula por corrida y se promedia sobre las "
             f"{len(carpetas)} corridas. Máximo, promedio y mínimo comparten unidad y van "
             "en un eje;\nla desviación va aparte porque su escala es otra. El color "
             "sigue siendo el método."
             + ("  OJO: cada escenario es un problema distinto y su NPV vive en otro nivel, "
                "así que este agregado\nmezcel escenarios. La comparación válida entre "
                "métodos es la de la página anterior, escenario por escenario."
                if POR_ESCENA else ""),
             fontsize=9, color=TINTA_2, va="top", linespacing=1.5)

    ax = fig.add_axes([0.075, 0.325, 0.60, 0.425])
    vals = grupo_de_barras(
        ax, [n for _k, n, _f, _e in EN_NPV],
        [(METODOS[c], COLOR[c], [global_[k][c] for k, _n, _f, _e in EN_NPV])
         for c in CLAVES], ancho=0.19)
    # media de los por-corrida, no el extremo de todo junto: el maximo de 1000
    # evaluaciones satura en el optimo global y no distingue metodos.
    ax.set_xticklabels([n for _k, n, _f, _e in EN_NPV], fontsize=11)
    ax.set_ylabel("NPV", labelpad=6)
    fijar_eje(ax, vals, holgura=0.10)
    titulo_panel(ax, "Máximo, promedio y mínimo", "mismo eje: comparten unidad")
    leyenda_metodos(ax, loc="lower left", bbox_to_anchor=(0, -0.155))

    ax = fig.add_axes([0.755, 0.325, 0.215, 0.425])
    # Una barra por metodo, cada una con SU color: el color sigue identificando
    # al metodo, no al valor.
    for i, c in enumerate(CLAVES):
        ax.bar([i], [global_["desv"][c]], width=0.56, color=COLOR[c],
               edgecolor="none", zorder=3)
    ax.set_xticks(range(len(CLAVES))); ax.set_xticklabels(NOMBRES, fontsize=9)
    ax.yaxis.grid(True, color=REJILLA, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(length=0); eje_miles(ax)
    ax.set_ylabel("NPV (dispersión)", labelpad=6)
    ax.set_ylim(0, max(global_["desv"].values()) * 1.20)
    titulo_panel(ax, "Desviación estándar", "otra escala · eje desde cero")
    for i, c in enumerate(CLAVES):
        ax.text(i, global_["desv"][c] * 1.02, mil(global_["desv"][c]), ha="center",
                va="bottom", fontsize=7.5, color=TINTA)

    ax = fig.add_axes([0.075, 0.055, 0.895, 0.20])
    tabla(ax,
          ["Método", "Máximo", "Promedio", "Mínimo", "Desv. est.",
           f"Entre {SUBUNIDAD}s", f"Entre {UNIDAD}s", "Ganadas"],
          [[METODOS[c]]
           + [mil(global_[k][c]) for k, _n, _f, _e in ESTADISTICOS]
           + [mil(global_["entre"][c]), mil(entre_grupos[c]),
              f"{victorias[c]} de {len(grupos)}"] for c in CLAVES],
          [0.14, 0.14, 0.14, 0.14, 0.12, 0.12, 0.11, 0.09],
          "Los mismos números, en tabla",
          nota=f"Tiempo por evaluación — "
               + " · ".join(f"{METODOS[c]}: {seg(t_global['t_prom'][c])} de media, "
                            f"{seg(t_total[c], 0)} la corrida entera" for c in CLAVES)
               + f"\nTodo promediado sobre las {len(carpetas)} corridas. «Desv. est.»: dispersión "
               f"dentro de una corrida (cuánto explora). «Entre {SUBUNIDAD}s»:\ncuánto cambia el "
               f"máximo al cambiar sólo la {SUBUNIDAD} (reproducibilidad). «Entre {UNIDAD}s»: "
               f"desviación de los promedios de {UNIDAD}.\n«Ganadas»: en cuántas {UNIDAD}s tuvo "
               "el mejor promedio — la comparación que no mezcla niveles de NPV.")
    pdf.savefig(fig); plt.close(fig)

    d = pdf.infodict()
    d["Title"] = "Optimizadores bayesianos"
    d["Subject"] = (f"{len(METODOS)} metodos x {len(grupos)} intentos x {TRIALS} trials, "
                    f"{ESCENARIOS} escenario")

# --------------------------------------------------------------- CSV
# Numeros CRUDOS, con punto decimal y sin separador de miles: asi la planilla
# los lee como numeros en cualquier configuracion regional.
with (SALIDA / "tabla_por_intento.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "corrida", "carpeta", "grupo", "trials",
                "maximo", "promedio", "minimo", "desv_estandar", "suma_npv",
                "t_max_s", "t_prom_s", "t_min_s", "t_total_s"])
    for c in CLAVES:
        for i, s in enumerate(carpetas, 1):
            v, tt = datos[c][s]["npv"], datos[c][s]["t"]
            w.writerow([METODOS[c], i, s, partes(s)[1], len(v),
                        f"{max(v):.6f}", f"{sum(v)/len(v):.6f}", f"{min(v):.6f}",
                        f"{st.stdev(v):.6f}", f"{sum(v):.6f}",
                        f"{max(tt):.3f}", f"{sum(tt)/len(tt):.3f}", f"{min(tt):.3f}",
                        f"{sum(tt):.3f}"])

with (SALIDA / "tabla_global.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "n_corridas", "maximo_medio", "promedio", "minimo_medio",
                "desv_dentro_corrida", f"desv_entre_{SUBUNIDAD}s", "desv_entre_grupos",
                "grupos_ganados", "t_max_s", "t_prom_s", "t_min_s", "t_total_corrida_s"])
    for c in CLAVES:
        w.writerow([METODOS[c], len(carpetas)]
                   + [f"{global_[k][c]:.6f}" for k, _n, _f, _e in ESTADISTICOS]
                   + [f"{global_['entre'][c]:.6f}", f"{entre_grupos[c]:.6f}", victorias[c]]
                   + [f"{t_global[k][c]:.3f}" for k, _n, _f in TIEMPOS]
                   + [f"{t_total[c]:.3f}"])

with (SALIDA / "tabla_mejor_plan.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metodo", "corrida", "carpeta", "mejor_npv", "secuencia_del_mejor"])
    for c in CLAVES:
        for i, s in enumerate(carpetas, 1):
            ids, v = plan_del_mejor[(c, s)]
            w.writerow([METODOS[c], i, s, f"{v:.6f}", ids])

print(f"PDF  -> {pdf_path}")
for f in sorted(SALIDA.glob("*.csv")):
    print(f"CSV  -> {f}")
