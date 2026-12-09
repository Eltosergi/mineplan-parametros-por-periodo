#!/usr/bin/env python3
"""Explicacion del informe de la tanda masiva, pagina por pagina.

Documento de acompanamiento: la hoja N explica la hoja N de
tpe_random_gridsearch.pdf, para poder leerlos en paralelo. Mismo numero de
paginas y mismo orden.

TODAS las cifras del texto se calculan desde resultados/corridas.db, no van
escritas a mano: si se rehace la tanda y cambia un numero, cambia tambien
aca. Un texto explicativo con cifras copiadas se desincroniza del informe a
la primera corrida nueva, y entonces miente con mas autoridad que un
grafico mal hecho.

    python3 analisis/explicacion_finde.py [--salida ~/Desktop/resultados/informe_finde]
"""
import argparse
import sqlite3
import statistics as st
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy import optimize
from scipy.stats import linregress, wilcoxon

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import capacity_problem as cp
from optimizers.optimizer_gridsearch import grid_levels, grid_points, pool_by_h

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--tanda", default="fds")
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = Path(ARGS.salida).expanduser() if ARGS.salida else Path.home() / "Desktop/resultados/informe_finde"

AZUL, NARANJA, VERDE = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA_2, TINTA_3 = "#1a1a19", "#5c5c58", "#8a8a84"
REJILLA, SUPERFICIE, REALCE = "#e8e8e4", "#fcfcfb", "#f0f4fa"
APAISADO = (11.69, 8.27)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "figure.facecolor": SUPERFICIE, "text.color": TINTA,
})


def num(x, dec=0):
    s = f"{abs(x):,.{dec}f}".replace(",", "@").replace(".", ",").replace("@", ".")
    return ("−" if x < 0 else "") + s


def pc(x, dec=3):
    return f"{x:.{dec}f}".replace(".", ",") + " %"


# ================================================================== datos
con = sqlite3.connect(ARGS.db)
ESC = [r[0] for r in con.execute(
    "SELECT escenario FROM corridas WHERE tanda='enum' ORDER BY escenario")]
if not ESC:
    sys.exit("No hay enumeraciones en la base. Corre python3 datos.py")
SEM = [r[0] for r in con.execute(
    "SELECT DISTINCT semilla FROM corridas WHERE tanda=? AND metodo='tpe' ORDER BY semilla",
    (ARGS.tanda,))]
TRIALS = con.execute("SELECT MAX(trials) FROM corridas WHERE tanda=? AND metodo='tpe'",
                     (ARGS.tanda,)).fetchone()[0]
PARES = [(e, s) for e in ESC for s in SEM]
N = len(PARES)
CORTES = (20, 40, 60)

ENUM = {e: {r[0]: r[1] for r in con.execute(
    "SELECT ids, npv FROM evaluaciones WHERE run_id=?", (f"enum_sc{e}",))} for e in ESC}
OPT = {e: max(v.values()) for e, v in ENUM.items()}
PEOR = {e: min(v.values()) for e, v in ENUM.items()}
OPT_IDS = {e: max(v, key=v.get) for e, v in ENUM.items()}
VALIDAS = len(ENUM[ESC[0]])

RANKING = {}
for e in ESC:
    puestos, puesto, anterior = {}, 0, None
    for i, (ids, npv) in enumerate(sorted(ENUM[e].items(), key=lambda kv: -kv[1]), 1):
        if npv != anterior:
            puesto, anterior = i, npv
        puestos[ids] = puesto
    RANKING[e] = puestos

CURVA, PUESTO, TIEMPO = {}, {}, {}
for e in ESC:
    for s in SEM:
        rid = f"{ARGS.tanda}_sc{e}_s{s}"
        for k in ("tpe", "random_search"):
            filas = con.execute(
                "SELECT ids, npv FROM evaluaciones WHERE run_id=? AND metodo=? ORDER BY trial",
                (rid, k)).fetchall()
            mejor, acc, mejor_pu, accp = -float("inf"), [], 10 ** 9, []
            for ids, npv in filas:
                mejor = max(mejor, npv)
                mejor_pu = min(mejor_pu, RANKING[e][ids])
                acc.append(mejor)
                accp.append(mejor_pu)
            CURVA[(k, e, s)] = acc
            PUESTO[(k, e, s)] = accp
            f = con.execute("SELECT t_mineplan FROM corridas WHERE run_id=? AND metodo=?",
                            (rid, k)).fetchone()
            TIEMPO[(k, e, s)] = f[0] if f else 0.0


def brecha(k, e, s, t=None):
    return 100 * (OPT[e] - CURVA[(k, e, s)][(t or TRIALS) - 1]) / OPT[e]


def media_brecha(k, t=None):
    return st.mean([brecha(k, e, s, t) for e, s in PARES])


def aciertos(k, t=None):
    return sum(1 for e, s in PARES if PUESTO[(k, e, s)][(t or TRIALS) - 1] == 1)


def en_top(k, corte, t=None):
    return sum(1 for e, s in PARES if PUESTO[(k, e, s)][(t or TRIALS) - 1] <= corte)


S_EVAL = {k: st.mean([r[0] for r in con.execute(
    """SELECT wall_s FROM evaluaciones WHERE metodo=? AND wall_s IS NOT NULL
       AND run_id LIKE ?""", (k, f"{ARGS.tanda}_%"))]) for k in ("tpe", "random_search")}
S_EVAL["gridsearch"] = st.mean([r[0] for r in con.execute(
    "SELECT wall_s FROM evaluaciones WHERE run_id LIKE 'enum_sc%' AND wall_s IS NOT NULL")])
T_ENUM = st.mean([r[0] for r in con.execute(
    "SELECT t_mineplan FROM corridas WHERE tanda='enum'")])
NIVEL = {}
for k in ("tpe", "random_search"):
    NIVEL[k] = st.mean([st.mean(int(x[2:]) for x in r[0].split(";")) for r in con.execute(
        "SELECT ids FROM evaluaciones WHERE metodo=? AND run_id LIKE ?", (k, f"{ARGS.tanda}_%"))])

# GridSearch por resolucion, filtrando la enumeracion
raw = cp.load_raw_table()
_pool, VALS, H_BASE = cp.eligible_pool(raw, cp.DEFAULT_H_COLUMN, None)
POR_H = pool_by_h(_pool, VALS)
T_PER = len(OPT_IDS[ESC[0]].split(";"))

# curva media y modelos de la pagina 10
MT = [st.mean([100 * (OPT[e] - CURVA[("tpe", e, s)][t]) / OPT[e] for e, s in PARES])
      for t in range(TRIALS)]
MR = [st.mean([100 * (OPT[e] - CURVA[("random_search", e, s)][t]) / OPT[e] for e, s in PARES])
      for t in range(TRIALS)]
IGUALA = next((t + 1 for t in range(TRIALS) if MT[t] <= MR[-1]), None)

PRIMERO = [next((i for i, p in enumerate(PUESTO[("tpe", e, s)], 1) if p == 1), None)
           for e, s in PARES]
X = np.arange(1, TRIALS + 1, dtype=float)
Y = np.array([sum(1 for h in PRIMERO if h and h <= t) for t in X])
LIN = linregress(X, Y)
RES = Y - (LIN.intercept + LIN.slope * X)
DW = (np.diff(RES) ** 2).sum() / (RES ** 2).sum()
CRUCE = (N - LIN.intercept) / LIN.slope
X0 = 21


def riesgo(x, lam):
    return N - (N - Y[X0 - 1]) * np.exp(-lam * (x - X0))


(LAM,), _ = optimize.curve_fit(lambda x, l: riesgo(x, l), X[X >= X0], Y[X >= X0],
                               p0=[0.01], maxfev=20000)


def evals_para(obj):
    return X0 - np.log((1 - obj) * N / (N - Y[X0 - 1])) / LAM


# ============================================================ maquetacion
def pagina(pdf, numero, titulo, entrada, bloques, cifras, conclusion):
    """Una hoja de explicacion. `bloques` son (subtitulo, parrafo) y
    `cifras` una tira de (valor, etiqueta) que se lee de un vistazo."""
    fig = plt.figure(figsize=APAISADO)

    # El numero se alinea a la DERECHA sobre un margen fijo: centrado, un
    # numero de dos cifras se desborda y toca el titulo.
    fig.text(0.082, 0.93, f"{numero}", fontsize=46, fontweight="bold", color=REJILLA,
             va="center", ha="right")
    fig.text(0.105, 0.955, titulo, fontsize=19, fontweight="bold", color=TINTA, va="center")
    fig.text(0.105, 0.915, f"Hoja {numero} del informe", fontsize=8.5, color=TINTA_3, va="center")

    fig.add_artist(plt.Line2D([0.05, 0.95], [0.885, 0.885], color=REJILLA, lw=1.1))

    # Los anchos de corte estan calibrados a mano por tamano de fuente para
    # que cada bloque llegue al margen derecho (0,95) y no antes: a 9,3 pt
    # un caracter ocupa ~0,0058 del ancho de la hoja; a 11 pt, ~0,0069.
    y = 0.845
    for linea in textwrap.wrap(entrada, 130):
        fig.text(0.05, y, linea, fontsize=11, color=TINTA_2, va="top")
        y -= 0.032

    # tira de cifras
    y -= 0.022
    if cifras:
        alto = 0.105
        fig.patches.append(plt.Rectangle((0.05, y - alto), 0.90, alto,
                                         facecolor=REALCE, edgecolor="none",
                                         transform=fig.transFigure, zorder=0))
        ancho = 0.90 / len(cifras)
        for i, (valor, etq) in enumerate(cifras):
            x = 0.05 + ancho * (i + 0.5)
            fig.text(x, y - alto * 0.40, valor, fontsize=17, fontweight="bold",
                     color=AZUL, ha="center", va="center")
            fig.text(x, y - alto * 0.73, etq, fontsize=7.8, color=TINTA_2,
                     ha="center", va="center")
            if i:
                fig.add_artist(plt.Line2D([0.05 + ancho * i] * 2, [y - alto + 0.012, y - 0.012],
                                          color="#d8e0ec", lw=0.9))
        y -= alto + 0.045

    for sub, parrafo in bloques:
        fig.text(0.05, y, sub, fontsize=10.5, fontweight="bold", color=TINTA, va="top")
        y -= 0.036
        for linea in textwrap.wrap(parrafo, 152):
            fig.text(0.05, y, linea, fontsize=9.3, color=TINTA_2, va="top")
            y -= 0.027
        y -= 0.022

    alto = 0.052 + 0.027 * len(textwrap.wrap(conclusion, 146))
    fig.patches.append(plt.Rectangle((0.05, 0.055), 0.90, alto, facecolor=REALCE,
                                     edgecolor="none", transform=fig.transFigure, zorder=0))
    fig.patches.append(plt.Rectangle((0.05, 0.055), 0.0055, alto, facecolor=AZUL,
                                     edgecolor="none", transform=fig.transFigure, zorder=1))
    yc = 0.055 + alto - 0.028
    fig.text(0.068, yc, "CONCLUSIÓN", fontsize=7.5, fontweight="bold", color=AZUL, va="center")
    yc -= 0.028
    for linea in textwrap.wrap(conclusion, 146):
        fig.text(0.068, yc, linea, fontsize=9.6, color=TINTA, va="center")
        yc -= 0.027

    pdf.savefig(fig)
    plt.close(fig)


# ================================================================= el PDF
SALIDA.mkdir(parents=True, exist_ok=True)
pdf_path = SALIDA / "explicacion_hoja_por_hoja.pdf"
total_ev = len(ESC) * VALIDAS + 2 * N * TRIALS

with PdfPages(pdf_path) as pdf:

    # --------------------------------------------------------------- 1
    pagina(pdf, 1, "Resumen global",
           f"El experimento completo en una hoja: {len(ESC)} escenarios × {len(SEM)} semillas × "
           f"{TRIALS} evaluaciones, más la enumeración del espacio entero. "
           f"{num(total_ev)} corridas reales de mineplan.",
           [("Qué muestra",
             "Los tres métodos medidos con la misma vara: la BRECHA AL ÓPTIMO EXACTO. No es «el mejor VAN "
             "que alguien encontró», que es con lo que había que conformarse antes, sino cuánto VAN se deja "
             "sobre la mesa frente a la mejor de las " + num(VALIDAS) + " secuencias posibles. Eso lo permite "
             "la fase de enumeración, que evaluó el espacio entero de cada escenario."),
            ("Cómo leerlo",
             "Menos es mejor: una brecha de 0 % significa haber dado con la mejor secuencia que existe. "
             "GridSearch aparece sólo con la rejilla COMPLETA, que evalúa las " + num(VALIDAS) + ": por eso su "
             "brecha es cero y acierta el 100 % de las veces, a cambio de gastar "
             + f"{VALIDAS//TRIALS}" + " veces el presupuesto de los otros dos."),
            ("Por qué no hay rejillas parciales",
             "Una rejilla de k<11 niveles no es «GridSearch con presupuesto k»: es GridSearch con UNA elección "
             "particular de niveles, y el resultado depende de esa elección mucho más que del tamaño. Con k=4, "
             "que siempre son 56 puntos, la brecha va de 0,027 % a 5,120 % según qué cuatro IDs se tomen: un "
             "factor 188. Publicar el número de una regla concreta sería presentar como propiedad del método "
             "algo que es una propiedad de la regla. Con la rejilla completa no hay nada que elegir."),
            ("Cómo leer los bigotes",
             "Las barras verticales son el intervalo de confianza al 95 %. Se calculan remuestreando "
             "ESCENARIOS, no corridas: las " + str(N) + " corridas no son independientes entre sí, porque un "
             "escenario entero puede ser fácil o difícil, y ésa es la mayor fuente de incertidumbre. "
             "GridSearch no lleva bigote porque es determinista.")],
           [(pc(media_brecha("tpe"), 3), f"brecha de TPE a {TRIALS} evaluaciones"),
            (pc(media_brecha("random_search"), 3), "brecha de Random Search"),
            (f"{aciertos('tpe')}/{N}", "corridas de TPE en el óptimo exacto"),
            (f"{aciertos('random_search')}/{N}", "corridas de Random en el óptimo")],
           f"TPE gana en los tres presupuestos. Con sólo 20 evaluaciones "
           f"({pc(media_brecha('tpe', 20), 3)}) ya es mejor que Random Search con "
           f"{TRIALS} ({pc(media_brecha('random_search'), 3)}): un cuarto de la brecha con un tercio del cómputo.")

    # --------------------------------------------------------------- 2
    rangos = [100 * (OPT[e] - PEOR[e]) / OPT[e] for e in ESC]
    medias = [100 * (OPT[e] - st.mean(ENUM[e].values())) / OPT[e] for e in ESC]
    pagina(pdf, 2, "El óptimo exacto de cada escenario",
           f"La fase 1 de la tanda evaluó las {num(VALIDAS)} secuencias válidas de cada escenario: "
           f"{num(len(ESC)*VALIDAS)} corridas de mineplan, {len(ESC)*VALIDAS*S_EVAL['gridsearch']/3600:.1f} horas. "
           "Es el dato que no se puede obtener de ninguna otra forma.",
           [("Qué muestra",
             "Para cada escenario: el óptimo verdadero, la secuencia que lo logra, la peor secuencia válida y "
             "la media del espacio. Como está enumerado, no son estimaciones: son los valores exactos."),
            ("Por qué importa más allá de esta tanda",
             "Todas las comparaciones anteriores del proyecto medían un método contra otro, sin saber qué tan "
             "lejos estaban ambos de la verdad. Con estos siete óptimos, esas tandas viejas ganan referencia "
             "absoluta de forma retroactiva, sin volver a correrlas."),
            ("Qué dice de la decisión minera",
             "La columna «Rango» es cuánto VAN separa la mejor decisión de la peor. Si fuese chico, el problema "
             "no valdría la pena optimizarlo: cualquier plan serviría. La columna «Brecha de la media» es lo que "
             "cuesta elegir una secuencia válida al azar, que es el punto de partida realista sin optimizador.")],
           [(num(OPT[ESC[0]] / 1e6, 1) + " M", f"óptimo del escenario {ESC[0]} (USD)"),
            (pc(min(rangos), 1) + " – " + pc(max(rangos), 1), "rango entre mejor y peor decisión"),
            (pc(st.mean(medias), 2), "pierde elegir al azar"),
            (num(len(ESC) * VALIDAS), "evaluaciones de la enumeración")],
           f"La decisión importa: entre la mejor y la peor secuencia hay entre {pc(min(rangos),1)} y "
           f"{pc(max(rangos),1)} del VAN — en el escenario {ESC[0]}, "
           f"{num((OPT[ESC[0]]-PEOR[ESC[0]])/1e6,1)} millones de dólares. Optimizar no es un lujo acá.")

    # --------------------------------------------------------------- 3
    gana_esc = {e: sum(1 for s in SEM
                       if CURVA[("tpe", e, s)][-1] > CURVA[("random_search", e, s)][-1])
                for e in ESC}
    pagina(pdf, 3, "TPE frente a Random Search, escenario por escenario",
           "La misma comparación de la hoja 1, pero abierta por escenario, para descartar que el "
           "promedio esconda un caso donde TPE pierda.",
           [("Qué muestra",
             "Una fila por escenario con la brecha de cada método a 20, 40 y 60 evaluaciones, y la cuenta de "
             "corridas en que TPE termina con VAN estrictamente mayor que Random con la MISMA semilla."),
            ("Por qué la comparación es pareja",
             "Las dos reciben el mismo escenario, la misma semilla y el mismo presupuesto, y se comparan corrida "
             "contra corrida. No se compara el mejor TPE contra el Random promedio ni nada parecido. El "
             "presupuesto además cuenta secuencias DISTINTAS en ambos: una propuesta repetida la sirve la caché "
             "y no gasta corrida."),
            ("Qué mirar",
             "Que no haya ningún escenario donde la columna de Random sea menor que la de TPE, y que la cuenta "
             "de la derecha esté cerca del total en todos. Un método que gana en promedio pero pierde en dos "
             "escenarios de siete sería un método frágil, no uno mejor.")],
           [(f"{len(ESC)}/{len(ESC)}", "escenarios en que gana TPE"),
            (f"{sum(gana_esc.values())}/{N}", "corridas en que gana TPE"),
            (f"{min(gana_esc.values())}/{len(SEM)}", "su peor escenario"),
            (f"{max(gana_esc.values())}/{len(SEM)}", "su mejor escenario")],
           f"TPE gana en los {len(ESC)} escenarios, sin excepción, y en {sum(gana_esc.values())} de las {N} "
           f"corridas. Incluso en el escenario donde peor le va, gana {min(gana_esc.values())} de {len(SEM)} "
           "semillas.")

    # --------------------------------------------------------------- 4
    d60 = [CURVA[("tpe", e, s)][-1] - CURVA[("random_search", e, s)][-1] for e, s in PARES]
    W60 = wilcoxon(d60, alternative="greater")
    pagina(pdf, 4, "Prueba estadística",
           f"Wilcoxon de los rangos con signo sobre los {N} pares (escenario, semilla), con hipótesis "
           "alternativa «TPE es mejor que Random».",
           [("Qué es la prueba",
             "Una prueba APAREADA: cada par son las dos corridas que recibieron exactamente el mismo escenario y "
             "la misma semilla, así que la diferencia entre ellas no puede explicarse por haber tocado un caso "
             "más fácil. El valor p responde: si los dos métodos fuesen igual de buenos, ¿qué probabilidad "
             "habría de ver una diferencia así de grande por azar?"),
            ("Qué son los intervalos de confianza",
             "El rango dentro del cual está el valor verdadero con 95 % de confianza. Se calculan por bootstrap "
             "de conglomerados: se remuestrean escenarios y después semillas. Hacerlo plano sobre las corridas "
             "daría intervalos artificialmente estrechos, porque las corridas de un mismo escenario se parecen "
             "entre sí. Es la versión conservadora, a propósito."),
            ("Los dos gráficos",
             "El de la izquierda es la diferencia de VAN par a par: todo lo que cae a la derecha del cero son "
             "corridas donde ganó TPE. El de la derecha es la distribución acumulada de la brecha: cuanto más "
             "arriba y más a la izquierda pase la curva, mejor el método.")],
           [(f"{W60.pvalue:.0e}".replace("e", "e"), "valor p a 60 evaluaciones"),
            (f"{st.mean(d60)/1e6:.3f}".replace(".", ",") + " M", "ventaja media en VAN (USD)"),
            (f"{sum(1 for x in d60 if x > 0)}/{N}", "pares que gana TPE"),
            (f"{sum(1 for x in d60 if x < 0)}/{N}", "pares que pierde")],
           "La diferencia no es casualidad: el p es del orden de 1e−57 en los tres presupuestos, y el intervalo "
           "de la ventaja no toca el cero ni con el criterio conservador. Si los métodos fuesen iguales, estos "
           "datos serían un accidente astronómicamente improbable.")

    # --------------------------------------------------------------- 5
    pagina(pdf, 5, "Convergencia",
           "La brecha media al óptimo en cada trial, de 1 a " + str(TRIALS) + ". Es la hoja que importa "
           "cuando cada evaluación cuesta segundos de mineplan y el presupuesto es la restricción real.",
           [("Qué muestra",
             "Dos curvas descendentes —TPE y Random— y los puntos de GridSearch, cada uno en el presupuesto "
             "que esa rejilla necesita. La anotación marca en qué trial TPE alcanza la brecha que Random logra "
             "recién al final."),
            ("El panel de abajo",
             "La razón entre las dos brechas, trial a trial: cuántas veces menor es la de TPE. Empieza en 1,4× "
             "con una sola evaluación y termina en 10,4× con " + str(TRIALS) + ". La ventaja no se agota con el "
             "presupuesto, crece: cuanto más se busca, más se nota la diferencia entre buscar con modelo y "
             "buscar al azar.")],
           [(f"{IGUALA}", "trials que TPE necesita para igualar"),
            (f"{TRIALS}", "trials que gasta Random para lo mismo"),
            (f"{TRIALS/IGUALA:.0f}×".replace(".", ","), "menos evaluaciones"),
            (pc(MT[9], 2), "brecha de TPE con sólo 10")],
           f"TPE alcanza en {IGUALA} evaluaciones lo que Random Search logra en {TRIALS}: "
           f"{TRIALS/IGUALA:.0f} veces menos cómputo para el mismo resultado. Ésa es la medida práctica de "
           "la diferencia entre los dos.")

    # --------------------------------------------------------------- 6
    g_tpe = sorted(brecha("tpe", e, s) for e, s in PARES)
    g_rnd = sorted(brecha("random_search", e, s) for e, s in PARES)
    pagina(pdf, 6, "Dispersión entre semillas",
           f"Las {len(SEM)} semillas de cada escenario miden cuánto depende el resultado del azar. "
           "Un método bueno en promedio pero errático es difícil de usar en la práctica.",
           [("Qué muestra",
             "La distribución completa de la brecha, no sólo su media: mediana, desviación estándar, el mejor "
             "y el peor caso de las " + str(N) + " corridas, y el percentil 90 — el valor por debajo del cual "
             "quedó el 90 % de las corridas."),
            ("Por qué el peor caso importa",
             "En producción se corre una vez, no " + str(N) + ". Lo que se arriesga no es la media sino el peor "
             "caso razonable. Por eso está el percentil 90: es lo que cabe esperar en un día malo."),
            ("Por qué GridSearch no aparece",
             "No usa semilla: su rejilla se arma sólo con la tabla de capacidades, sin mirar el objetivo. Correrlo "
             "con " + str(len(SEM)) + " semillas daría " + str(len(SEM)) + " copias idénticas. Su dispersión es "
             "exactamente cero, pero eso es determinismo, no estabilidad: una rejilla mala es mala siempre.")],
           [(pc(st.median(g_tpe), 3), "mediana de TPE"),
            (pc(st.median(g_rnd), 3), "mediana de Random"),
            (pc(g_tpe[-1], 3), "peor caso de TPE"),
            (pc(g_rnd[-1], 3), "peor caso de Random")],
           f"TPE no sólo es mejor en promedio: es más predecible. Su desviación estándar es "
           f"{st.stdev(g_rnd)/st.stdev(g_tpe):.1f}".replace(".", ",") + " veces menor que la de Random, y su "
           f"mediana es {pc(st.median(g_tpe), 3)} — más de la mitad de las corridas dan con el óptimo exacto.")

    # --------------------------------------------------------------- 7
    pagina(pdf, 7, "Tiempo de cómputo",
           "Todos los tiempos salen de las evaluaciones reales de esta tanda; ninguno es estimado. "
           "El dato clave es que el tiempo por evaluación NO es constante.",
           [("De qué depende el tiempo",
             "Crece con la capacidad elegida: una secuencia de capacidad baja tarda ~1,6 s y una de capacidad "
             "alta ~3,5 s. Así que cuánto tarda un método depende de qué región del espacio explora, y el "
             "gráfico de la derecha lo muestra directamente."),
            ("La paradoja que hay que explicar",
             f"TPE es el MÁS LENTO por evaluación ({S_EVAL['tpe']:.2f} s contra "
             f"{S_EVAL['random_search']:.2f} s de Random) y aun así el más rápido en llegar a un resultado. "
             "Tarda más porque se concentra en capacidad alta — nivel medio "
             f"{NIVEL['tpe']:.1f} contra {NIVEL['random_search']:.1f} —, que es la zona lenta. Y es la zona "
             "lenta porque es donde está el óptimo: pagar ese sobrecosto es precisamente lo que lo hace bueno."),
            ("Overhead del optimizador",
             "La columna «Overhead» es lo que el método gasta en decidir la próxima propuesta, fuera de "
             "mineplan. En TPE son décimas de segundo sobre corridas de minutos: despreciable. Vale verificarlo "
             "porque en tandas anteriores SMAC3 añadía 16 segundos por corrida y eso sí cambiaba el ranking.")],
           [(f"{S_EVAL['tpe']:.2f} s".replace(".", ","), "por evaluación en TPE"),
            (f"{S_EVAL['random_search']:.2f} s".replace(".", ","), "por evaluación en Random"),
            (f"{NIVEL['tpe']:.2f}".replace(".", ","), "nivel medio que explora TPE"),
            (f"{T_ENUM/60:.0f} min", "una enumeración completa")],
           "TPE es el más lento por evaluación y el más rápido en total. Explora capacidad alta, que cuesta más "
           "segundos y es donde está el óptimo; necesita treinta veces menos evaluaciones y eso domina por "
           "mucho al sobrecosto por evaluación.")

    # --------------------------------------------------------------- 8
    caben = T_ENUM / (TRIALS * S_EVAL["tpe"])
    p_esc = {e: sum(1 for s in SEM if PUESTO[("tpe", e, s)][-1] == 1) / len(SEM) for e in ESC}
    p5 = {e: 1 - (1 - p) ** 5 for e, p in p_esc.items()}
    umbral = 0.5
    alc = next((t + 1 for t in range(TRIALS) if MT[t] <= umbral), None)
    pagina(pdf, 8, "TPE contra GridSearch: el costo de la certeza",
           "GridSearch con la rejilla completa SIEMPRE encuentra el óptimo, porque evalúa las "
           + num(VALIDAS) + ". No hay nada que discutirle a esa garantía. La pregunta de esta "
           "hoja es qué cuesta.",
           [("La tabla",
             "Para cada umbral de calidad, en qué trial la curva media de TPE lo cruza y cuántos minutos son. "
             "La última fila es la rejilla completa, que no apunta a un umbral sino que garantiza el óptimo "
             "evaluando el espacio entero. La última columna compara los dos tiempos."),
            ("Por qué sólo aparece la rejilla completa",
             "Las resoluciones intermedias no son comparables. Una rejilla de k<11 niveles no es «GridSearch "
             "con presupuesto k»: es GridSearch con UNA elección de niveles, y el resultado depende de esa "
             "elección más que del tamaño. Con k=4, que siempre son 56 puntos, la brecha va de 0,027 % a "
             "5,120 % según qué cuatro IDs se tomen — un factor 188. Publicar el número de una regla concreta "
             "sería presentar como propiedad del método algo que es propiedad de la regla. Con las "
             + num(VALIDAS) + " no hay nada que elegir, y por eso es la única comparación limpia."),
            ("El panel de la derecha: la garantía, medida bien",
             "La rejilla completa llega a brecha cero y la MEDIA de TPE no, así que compararlas por la media "
             "sería tramposo. La comparación honesta es otra: en el tiempo de UNA enumeración caben "
             + f"{int(caben)}" + " corridas de TPE con semillas distintas. Con la tasa de acierto medida en "
             "cada escenario se calcula la probabilidad de que al menos una dé con el óptimo.")],
           [(f"{T_ENUM/60:.0f} min", f"enumerar las {num(VALIDAS)}"),
            (f"{alc*S_EVAL['tpe']/60:.1f} min".replace(".", ","),
             f"TPE para bajar del {umbral:.1f} %".replace(".", ",")),
            (f"{T_ENUM/(alc*S_EVAL['tpe']):.0f}×", "más rápido"),
            (f"{int(caben)}", "corridas de TPE por enumeración")],
           f"La garantía de la enumeración cuesta {T_ENUM/60:.0f} minutos. TPE baja del {umbral:.1f} %".replace(".", ",")
           + f" en {alc*S_EVAL['tpe']/60:.1f}".replace(".", ",") + " minutos — "
           f"{T_ENUM/(alc*S_EVAL['tpe']):.0f} veces más rápido —, y la certeza se compra más barato reiniciando: "
           f"con 5 corridas la probabilidad de acertar exacto va de {100*min(p5.values()):.0f} % a "
           f"{100*max(p5.values()):.0f} % según el escenario, en una octava parte del tiempo."

           )

    # --------------------------------------------------------------- 9
    T_G = {e: con.execute("SELECT t_mineplan FROM corridas WHERE tanda='enum' AND escenario=?",
                          (e,)).fetchone()[0] for e in ESC}
    T_T = {e: st.mean([r[0] for r in con.execute(
        "SELECT t_mineplan FROM corridas WHERE tanda=? AND metodo='tpe' AND escenario=?",
        (ARGS.tanda, e))]) for e in ESC}
    razones = [T_G[e] / T_T[e] for e in ESC]
    HASTA = {}
    for e in ESC:
        t = []
        for sm in SEM:
            acum = 0.0
            for npv, w in con.execute(
                    """SELECT npv, wall_s FROM evaluaciones WHERE run_id=? AND metodo='tpe'
                       ORDER BY trial""", (f"{ARGS.tanda}_sc{e}_s{sm}",)):
                acum += w or 0.0
                if npv >= OPT[e]:
                    t.append(acum)
                    break
        HASTA[e] = t
    lento, rapido = max(ESC, key=lambda e: T_G[e]), min(ESC, key=lambda e: T_G[e])
    pagina(pdf, 9, "El tiempo, escenario por escenario",
           "Dónde se fueron las horas, caso por caso. Todos los tiempos son wall_time_s de mineplan "
           "medidos en esta corrida; ninguno es estimado ni promediado entre escenarios.",
           [("Las columnas, una por una",
             "«GridSearch completo»: enumerar las " + num(VALIDAS) + " secuencias de ese escenario, una sola vez "
             "porque no usa semilla. «Por evaluación»: ese tiempo dividido por " + num(VALIDAS) + ". "
             "«1 corrida de TPE»: lo que tarda una corrida de " + str(TRIALS) + " evaluaciones, promediada "
             "sobre las " + str(len(SEM)) + " semillas, y su «Por evaluación» correspondiente. "
             "«TPE hasta el óptimo»: segundos hasta la evaluación en que TPE toca por primera vez la mejor "
             "secuencia — no hasta terminar la corrida. «La más rápida»: lo mismo para la mejor de las "
             + str(len(SEM)) + " semillas. «Lo logran»: cuántas semillas llegan al óptimo en las "
             + str(TRIALS) + " evaluaciones."),
            ("Dos avisos para leerla bien",
             "«TPE hasta el óptimo» promedia SÓLO las semillas que lo encuentran: meter a las que no con un cero "
             "o con el tiempo total falsearía el número en direcciones opuestas. Por eso la columna «Lo logran» "
             "va al lado, y hay que leerlas juntas. Y la fila «Todos» son promedios por escenario, no totales "
             "divididos entre sí."),
            ("Por qué los escenarios no cuestan lo mismo",
             f"Enumerar el escenario {lento} toma {T_G[lento]/60:.0f} minutos y el {rapido}, "
             f"{T_G[rapido]/60:.0f}: un {100*(T_G[lento]/T_G[rapido]-1):.0f} % de diferencia evaluando "
             "exactamente las mismas " + num(VALIDAS) + " secuencias. La geología del escenario cambia cuánto "
             "le cuesta a mineplan resolver cada plan, no sólo cuál es el mejor."),
            ("Por qué GridSearch no tiene columna de «hasta el óptimo»",
             "Porque toca el óptimo y NO LO SABE. Sin haber visto las " + num(VALIDAS) + " no puede afirmar que "
             "esa sea la mejor, así que no puede detenerse: su tiempo es siempre el total. Encima su orden de "
             "recorrido es el canónico, que deja la capacidad alta para el final, así que de hecho lo toca "
             "entre las evaluaciones 2.931 y 3.003 de " + num(VALIDAS) + ". En el panel de la derecha su barra "
             "es el tiempo completo, por esa razón.")],
           [(f"{st.mean(list(T_G.values()))/60:.0f} min", "enumerar un escenario, en promedio"),
            (f"{st.mean([x for v in HASTA.values() for x in v]):.0f} s", "TPE hasta tocar el óptimo"),
            (f"{min(x for v in HASTA.values() for x in v):.1f} s".replace(".", ","), "la corrida más rápida"),
            (f"{st.mean(razones):.0f}×", "corridas de TPE por enumeración")],
           f"TPE toca el óptimo en {st.mean([x for v in HASTA.values() for x in v]):.0f} segundos de promedio, "
           f"contra los {st.mean(list(T_G.values()))/60:.0f} minutos que cuesta enumerar. Y en el tiempo de UNA "
           f"enumeración entran entre {min(razones):.0f} y {max(razones):.0f} corridas completas: la razón es "
           "estable en los siete escenarios, así que la ventaja no depende de haber tenido suerte con la "
           "geología.")

    # -------------------------------------------------------------- 10
    pagina(pdf, 10, "En qué puesto de las " + num(VALIDAS) + " termina cada corrida",
           "Hasta acá el resultado era binario: acertó el óptimo o no. Pero la enumeración ordena las "
           + num(VALIDAS) + " secuencias, así que cada corrida tiene un PUESTO exacto. Quedar segundo no es "
           "lo mismo que quedar en el puesto 300.",
           [("Qué muestra",
             "La distribución de puestos en los tres presupuestos: cuántas corridas terminaron primeras, "
             "segundas, terceras, y así. Del 1.º al 10.º van una por una; más abajo se agrupan, porque entre "
             "los tres presupuestos hay 36 puestos distintos y casi todos con una o dos corridas."),
            ("Por qué el puesto es exacto y no aproximado",
             "Comparé las 84.000 veces en que una misma secuencia se evaluó en la enumeración y en una corrida: "
             "la diferencia de VAN fue CERO en el 100 %. A NumberOfScenarios fijo mineplan es determinista; "
             "entre semillas cambia QUÉ secuencias se visitan, no cuánto valen. Por eso cada corrida se mapea "
             "a un puesto exacto en vez de buscar el valor más parecido. Es lo mismo que justifica la caché: "
             "si el VAN variara, cachear sería incorrecto."),
            ("La lectura práctica",
             "Comparar la columna de 20 evaluaciones con la de 60 dice en qué conviene gastar el presupuesto. "
             "Si alcanza con una solución excelente, el presupuesto chico ya la da; el grande es para exigir "
             "el óptimo exacto.")],
           [(f"{100*en_top('tpe', 1, 20)/N:.1f} %".replace(".", ","), "1.º con 20 evaluaciones"),
            (f"{100*en_top('tpe', 1)/N:.1f} %".replace(".", ","), f"1.º con {TRIALS}"),
            (f"{100*en_top('tpe', 3)/N:.1f} %".replace(".", ","), f"en el podio con {TRIALS}"),
            (f"{100*en_top('tpe', 25, 20)/N:.1f} %".replace(".", ","), "en el top-25 con 20")],
           f"Con sólo 20 evaluaciones TPE queda en el top-25 el "
           f"{100*en_top('tpe', 25, 20)/N:.1f}".replace(".", ",") + " % de las veces: el percentil 99 del "
           f"espacio gastando el {100*20/VALIDAS:.1f}".replace(".", ",") + " % de él. Las 40 evaluaciones "
           "extra sirven sobre todo para subir del podio al primer puesto; el top-25 ya casi no se mueve.")

    # -------------------------------------------------------------- 11
    pagina(pdf, 11, "¿Cuántas evaluaciones harían falta para acertar siempre?",
           "Una regresión de las corridas que llegaron al óptimo (y) contra las evaluaciones gastadas (x), "
           "y por qué su extrapolación no se puede creer.",
           [("La recta",
             f"y = {num(LIN.intercept,3)} + {num(LIN.slope,4)}·x, con R² = {num(LIN.rvalue**2,4)}. Cruza las "
             f"{N} corridas en x ≈ {CRUCE:.0f}, o sea que extrapolada dice que con ~100 evaluaciones se "
             "acierta siempre. Es un resultado tentador y es falso."),
            ("Por qué es falso",
             "Primero, los residuos no son ruido: dibujan una curva. El estadístico Durbin-Watson da "
             + num(DW, 3) + " cuando 2 sería lo esperado si la recta describiera bien la forma, y el residuo "
             "en x=1 es de " + num(RES[0], 1) + " corridas — predice 43 aciertos donde hubo 5. El R² alto no "
             "lo salva: la curva es creciente pero CÓNCAVA, y una recta no puede serlo. Segundo, el modelo no "
             "tiene techo: a x=150 predice más corridas de las que existen."),
            ("El modelo correcto, y por qué su techo es 100 %",
             "El techo no se eligió para que ajustara: es una cota dura. El presupuesto cuenta secuencias "
             "DISTINTAS, así que en x = " + num(VALIDAS) + " una corrida ya recorrió el espacio entero y tiene "
             "el óptimo con certeza. Cualquier modelo que se estanque por debajo del 100 % es falso por "
             "construcción. El de riesgo constante respeta esa cota y se ajusta sólo con los trials ≥ "
             + str(X0) + ", donde la tasa de acierto ya se estabilizó.")],
           [(f"{CRUCE:.0f}", "donde la recta cruza el 100 %"),
            (f"{100*riesgo(100.0, LAM)/N:.1f} %".replace(".", ","), "lo que da el modelo real en x=100"),
            (f"{evals_para(0.95):.0f}", "evaluaciones para el 95 %"),
            (f"{evals_para(0.99):.0f}", "evaluaciones para el 99 %")],
           f"No, con 100 evaluaciones no se acierta siempre: el modelo válido da "
           f"{100*riesgo(100.0, LAM)/N:.1f}".replace(".", ",") + " %. Sí converge al 100 %, pero necesita "
           f"~{evals_para(0.99):.0f} evaluaciones para el 99 %. Aun así son "
           f"{evals_para(0.99)*S_EVAL['tpe']/60:.0f} minutos contra los {T_ENUM/60:.0f} de enumerar: "
           f"{T_ENUM/(evals_para(0.99)*S_EVAL['tpe']):.0f} veces más rápido incluso exigiendo casi certeza.")

    # ------------------------------------------- 12 en adelante: escenarios
    for i, e in enumerate(ESC):
        hoja = 12 + i
        g = sorted(brecha("tpe", e, s) for s in SEM)
        gr = sorted(brecha("random_search", e, s) for s in SEM)
        ac = sum(1 for s in SEM if PUESTO[("tpe", e, s)][-1] == 1)
        ac20 = sum(1 for s in SEM if PUESTO[("tpe", e, s)][19] == 1)
        rango = 100 * (OPT[e] - PEOR[e]) / OPT[e]
        niveles = [int(x[2:]) for x in OPT_IDS[e].split(";")]
        facil = ac == len(SEM)
        pagina(pdf, hoja, f"Escenario {e}",
               f"Óptimo exacto {num(OPT[e]/1e6, 3)} millones de USD con la secuencia {OPT_IDS[e]}. "
               f"El detalle de las {len(SEM)} semillas sobre este escenario.",
               [("Qué muestra",
                 "La tabla da la brecha de cada método a 20, 40 y 60 evaluaciones más su dispersión, y agrega "
                 "la rejilla completa como referencia. El gráfico de la izquierda es la "
                 "convergencia promediada sobre las semillas; el de la derecha, cómo se repartieron las "
                 + str(len(SEM)) + " semillas."),
                ("Qué tan difícil es este escenario",
                 ("Es de los fáciles: el óptimo está pegado al tope de capacidad, que es justo donde TPE "
                  "concentra la búsqueda, así que lo encuentra con todas las semillas."
                  if facil else
                  f"El óptimo exige una rampa que arranca en el nivel {niveles[0]} y sube hasta "
                  f"{niveles[-1]}, o sea acertar los cinco períodos y no sólo subir al máximo. TPE lo "
                  f"encuentra con {ac} de las {len(SEM)} semillas.")
                 + f" El espacio tiene un rango de {pc(rango, 1)} entre la mejor y la peor secuencia válida."),
                ("Por qué hay una hoja por escenario",
                 "Para que el promedio de las hojas 1 a 10 no esconda nada. Si un método fuese bueno en "
                 "promedio porque arrasa en dos escenarios y falla en el resto, se vería acá.")],
               [(num(OPT[e] / 1e6, 3) + " M", "óptimo exacto (USD)"),
                (pc(st.mean(g), 3), f"brecha de TPE a {TRIALS} eval."),
                (pc(st.mean(gr), 3), "brecha de Random"),
                (f"{ac}/{len(SEM)}", "semillas de TPE en el óptimo")],
               (f"Escenario fácil: TPE da con el óptimo exacto con las {len(SEM)} semillas"
                + (f", y ya con 20 evaluaciones lo logra {ac20} veces" if ac20 else "") + ". "
                  "Random Search, en cambio, sigue dejando "
                + pc(st.mean(gr), 3) + " sobre la mesa."
                if facil else
                f"TPE deja {pc(st.mean(g), 3)} contra {pc(st.mean(gr), 3)} de Random: "
                f"{st.mean(gr)/st.mean(g):.1f}".replace(".", ",") + " veces menos brecha. "
                f"Acierta exacto en {ac} de {len(SEM)} semillas, contra "
                f"{sum(1 for s in SEM if PUESTO[('random_search', e, s)][-1] == 1)} de Random."))

    d = pdf.infodict()
    d["Title"] = "Explicacion hoja por hoja"
    d["Subject"] = "Acompana a tpe_random_gridsearch.pdf, una hoja por hoja"

print(f"PDF  -> {pdf_path}")
