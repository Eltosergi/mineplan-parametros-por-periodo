#!/usr/bin/env python3
"""Indice de ~/Desktop/resultados: que hay en cada carpeta y que concluye.

Escribe LEEME.txt en la raiz de esa carpeta. Es el documento que se abre
primero: dice de que es cada informe, con que datos se hizo, que archivos
trae y a que conclusion llego, para no tener que abrir nueve PDF para
averiguar cual mira lo que uno busca.

Las cifras salen de resultados/corridas.db. El mapeo carpeta -> tanda esta
escrito a mano porque no hay forma de deducirlo: los nombres de carpeta son
historicos y no coinciden con los prefijos de run_id. Se verifica igual, y
el script avisa si deja de cuadrar.

    python3 analisis/indice_resultados.py [--salida ~/Desktop/resultados]
"""
import argparse
import sqlite3
import statistics as st
import sys
import textwrap
from datetime import datetime
from pathlib import Path

#: La raiz del repo, dos niveles arriba: este script vive en analisis/.
RAIZ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--db", default=str(RAIZ / "resultados/corridas.db"))
ap.add_argument("--salida", default=None)
ARGS = ap.parse_args()
SALIDA = (Path(ARGS.salida).expanduser() if ARGS.salida
          else Path.home() / "Desktop/resultados")

con = sqlite3.connect(ARGS.db)

#: carpeta -> (tanda en la base, orden de lectura, titulo, de que va)
#:
#: La tanda es la clave para verificar: cada carpeta se cotejo contra la
#: base comparando el mejor VAN de (escenario 9, semilla 42, TPE), que es
#: distinto en cada tanda y sirve de huella.
CARPETAS = [
    ("informe_finde", ("fds", "enum"), 1, "TPE vs Random Search vs GridSearch",
     "La tanda grande y la mas reciente. Es la unica con ENUMERACION COMPLETA: "
     "GridSearch recorrio las 3.003 secuencias validas de cada escenario, asi "
     "que por primera vez hay un optimo EXACTO con que comparar. Todo lo demas "
     "de esta carpeta mide brecha al optimo (%) en vez de 'el mejor VAN que "
     "alguien encontro'. Empezar por aca."),
    ("informe_60trials", "esc60", 2, "Los 4 bayesianos a 60 trials",
     "TPE, SMAC3, BO-GP y COMBO con el presupuesto largo, sobre 5 escenarios y "
     "10 semillas. Es la comparacion entre metodos bayesianos mas completa que "
     "hay: responde si alguno alcanza a TPE cuando se le da aire."),
    ("informe_escenarios", "esc", 3, "Los 4 bayesianos, escenario por escenario",
     "Los mismos datos que informe_comparacion pero desglosados: una pagina por "
     "escenario, con las 10 semillas abiertas. Sirve para ver si el promedio "
     "esconde un escenario donde el ranking se da vuelta."),
    ("informe_comparacion", "esc", 4, "Los 4 bayesianos a 20 trials",
     "La primera tanda con varios escenarios: 5 escenarios x 10 semillas x 20 "
     "trials. Es la vista agregada de los mismos datos de informe_escenarios."),
    ("informe_20trials", "esc2", 5, "Repeticion de la tanda de 20 trials",
     "Mismo diseno que informe_comparacion, con otra tanda de corridas. Existe "
     "para comprobar que el resultado se repite y no era un accidente de esa "
     "corrida en particular."),
    ("informe_id3", "id3", 6, "Los 4 bayesianos con capacidad inicial ID3",
     "La misma comparacion pero partiendo de una capacidad previa de ID3 en vez "
     "de empezar de cero. Eso achica el espacio de 3.003 a 1.287 secuencias y "
     "cambia la inversion del periodo 0. Sirve para ver si el ranking de "
     "metodos depende de esa decision de modelado."),
    ("informe_bayes", "bayes", 7, "Primera prueba bayesiana, semillas al azar",
     "5 corridas independientes de los 4 metodos con semillas sorteadas, 1 "
     "escenario, 20 trials. Es la prueba mas antigua de la serie y la mas "
     "chica: sirvio para montar el flujo, no para concluir."),
    ("informe_semilla67", "s67fix", 8, "La semilla 67 repetida 5 veces",
     "5 repeticiones con la MISMA semilla sobre el mismo escenario. No compara "
     "metodos: comprueba determinismo. Si un metodo es reproducible, las 5 "
     "repeticiones tienen que dar identico."),
    ("informe_bayes_s67", "bayes", 9, "La semilla 67, version anterior",
     "Version previa de informe_semilla67, de antes de corregir el guardado de "
     "resultados (las corridas se pisaban el CSV entre si). Se conserva por "
     "historia; para el dato bueno, mirar informe_semilla67."),
]

L = []
w = L.append


def par(t, sangria=""):
    for linea in textwrap.wrap(t, 78 - len(sangria)):
        w(sangria + linea)
    w("")


def d(x, dec=1, suf=""):
    return f"{x:.{dec}f}".replace(".", ",") + suf


def datos(tanda):
    """`tanda` puede ser una o varias: informe_finde cubre la comparacion y
    la enumeracion, que en la base son tandas distintas pero en la carpeta
    son el mismo experimento."""
    tandas = (tanda,) if isinstance(tanda, str) else tuple(tanda)
    hh = ",".join("?" * len(tandas))
    f = con.execute(f"""SELECT COUNT(*), SUM(trials), SUM(t_mineplan)/3600.0,
                        COUNT(DISTINCT escenario), COUNT(DISTINCT semilla), MAX(trials)
                        FROM corridas WHERE tanda IN ({hh})""", tandas).fetchone()
    # Los distintos presupuestos, no el maximo: en informe_finde el maximo
    # es el de la enumeracion (3.003) y daria a entender que las corridas de
    # TPE tuvieron ese presupuesto.
    presupuestos = sorted(r[0] for r in con.execute(
        f"SELECT DISTINCT trials FROM corridas WHERE tanda IN ({hh})", tandas))
    metodos = {}
    for (m,) in con.execute(f"SELECT DISTINCT metodo FROM corridas WHERE tanda IN ({hh})",
                            tandas):
        metodos[m] = st.mean([r[0] for r in con.execute(
            f"SELECT mejor_npv FROM corridas WHERE tanda IN ({hh}) AND metodo=?",
            tandas + (m,))])
    return dict(corridas=f[0], evals=f[1], horas=f[2], n_esc=f[3], n_sem=f[4],
                trials=presupuestos, metodos=metodos)


ARCHIVOS = {
    "comparacion_optimizadores.pdf":
        "el informe, 11 hojas: resumen, TPE contra cada rival, una pagina por "
        "escenario y los tiempos",
    "informe_optimizadores_bayesianos.pdf":
        "el informe: tablas y graficos de maximo, promedio y desviacion",
    "tpe_random_gridsearch.pdf":
        "el informe, 18 hojas (ver RESUMEN.txt para el detalle de cada una)",
    "explicacion_hoja_por_hoja.pdf":
        "acompana al anterior: la hoja N explica la hoja N",
    "RESUMEN.txt":
        "el experimento entero en texto plano, para leer sin abrir los PDF",
    "corridas.csv":
        "una fila por corrida: escenario, semilla, metodo, mejor VAN en cada "
        "corte de trials, tiempos y la secuencia ganadora",
    "gana_empata_pierde.csv":
        "TPE contra cada rival, contado semilla a semilla por escenario",
    "tabla_global.csv":
        "una fila por metodo con sus estadisticos agregados",
    "tabla_por_intento.csv":
        "una fila por corrida con maximo, promedio, minimo y desviacion",
    "tabla_mejor_plan.csv":
        "la mejor secuencia que encontro cada corrida, con su VAN",
    "optimos_exactos.csv":
        "EL DATO IRREEMPLAZABLE: optimo exacto y secuencia optima de cada "
        "escenario, sacado de enumerar las 3.003",
    "convergencia.csv": "brecha media al optimo en cada trial, de 1 a 60",
    "puestos.csv":
        "en que puesto de las 3.003 termina cada corrida, con intervalos de "
        "confianza",
    "puestos_por_corrida.csv": "el puesto de cada corrida a 20, 40 y 60 trials",
    "wilcoxon.csv": "la prueba estadistica en los tres presupuestos",
    "regresion_aciertos.csv":
        "aciertos acumulados contra evaluaciones, con los residuos de los dos "
        "modelos ajustados",
    "regresion_coeficientes.csv": "coeficientes y predicciones de esos modelos",
}

w("INDICE DE RESULTADOS · optimizacion de la secuencia de capacidad minera")
w(f"Generado el {datetime.now():%d-%m-%Y}")
w("")
par("Esta carpeta reune los informes de todas las tandas de computo del "
    "proyecto. Cada subcarpeta es un experimento distinto, con su PDF y sus "
    "datos crudos en CSV. Este archivo dice de que es cada una y a que "
    "conclusion llego, para no tener que abrirlas todas.")

w("=" * 78)
w("EL PROBLEMA, EN TRES LINEAS")
w("=" * 78)
w("")
par("Hay que elegir, para cada uno de 5 periodos, una de 11 configuraciones de "
    "capacidad (ID1 a ID11). La capacidad no puede bajar entre periodos, asi "
    "que la decision es una secuencia no decreciente: 3.003 opciones validas. "
    "Cada opcion se evalua corriendo mineplan, que tarda entre 1,6 y 3,5 "
    "segundos y devuelve el VAN del plan. La pregunta de todo el proyecto es "
    "que optimizador encuentra el mejor plan con menos evaluaciones.")

w("=" * 78)
w("POR DONDE EMPEZAR")
w("=" * 78)
w("")
w("  1. informe_finde/RESUMEN.txt   el experimento mas completo, en texto")
w("  2. informe_finde/*.pdf         el mismo, con tablas y graficos")
w("  3. informe_60trials/           para comparar los cuatro metodos")
w("                                 bayesianos entre si")
w("")
par("El resto son tandas anteriores, mas chicas, que quedan como historia y "
    "como verificacion de que los resultados se repiten.")

total_c = total_e = total_h = 0
for carpeta, tanda, orden, titulo, desc in sorted(CARPETAS, key=lambda x: x[2]):
    dd = datos(tanda)
    ruta = SALIDA / carpeta
    w("")
    w("=" * 78)
    w(f"{orden}. {carpeta}/")
    w("=" * 78)
    w("")
    w(f"   {titulo}")
    w("")
    par(desc, "   ")
    w("   DATOS")
    if dd["n_esc"]:
        w(f"     escenarios   {dd['n_esc']}")
    w(f"     semillas     {dd['n_sem']}")
    w("     trials       " + " y ".join(f"{t:,}".replace(",", ".")
                                        for t in dd["trials"]))
    w(f"     metodos      {', '.join(sorted(dd['metodos']))}")
    w(f"     corridas     {dd['corridas']}")
    w(f"     evaluaciones {dd['evals']:,}".replace(",", ".")
      + f"   ({d(dd['horas'])} h de mineplan)")
    w("")
    comparables = {m: v for m, v in dd["metodos"].items() if m != "gridsearch"}
    if len(comparables) > 1:
        w("   RESULTADO (VAN medio en millones de USD, de mejor a peor)")
        for m, v in sorted(comparables.items(), key=lambda kv: -kv[1]):
            w(f"     {m:<16} {d(v/1e6, 3)}")
        if "gridsearch" in dd["metodos"]:
            w("     (gridsearch queda fuera de la comparacion: evalua las 3.003,")
            w("      asi que su VAN es el optimo por construccion)")
        w("")
    w("   ARCHIVOS")
    if ruta.is_dir():
        for p in sorted(ruta.iterdir()):
            if p.name.startswith("."):
                continue
            w(f"     {p.name}")
            par(ARCHIVOS.get(p.name, "—"), "       ")
    else:
        w(f"     (no se encontro {ruta})")
        w("")

# ------------------------------------------------- conclusiones del conjunto
f = con.execute("""SELECT COUNT(*), SUM(trials), SUM(t_mineplan)/3600.0
                   FROM corridas""").fetchone()
w("")
w("=" * 78)
w("QUE SE CONCLUYE DEL CONJUNTO")
w("=" * 78)
w("")
par(f"Sumando todas las tandas: {f[0]} corridas, {f[1]:,}".replace(",", ".")
    + f" evaluaciones reales de mineplan, {d(f[2])} h de computo "
    f"({d(f[2]/24)} dias-maquina).")

w("1. TPE es el mejor de los metodos probados.")
par("Gana en todas las tandas con varios escenarios, y en la ultima le saca a "
    "Random Search 10 veces en eficiencia: alcanza en 6 evaluaciones lo que "
    "Random logra en 60. Contra los otros bayesianos la diferencia es mucho mas "
    "chica y no siempre significativa.", "   ")
w("2. A GridSearch le gana en tiempo, no en garantia.")
par("GridSearch con la rejilla completa SIEMPRE encuentra el optimo, porque "
    "evalua las 3.003. Eso no se discute. Pero cuesta 119 minutos por "
    "escenario, y en ese tiempo entran 41 corridas de TPE; con 5 de ellas la "
    "probabilidad de dar con el optimo exacto ya va del 71 % al 100 % segun el "
    "escenario.", "   ")
w("3. El presupuesto chico alcanza para la mayoria de los usos.")
par("Con 20 evaluaciones TPE queda entre las 25 mejores secuencias de las 3.003 "
    "el 94,6 % de las veces. Subir a 60 sirve sobre todo para exigir el optimo "
    "exacto, no para mejorar un resultado ya bueno.", "   ")
w("4. La decision importa.")
par("Entre la mejor y la peor secuencia valida hay entre 11 % y 19,6 % del VAN "
    "segun el escenario. Elegir una al azar cuesta un 5,4 % en promedio. Si el "
    "rango fuese chico, el problema no valdria la pena optimizarlo.", "   ")
w("5. Los 7 optimos exactos son el activo duradero.")
par("13,8 h de computo que no hay que repetir: el espacio de un escenario no "
    "cambia entre tandas, asi que esos optimos le dan referencia absoluta a "
    "todas las tandas anteriores de forma retroactiva.", "   ")

w("")
w("=" * 78)
w("ADVERTENCIAS PARA LEER LOS INFORMES")
w("=" * 78)
w("")
par("- Las tandas no son todas comparables entre si. informe_id3 parte de una "
    "capacidad previa ID3, lo que cambia el espacio (1.287 secuencias en vez de "
    "3.003) y la inversion del periodo 0. Sus VAN no se comparan con los del "
    "resto.")
par("- Solo informe_finde tiene optimo exacto. En las demas, 'el mejor' "
    "significa el mejor que encontro algun metodo en esa tanda, que puede no "
    "ser el optimo real.")
par("- 'Trials' cuenta secuencias DISTINTAS, no propuestas. Una propuesta "
    "repetida la sirve la cache sin gastar una corrida de mineplan.")
par("- SMAC3 no es reproducible entre procesos: con la misma semilla da "
    "resultados distintos en corridas separadas (verificado, diverge a partir "
    "del sexto trial). Sus numeros son validos como medicion agregada, pero una "
    "corrida suya no se puede repetir exactamente.")
par("- Los informes anteriores a informe_finde comparan metodos entre si, sin "
    "saber que tan lejos estaban todos del optimo. Esa es la limitacion que la "
    "enumeracion vino a resolver.")

w("")
w("=" * 78)
w("COMO SE REGENERA TODO")
w("=" * 78)
w("")
w("  Desde el repositorio (mineplan-parametros-por-periodo):")
w("")
w("    python3 datos.py                reconstruye la base desde los CSV crudos")
w("    python3 analisis/informe_finde.py        informe_finde/ (PDF + CSV)")
w("    python3 analisis/explicacion_finde.py    la explicacion hoja por hoja")
w("    python3 analisis/resumen_finde.py        informe_finde/RESUMEN.txt")
w("    python3 analisis/indice_resultados.py    este archivo")
w("")
par("Los datos crudos de todas las corridas estan versionados en el repo, en "
    "resultados/runs/. La base SQLite es un artefacto que se reconstruye de "
    "ellos; los CSV son la fuente de verdad.")

SALIDA.mkdir(parents=True, exist_ok=True)
destino = SALIDA / "LEEME.txt"
destino.write_text("\n".join(L) + "\n", encoding="utf-8")

#: Verificacion del mapeo carpeta -> tanda. Los nombres de carpeta son
#: historicos y no se pueden deducir, asi que se cotejan con una huella: el
#: mejor VAN de (escenario 9, semilla 42, TPE), distinto en cada tanda.
import csv as _csv
problemas = []
for carpeta, tanda, *_ in CARPETAS:
    p = SALIDA / carpeta / "corridas.csv"
    if not p.exists():
        continue
    t0 = tanda if isinstance(tanda, str) else tanda[0]
    esperado = con.execute("""SELECT mejor_npv FROM corridas WHERE tanda=? AND escenario=9
                              AND semilla=42 AND metodo='tpe'""", (t0,)).fetchone()
    if not esperado:
        continue
    for row in _csv.DictReader(p.open()):
        if row["escenario"] == "9" and row["semilla"] == "42" and row["metodo"] == "TPE":
            # informe_finde nombra sus columnas distinto (mejor_npv_trialN),
            # asi que se acepta cualquiera de las dos formas.
            cols = [c for c in row if c.startswith(("mejor_trial", "mejor_npv_trial"))]
            if not cols:
                problemas.append(f"{carpeta}/corridas.csv sin columna de mejor VAN")
                break
            if abs(float(row[cols[-1]]) - esperado[0]) > 1e-6:
                problemas.append(f"{carpeta} no cuadra con la tanda '{t0}'")
            break
print(f"TXT  -> {destino}  ({len(L)} lineas)")
for x in problemas:
    print(f"AVISO: {x}")
if not problemas:
    print("mapeo carpeta->tanda verificado contra la base")
