#!/usr/bin/env python3
"""Genera un configuration.txt por periodo a partir de Ejemplo.csv y una secuencia de IDs.

Uso:  python3 gen_config_ids.py Ejemplo.csv ID7,ID8,ID10,ID11,ID11 [--base ID3]
      [--escenarios 50] [--plantilla configuration/configuration.txt] [-o salida.txt]

Investment se calcula como el INCREMENTO de la columna Inversion respecto al ID
del periodo anterior. Nunca es negativo: bajar de capacidad no devuelve dinero.

En el periodo 0 el "anterior" es el punto de partida. Por defecto NO hay
capacidad previa, asi que el periodo 0 paga la Inversion COMPLETA de su ID.
Con --base ID se parte de esa capacidad ya construida y pagada, y el periodo 0
cobra solo el incremento sobre ella. Mismo criterio que
capacity_problem.investments_for(), para que un config hecho a mano coincida
con lo que evaluo el optimizador.
"""
import argparse, csv, re, sys

def num(s):
    s = s.strip().strip('"')
    return float(s.replace('.', '').replace(',', '.')) if ',' in s else float(s)

def fmt(x):
    return f"{x:.10g}"

ap = argparse.ArgumentParser()
ap.add_argument("ejemplo"); ap.add_argument("secuencia")
ap.add_argument("--base", default=None,
                help="ID ya construido y pagado antes del periodo 0. Si no se pasa, "
                     "no hay capacidad previa y el periodo 0 paga su inversion completa.")
ap.add_argument("--escenarios", type=int, default=None)
ap.add_argument("--plantilla", default="configuration/configuration.txt")
ap.add_argument("-o", "--salida", default=None)
a = ap.parse_args()

tabla = {r["Caso"]: r for r in csv.DictReader(open(a.ejemplo))}
seq = [s.strip() for s in a.secuencia.split(",")]
for i in seq + ([a.base] if a.base is not None else []):
    if i not in tabla:
        sys.exit(f"ERROR: '{i}' no esta en {a.ejemplo}. Disponibles: {', '.join(tabla)}")

cap   = [num(tabla[i]["Capacidad Mina"]) for i in seq]
cmin  = [num(tabla[i]["Costo Mina"]) for i in seq]
tasa  = [num(tabla[i]["Toneladas por Hora Planta"]) for i in seq]
costA = [num(tabla[i]["Costo Procesamiento (Modo A)"]) for i in seq]
costB = [num(tabla[i]["Costo Procesamiento (Modo B)"]) for i in seq]

# Investment = incremento de capex respecto al ID previo. El "previo" del
# periodo 0 es el punto de partida: 0 si no hay capacidad previa.
inv_previa = [0.0 if a.base is None else num(tabla[a.base]["Inversion"])] + \
             [num(tabla[s]["Inversion"]) for s in seq[:-1]]
inv = [max(0.0, num(tabla[s]["Inversion"]) - p) for s, p in zip(seq, inv_previa)]

texto = open(a.plantilla).read()
n = len(seq)

def set_clave(txt, clave, valor):
    nuevo, k = re.subn(rf"^{clave}=.*$", f"{clave}={valor}", txt, count=1, flags=re.M)
    if k != 1:
        sys.exit(f"ERROR: no se encontro la clave '{clave}' en la plantilla")
    return nuevo

texto = set_clave(texto, "NumberOfPeriods", str(n))
texto = set_clave(texto, "Investment",         ",".join(fmt(v) for v in inv))
texto = set_clave(texto, "MiningCapacity",     ",".join(fmt(v) for v in cap))
texto = set_clave(texto, "MiningCost",         ",".join(fmt(v) for v in cmin))
texto = set_clave(texto, "ProcessingCapacity", ",".join("4100" for _ in seq))
if a.escenarios:
    texto = set_clave(texto, "NumberOfScenarios", str(a.escenarios))

# Modos: misma tasa para ambos, costo propio de cada uno
for modo, costos in ((1, costA), (2, costB)):
    pat = rf"^(OperationalMode=Name={modo};)ProcessingRate=[^;]*;ProcessingCost=[^;]*;"
    rep = r"\1" + f"ProcessingRate={','.join(fmt(v) for v in tasa)};ProcessingCost={','.join(fmt(v) for v in costos)};"
    texto, k = re.subn(pat, rep, texto, count=1, flags=re.M)
    if k != 1:
        sys.exit(f"ERROR: no se encontro el modo {modo} en la plantilla")

salida = a.salida or f"configuration/config_{'_'.join(seq).lower()}.txt"
open(salida, "w").write(texto)
print(f"escrito: {salida}")
print(f"  secuencia  : {' -> '.join(seq)}  (base {a.base})")
print(f"  Investment : {','.join(fmt(v) for v in inv)}")
