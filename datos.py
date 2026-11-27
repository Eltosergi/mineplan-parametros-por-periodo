#!/usr/bin/env python3
"""Unifica todas las corridas en una base SQLite consultable.

    python3 datos.py                      reconstruye resultados/corridas.db
    python3 datos.py --consulta "SELECT ..."

La base es un ARTEFACTO, no la fuente de verdad: se regenera entera a partir
de los CSV de resultados/runs/, que son lo que escriben los optimizadores y
lo que esta versionado. Por eso esta en .gitignore. Si algo no cuadra, se
borra y se vuelve a construir.

Dos tablas:

    corridas      una fila por (run_id, metodo): el resumen de esa corrida
    evaluaciones  una fila por cada llamada a mineplan

La "tanda" sale del prefijo del run_id (esc, esc2, esc60, id3, enum, fds...),
asi que las tandas se filtran sin tener que acordarse de que carpetas eran.
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
RUNS = RAIZ / "resultados" / "runs"
DB = RAIZ / "resultados" / "corridas.db"

ESQUEMA = """
CREATE TABLE corridas (
    run_id      TEXT NOT NULL,
    metodo      TEXT NOT NULL,
    tanda       TEXT NOT NULL,
    escenario   INTEGER,
    semilla     INTEGER,
    repeticion  INTEGER,
    trials      INTEGER NOT NULL,
    base_id     TEXT,
    n_escenarios INTEGER,
    mejor_npv   REAL,
    mejor_ids   TEXT,
    t_mineplan  REAL,
    t_total     REAL,
    PRIMARY KEY (run_id, metodo)
);
CREATE TABLE evaluaciones (
    run_id   TEXT NOT NULL,
    metodo   TEXT NOT NULL,
    trial    INTEGER NOT NULL,
    ids      TEXT NOT NULL,
    npv      REAL NOT NULL,
    wall_s   REAL,
    elapsed_s REAL,
    PRIMARY KEY (run_id, metodo, trial)
);
CREATE INDEX i_cor ON corridas (tanda, escenario, semilla, metodo);
CREATE INDEX i_eva ON evaluaciones (metodo, trial);
CREATE INDEX i_eva_ids ON evaluaciones (ids);
"""

#: run_id -> (tanda, escenario, semilla, repeticion)
PATRONES = [
    re.compile(r"^(?P<t>\w+?)_sc(?P<e>\d+)_s(?P<s>\d+)$"),      # esc2_sc9_s42
    re.compile(r"^(?P<t>\w+?)_sc(?P<e>\d+)$"),                   # enum_sc9
    re.compile(r"^(?P<t>\w+?)_s(?P<s>\d+)_r(?P<r>\d+)$"),        # bayes_s67_r2
    re.compile(r"^(?P<t>\w+?)_s(?P<s>\d+)$"),                    # bayes_s67
]


def partes(run_id):
    for p in PATRONES:
        m = p.match(run_id)
        if m:
            g = m.groupdict()
            return (g["t"], int(g["e"]) if g.get("e") else None,
                    int(g["s"]) if g.get("s") else None,
                    int(g["r"]) if g.get("r") else 1)
    return (run_id, None, None, 1)


def construir():
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript(ESQUEMA)
    n_cor = n_eva = 0
    for carpeta in sorted(RUNS.iterdir()):
        if not carpeta.is_dir():
            continue
        tanda, esc, sem, rep = partes(carpeta.name)
        for f in sorted(carpeta.glob("resultados_*.csv")):
            metodo = f.stem[len("resultados_"):]
            if metodo.endswith("_betas"):      # subproducto de COMBO, no es una corrida
                continue
            with f.open() as fh:
                filas = list(csv.DictReader(fh))
            if not filas:
                continue
            meta = carpeta / f"metadata_{metodo}.json"
            base_id = n_esc = None
            if meta.exists():
                try:
                    d = json.loads(meta.read_text())
                    base_id = d.get("args", {}).get("base_id")
                    n_esc = d.get("number_of_scenarios")
                except Exception:
                    pass
            ev = []
            for r in filas:
                ev.append((carpeta.name, metodo, int(r["trial"]), r["ids"], float(r["npv"]),
                           float(r.get("wall_time_s") or 0) or None,
                           float(r["elapsed_s"]) if r.get("elapsed_s") else None))
            mejor = max(ev, key=lambda x: x[4])
            t_mine = sum(x[5] or 0 for x in ev) or None
            t_total = ev[-1][6]
            con.execute("INSERT INTO corridas VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (carpeta.name, metodo, tanda, esc, sem, rep, len(ev),
                         base_id, n_esc, mejor[4], mejor[3], t_mine, t_total))
            con.executemany("INSERT INTO evaluaciones VALUES (?,?,?,?,?,?,?)", ev)
            n_cor += 1; n_eva += len(ev)
    con.commit()
    return con, n_cor, n_eva


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--consulta", help="SQL a ejecutar sobre la base ya construida.")
    ap.add_argument("--reconstruir", action="store_true")
    a = ap.parse_args()

    if a.consulta and DB.exists() and not a.reconstruir:
        con = sqlite3.connect(DB)
    else:
        con, nc, ne = construir()
        print(f"{DB.relative_to(RAIZ)}: {nc:,} corridas, {ne:,} evaluaciones, "
              f"{DB.stat().st_size/1e6:.1f} MB".replace(",", "."))
        if not a.consulta:
            print()
            for fila in con.execute(
                    "SELECT tanda, COUNT(DISTINCT run_id) c, COUNT(*) m, "
                    "GROUP_CONCAT(DISTINCT metodo) met FROM corridas GROUP BY tanda ORDER BY tanda"):
                print(f"  {fila[0]:<8} {fila[1]:>4} carpetas  {fila[2]:>4} corridas  {fila[3]}")
            return

    cur = con.execute(a.consulta)
    cols = [d[0] for d in cur.description]
    print(" | ".join(cols))
    for fila in cur:
        print(" | ".join(f"{x:,.0f}".replace(",", ".") if isinstance(x, float) else str(x)
                         for x in fila))


if __name__ == "__main__":
    main()
