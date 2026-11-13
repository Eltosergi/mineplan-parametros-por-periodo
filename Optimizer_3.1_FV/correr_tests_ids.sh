#!/usr/bin/env bash
# Corre los dos barridos de cantidad de escenarios sobre las secuencias de IDs
# halladas por Random Search y por SMAC, uno despues del otro, y al terminar
# imprime la comparacion con el barrido base.
#
# Uso:  ./correr_tests_ids.sh [HILOS] [DESDE] [HASTA]
# Ej:   ./correr_tests_ids.sh            # 40 hilos, N=1..50
#       ./correr_tests_ids.sh 20 1 30
#
# Reanudable: si se corta, relanzalo y sigue donde quedo.
set -uo pipefail

HILOS="${1:-40}"
DESDE="${2:-1}"
HASTA="${3:-50}"

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"

[ -x ./mineplan ]           || { echo "ERROR: falta ./mineplan. Corre ../build_linux.sh"; exit 1; }
[ -x ../MineFlow/mineflow ] || { echo "ERROR: falta ../MineFlow/mineflow. Corre ../build_linux.sh"; exit 1; }

INICIO_TOTAL=$(date +%s)
FALLO=0

for par in "rs:configuration/config_random_search.txt" "smac:configuration/config_smac.txt"; do
    ETQ="${par%%:*}"
    CFG="${par##*:}"
    [ -f "$CFG" ] || { echo "ERROR: falta $CFG"; FALLO=1; continue; }

    echo "=============================================================="
    echo ">>> Barrido '$ETQ'  ($CFG)"
    echo "    MiningCapacity: $(grep -m1 '^MiningCapacity=' "$CFG" | cut -d= -f2)"
    echo "=============================================================="
    T0=$(date +%s)
    ./sweep_escenarios.sh "$DESDE" "$HASTA" "$HILOS" "$ETQ" "$CFG" > "sweep_${ETQ}.out" 2>&1
    RC=$?
    T=$(( $(date +%s) - T0 ))

    if [ "$RC" -ne 0 ]; then
        echo "    FALLO (exit $RC) tras ${T}s -> revisa sweep_${ETQ}.out"
        FALLO=1
    else
        N_OK=$(tail -n +2 "resultados_sweep/run_${ETQ}/sweep_vpn.csv" 2>/dev/null | wc -l | tr -d ' ')
        echo "    OK: $N_OK corridas en $((T/60)) min $((T%60)) s -> resultados_sweep/run_${ETQ}/"
    fi
    echo
done

# ----------------------------------------------------------- comparacion final
echo "=============================================================="
echo ">>> COMPARACION"
echo "=============================================================="
python3 - <<'PY'
import csv, os
curvas = {}
for etq, nombre in [("base50","base ID3"), ("rs","random search"), ("smac","SMAC")]:
    p = f"resultados_sweep/run_{etq}/sweep_vpn.csv"
    if os.path.exists(p):
        curvas[nombre] = {int(r["cantescenarios"]): float(r["VPN"]) for r in csv.DictReader(open(p))}

if not curvas:
    print("  (todavia no hay resultados)")
    raise SystemExit

nombres = list(curvas)
print("   N  " + "".join(f"{n:>18s}" for n in nombres))
todas = sorted(set().union(*(set(c) for c in curvas.values())))
for n in todas:
    if n % 5 == 0 or n in (1, 2, 3, max(todas)):
        print(f"  {n:2d}  " + "".join(f"{curvas[k].get(n,float('nan')):>18,.0f}" for k in nombres))

if "random search" in curvas and "SMAC" in curvas:
    rs, sm = curvas["random search"], curvas["SMAC"]
    comunes = sorted(set(rs) & set(sm))
    if comunes:
        print()
        print("  Ventaja de SMAC sobre Random Search:")
        gana = [n for n in comunes if sm[n] > rs[n]]
        print(f"    SMAC gana en {len(gana)} de {len(comunes)} valores de N")
        ultimo = comunes[-1]
        d = sm[ultimo] - rs[ultimo]
        print(f"    En N={ultimo}: {d:+,.0f}  ({100*d/rs[ultimo]:+.2f}%)")
        print(f"    Referencia del framework en N=50: +810,128 (+1.43%)")
PY

TOTAL=$(( $(date +%s) - INICIO_TOTAL ))
echo
echo ">>> Terminado en $((TOTAL/60)) min $((TOTAL%60)) s."
[ "$FALLO" -eq 0 ] || echo ">>> Hubo fallos: revisa los sweep_*.out"
exit "$FALLO"
