#!/usr/bin/env bash
# Barrido de cantidad de escenarios: corre el optimizador con N = DESDE..HASTA
# escenarios, guarda el VPN de cada corrida en un CSV y el result.txt de cada una.
#
# Uso:   ./sweep_escenarios.sh [DESDE] [HASTA] [HILOS] [ETIQUETA] [CONFIG]
# Ej:    ./sweep_escenarios.sh                  # 1..50, 12 hilos, carpeta nueva
#        ./sweep_escenarios.sh 1 50 40
#        ./sweep_escenarios.sh 1 50 40 base40   # carpeta run_base40
#        ./sweep_escenarios.sh 1 50 40 smac configuration/config_smac.txt
#
# CONFIG es la configuracion base del barrido (por defecto la del proyecto). Lo
# unico que el barrido le cambia es NumberOfScenarios; todo lo demas, incluidos
# los parametros por periodo, se respeta tal cual.
#        nohup ./sweep_escenarios.sh 1 50 40 > sweep.out 2>&1 &
#
# Cada ejecucion escribe en SU PROPIA carpeta resultados_sweep/run_<ETIQUETA>/,
# asi que una corrida nunca pisa los resultados de otra. Si no das ETIQUETA se
# usa la fecha y hora.
#
# Para REANUDAR una corrida cortada, pasa su misma ETIQUETA: salta las N que ya
# tengan resultado y sigue con las que faltan.
set -uo pipefail

DESDE="${1:-1}"
HASTA="${2:-50}"
HILOS="${3:-12}"
ETIQUETA="${4:-$(date +%Y%m%d_%H%M%S)}"
CFG_ENTRADA="${5:-configuration/configuration.txt}"

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"                      # obligatorio: el binario usa rutas relativas

CFG_BASE="$CFG_ENTRADA"
SALIDA="resultados_sweep/run_${ETIQUETA}"
CSV="$SALIDA/sweep_vpn.csv"
LOGS="$SALIDA/logs"
FALLOS="$SALIDA/FALLOS.txt"

# ------------------------------------------------------------ comprobaciones
[ -x ./mineplan ]          || { echo "ERROR: falta ./mineplan. Corre primero ../build_linux.sh"; exit 1; }
[ -x ../MineFlow/mineflow ]|| { echo "ERROR: falta ../MineFlow/mineflow. Corre primero ../build_linux.sh"; exit 1; }
[ -f "$CFG_BASE" ]         || { echo "ERROR: no existe la configuracion '$CFG_BASE'"; exit 1; }
grep -q '^NumberOfScenarios=' "$CFG_BASE" || { echo "ERROR: '$CFG_BASE' no tiene NumberOfScenarios"; exit 1; }
mkdir -p "$SALIDA" "$LOGS" sensor dataForUPL

# Verifica que existan suficientes archivos de escenario para el maximo pedido
FALTAN=0
for ((n=0; n<HASTA; n++)); do
    if [ "$n" -lt 10 ]; then f="mineblocks/realizacion0$n.txt"; else f="mineblocks/realizacion$n.txt"; fi
    [ -f "$f" ] || { echo "ERROR: falta $f"; FALTAN=1; }
done
[ "$FALTAN" -eq 0 ] || exit 1

# CSV con cabecera solo la primera vez
[ -f "$CSV" ] || echo "cantescenarios,VPN" > "$CSV"

# Guarda la configuracion base usada, para que la carpeta sea autoexplicativa
cp "$CFG_BASE" "$SALIDA/_configuracion_base.txt"

export OMP_NUM_THREADS="$HILOS"
echo "### Barrido N=$DESDE..$HASTA con OMP_NUM_THREADS=$HILOS"
echo "### Configuracion base: $CFG_BASE"
echo "### Periodos: $(grep -m1 '^NumberOfPeriods=' "$CFG_BASE" | cut -d= -f2)   MiningCapacity: $(grep -m1 '^MiningCapacity=' "$CFG_BASE" | cut -d= -f2)"
echo "### Carpeta de esta ejecucion: $SALIDA"
echo "### CSV: $CSV"
if [ -s "$CSV" ] && [ "$(tail -n +2 "$CSV" | wc -l)" -gt 0 ]; then
    echo "### Reanudando: ya hay $(tail -n +2 "$CSV" | wc -l) corridas en esta carpeta."
fi
echo

OK=0; ERR=0
for ((N=DESDE; N<=HASTA; N++)); do

    # --- reanudable: si ya hay fila para esta N, saltar
    if cut -d, -f1 "$CSV" | grep -qx "$N"; then
        echo "[$N/$HASTA] ya estaba hecha, se salta."
        continue
    fi

    CFG="$SALIDA/config_N${N}.txt"
    sed "s|^NumberOfScenarios=.*|NumberOfScenarios=${N}|" "$CFG_BASE" > "$CFG"

    # Comprobacion de que el sed hizo efecto
    if ! grep -qx "NumberOfScenarios=${N}" "$CFG"; then
        echo "[$N/$HASTA] ERROR: no se pudo fijar NumberOfScenarios=$N"; ERR=$((ERR+1)); continue
    fi

    LOG="$LOGS/run_N${N}.log"
    echo -n "[$N/$HASTA] corriendo... "
    INICIO=$(date +%s)
    ./mineplan "$CFG" > "$LOG" 2>&1
    RC=$?
    DUR=$(( $(date +%s) - INICIO ))

    if [ "$RC" -ne 0 ]; then
        echo "FALLO (exit $RC, ${DUR}s) -> $LOG"
        { echo "N=$N exit=$RC dur=${DUR}s"; tail -5 "$LOG"; echo; } >> "$FALLOS"
        ERR=$((ERR+1)); continue
    fi

    VPN=$(grep -oE 'Optimized Solution NPV: [-0-9.]+' "$LOG" | tail -1 | awk '{print $NF}')
    if [ -z "$VPN" ]; then
        echo "FALLO: no se encontro el VPN en la salida -> $LOG"
        { echo "N=$N sin VPN en la salida"; tail -5 "$LOG"; echo; } >> "$FALLOS"
        ERR=$((ERR+1)); continue
    fi

    # --- guardar resultados de esta corrida
    echo "${N},${VPN}" >> "$CSV"
    [ -f sensor/result.txt ] && cp sensor/result.txt "$SALIDA/result_N${N}.txt"
    [ -f sensor/period_results.csv ] && cp sensor/period_results.csv "$SALIDA/period_results_N${N}.csv"

    echo "VPN=${VPN}  (${DUR}s)"
    OK=$((OK+1))
done

# Ordena el CSV por cantidad de escenarios (se escribe en orden de finalizacion).
# Via archivo temporal + mv para que sea atomico y no se corrompa si se corta.
if [ -s "$CSV" ]; then
    { head -1 "$CSV"; tail -n +2 "$CSV" | sort -t, -k1,1n; } > "$CSV.tmp" && mv "$CSV.tmp" "$CSV"
fi

echo
echo "### Terminado: $OK correctas, $ERR con fallo."
echo "### Carpeta  : $SALIDA"
echo "### CSV      : $CSV"
echo "### result.txt de cada corrida: $SALIDA/result_N<N>.txt"
echo "### Para reanudar esta misma corrida: ./sweep_escenarios.sh $DESDE $HASTA $HILOS $ETIQUETA $CFG_BASE"
[ "$ERR" -gt 0 ] && echo "### Detalle de fallos: $FALLOS"
exit 0
