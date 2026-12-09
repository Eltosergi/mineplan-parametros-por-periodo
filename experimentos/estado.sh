#!/usr/bin/env bash
# Estado de una tanda en curso: si avanza, a que ritmo y cuanto falta.
#
#   ./experimentos/estado.sh            (mttpe por defecto)
#   ./experimentos/estado.sh fds
#
# Pensado para cuando una tanda lleva horas sin imprimir nada y no se sabe
# si esta trabajando o colgada. La pista no es el ultimo mensaje en pantalla
# —una corrida de 200 trials tarda ~10 min y entre linea y linea hay ese
# silencio— sino si el CSV de la corrida en curso sigue creciendo.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PREFIJO="${1:-mttpe}"

echo "=== Procesos"
if pgrep -f "experimentos/${PREFIJO}.py" >/dev/null 2>&1; then
    echo "  el lanzador esta vivo (PID $(pgrep -f "experimentos/${PREFIJO}.py" | head -1))"
else
    echo "  NO hay lanzador corriendo. La tanda termino o se corto."
fi
if pgrep -x mineplan >/dev/null 2>&1; then
    echo "  mineplan esta corriendo (PID $(pgrep -x mineplan | head -1))"
else
    echo "  mineplan NO esta corriendo ahora mismo"
fi

echo
echo "=== Avance"
hechas=0; parcial=""
for d in resultados/runs/${PREFIJO}_*/; do
    [ -d "$d" ] || continue
    f=$(ls "$d"resultados_*.csv 2>/dev/null | head -1)
    [ -f "$f" ] || continue
    n=$(( $(grep -c '' "$f") - 1 ))
    hechas=$((hechas+1))
    parcial="$(basename "$d") ($n filas)"
done
echo "  carpetas con resultados: $hechas"
[ -n "$parcial" ] && echo "  ultima: $parcial"

echo
echo "=== La corrida en curso, ¿sigue creciendo?"
ult=$(ls -t resultados/runs/${PREFIJO}_*/resultados_*.csv 2>/dev/null | head -1)
if [ -z "$ult" ]; then
    echo "  todavia no hay ningun CSV"
else
    a=$(grep -c '' "$ult")
    echo "  $ult"
    echo "  filas ahora: $((a-1))   (esperando 20 s...)"
    sleep 20
    b=$(grep -c '' "$ult")
    if [ "$b" -gt "$a" ]; then
        echo "  filas despues: $((b-1))   -> AVANZA ($((b-a)) en 20 s)"
    else
        echo "  filas despues: $((b-1))   -> sin cambios en 20 s."
        echo "  Normal si una evaluacion tarda ~3 s y acaba de empezar una;"
        echo "  preocupante si se repite varias veces seguidas."
    fi
fi

echo
echo "=== Ultimas lineas del log mas reciente"
lg=$(ls -t logs/${PREFIJO}/*.log 2>/dev/null | head -1)
if [ -n "$lg" ]; then
    echo "  $lg  (modificado hace $(( ($(date +%s) - $(stat -c %Y "$lg" 2>/dev/null || stat -f %m "$lg")) / 60 )) min)"
    tail -5 "$lg" | sed 's/^/    /'
else
    echo "  sin logs en logs/${PREFIJO}/"
fi

echo
echo "=== Candado de configuracion"
if [ -f Optimizer_3.1_FV/configuration/configuration.txt.lock ]; then
    echo "  hay un .lock. Normal si algo corre; si NO corre nada, borralo:"
    echo "    rm -f Optimizer_3.1_FV/configuration/configuration.txt.lock"
else
    echo "  sin candado"
fi
