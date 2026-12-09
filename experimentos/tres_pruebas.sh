#!/usr/bin/env bash
# Las tres pruebas, una detras de otra en el mismo proceso.
#
#   ./experimentos/tres_pruebas.sh              las tres
#   ./experimentos/tres_pruebas.sh --solo 1     solo la de la semilla 67
#   ./experimentos/tres_pruebas.sh --solo 2,3   la de 20 trials y la de 60
#
# SECUENCIAL OBLIGATORIO: los optimizadores reescriben el mismo
# configuration.txt y un flock rechaza una segunda corrida simultanea. Por eso
# van una detras de otra y no en paralelo.
#
# No usa nohup: si cierras la sesion, se corta. Para dejarlo corriendo sin
# mantener el terminal abierto, lanzalo dentro de screen:
#
#   screen -S pruebas
#   ./experimentos/tres_pruebas.sh
#   (Ctrl-A, D para soltarlo; "screen -r pruebas" para volver)
#
# Duracion estimada con 1 escenario por evaluacion (~3,1 s cada una):
#   prueba 1   400 evaluaciones    ~20 min
#   prueba 2  4000 evaluaciones    ~3,5 h
#   prueba 3 12000 evaluaciones    ~10 h
#   total                          ~14 h
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SOLO="1,2,3"
while [ $# -gt 0 ]; do
    case "$1" in
        --solo)   SOLO="${2:-}"; shift 2 ;;
        --solo=*) SOLO="${1#*=}"; shift ;;
        -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ERROR: argumento desconocido '$1'" >&2; exit 1 ;;
    esac
done
quiere() { [[ ",$SOLO," == *",$1,"* ]]; }

ESCENARIOS="9,47,64,106,117"
SEMILLAS="42,137,271,404,519,613,728,853,967,1024"

[ -x ./Optimizer_3.1_FV/mineplan ] || { echo "ERROR: falta Optimizer_3.1_FV/mineplan. Corre ./build_linux.sh" >&2; exit 1; }

INICIO=$(date +%s)
echo "################ inicio $(date '+%F %T')"
echo "### escenarios: $ESCENARIOS"
echo "### semillas  : $SEMILLAS"
echo "### pruebas   : $SOLO"
echo

bloque() {   # bloque <numero> <titulo> <comando...>
    local n="$1" titulo="$2"; shift 2
    quiere "$n" || { echo "### prueba $n ($titulo): omitida"; echo; return 0; }
    echo "################################################################"
    echo "### PRUEBA $n · $titulo"
    echo "### $(date '+%F %T')"
    echo "################################################################"
    local t0 rc
    t0=$(date +%s)
    "$@"
    rc=$?
    local d=$(( $(date +%s) - t0 ))
    printf "### prueba %s terminada: %s  (%dh %02dm)\n\n" \
        "$n" "$([ $rc -eq 0 ] && echo OK || echo "FALLO exit=$rc")" $((d/3600)) $(((d%3600)/60))
    return $rc
}

fallos=0

# 1 · Determinismo: 5 repeticiones de la MISMA semilla, 1 escenario.
#     Antes del arreglo SMAC3 daba cinco resultados distintos con la semilla
#     67 y los otros tres identicos byte a byte. Ahora deberian serlo los
#     cuatro.
bloque 1 "semilla 67 repetida · determinismo" \
    ./prueba_bayes.sh --seed 67 --prefijo s67fix || fallos=$((fallos+1))

# 2 · El mismo experimento de 5 escenarios, ya con los cuatro optimizadores
#     partiendo del mismo diseno inicial. --prefijo esc2 para no pisar la
#     tanda anterior, que es la linea base de antes del arreglo.
bloque 2 "5 escenarios × 10 semillas × 20 trials" \
    ./experimentos/prueba_escenarios.sh --scenes "$ESCENARIOS" --seeds "$SEMILLAS" \
        --trials 20 --prefijo esc2 || fallos=$((fallos+1))

# 3 · Presupuesto. Con 20 trials el diseno inicial se come 5 y quedan 15
#     guiados por modelo, poco para que un sustituto se luzca. Entre el trial
#     10 y el 20 quien mas aprende es SMAC3 y quien menos COMBO, al reves del
#     ranking final: con 60 trials el orden podria cambiar. El CSV guarda las
#     60 evaluaciones en orden, asi que de una corrida se leen los resultados
#     a 20, 40 y 60.
bloque 3 "5 escenarios × 10 semillas × 60 trials" \
    ./experimentos/prueba_escenarios.sh --scenes "$ESCENARIOS" --seeds "$SEMILLAS" \
        --trials 60 --prefijo esc60 || fallos=$((fallos+1))

D=$(( $(date +%s) - INICIO ))
echo "################################################################"
printf "### TERMINADO %s · duracion total %dh %02dm · %s\n" \
    "$(date '+%F %T')" $((D/3600)) $(((D%3600)/60)) \
    "$([ $fallos -eq 0 ] && echo "sin fallos" || echo "$fallos prueba(s) con fallo")"
echo "### resultados: resultados/runs/{bayes_s67*, esc2_*, esc60_*}"
echo "### logs      : logs/bayes/ y logs/escenarios/"
echo "################################################################"
exit $fallos
