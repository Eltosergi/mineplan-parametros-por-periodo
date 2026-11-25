#!/usr/bin/env bash
# Prueba de los optimizadores BAYESIANOS: 20 trials, 1 escenario, N repeticiones.
#
#   ./prueba_bayes.sh                     5 semillas aleatorias (por defecto)
#   ./prueba_bayes.sh --seed random       igual que lo anterior
#   ./prueba_bayes.sh --seed 42           la MISMA semilla en las 5 repeticiones
#   ./prueba_bayes.sh --seed 1,2,3,4,5    una semilla por repeticion
#   ./prueba_bayes.sh --seed 7,8,9 --repeticiones 3
#   ./prueba_bayes.sh --seed 67 --prefijo s67b   repite una tanda sin pisarla
#
#   nohup ./prueba_bayes.sh --seed random > bayes.out 2>&1 &
#   tail -f bayes.out
#
# En primer plano se ve la vista animada de cada optimizador, porque stderr
# sigue siendo el terminal. Con nohup no hay terminal, la animacion se
# desactiva sola y el avance se sigue por las lineas de la tanda en bayes.out.
#
# Los cuatro metodos entran por su propio script, no por el driver unificado
# de Optuna (optimizer_optuna.py):
#
#   bo_gp         proceso gaussiano sobre scikit-learn, EI exhaustivo
#   combo         kernel de difusion sobre producto de grafos
#   smac_directo  SMAC3 con ConfigSpace (escribe sus CSV como "smac")
#   tpe_directo   TPE de Optuna, implementacion original ("tpe")
#
# TPE es el unico que no tiene version propia: su sampler ES el de Optuna, asi
# que lo que se elige aqui es el envoltorio, no el algoritmo.
#
# SECUENCIAL A PROPOSITO: los cuatro reescriben el mismo configuration.txt y un
# flock impide que dos corran a la vez. No le pongas "&" al bucle.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TRIALS=20
ESCENARIOS=1
N0=5
REPETICIONES=5
SEED_ARG="random"
#: Prefijo del run_id. Repetir una tanda con las MISMAS semillas reusaria los
#: mismos run_id y, como los CSV se abren en modo "w", pisaria los resultados
#: anteriores. Cambialo para conservar la tanda vieja como linea base.
PREFIJO="bayes"

uso() {
    sed -n '3,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit "${1:-1}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --seed)          SEED_ARG="${2:-}"; shift 2 || uso ;;
        --seed=*)        SEED_ARG="${1#*=}"; shift ;;
        --repeticiones)  REPETICIONES="${2:-}"; shift 2 || uso ;;
        --repeticiones=*) REPETICIONES="${1#*=}"; shift ;;
        --trials)        TRIALS="${2:-}"; shift 2 || uso ;;
        --prefijo)       PREFIJO="${2:-}"; shift 2 || uso ;;
        --prefijo=*)     PREFIJO="${1#*=}"; shift ;;
        -h|--help)       uso 0 ;;
        *) echo "ERROR: argumento desconocido '$1'" >&2; uso ;;
    esac
done

case "$REPETICIONES" in
    ''|*[!0-9]*) echo "ERROR: --repeticiones debe ser un entero, no '$REPETICIONES'" >&2; exit 1 ;;
esac
[ "$REPETICIONES" -ge 1 ] || { echo "ERROR: --repeticiones debe ser >= 1" >&2; exit 1; }

# ------------------------------------------------------------ las semillas
#
# Tres modos. En todos, las semillas que se usaron quedan guardadas: una
# corrida sin su semilla anotada no se puede reproducir, que es justamente
# para lo que existe la semilla.
MODO=""
if [ "$SEED_ARG" = "random" ]; then
    MODO="aleatorias"
    # random.sample las da DISTINTAS (sin reemplazo). Portable: shuf no esta
    # en macOS.
    SEMILLAS=$(python3 -c "import random; print(*random.sample(range(1, 1000000), $REPETICIONES))")

elif [[ "$SEED_ARG" == *,* ]]; then
    MODO="lista"
    SEMILLAS=$(printf '%s' "$SEED_ARG" | tr ',' ' ')
    n=$(printf '%s\n' $SEMILLAS | grep -c .)
    if [ "$n" -ne "$REPETICIONES" ]; then
        echo "ERROR: --seed trae $n semillas pero se van a correr $REPETICIONES repeticiones." >&2
        echo "       Pasa $REPETICIONES separadas por coma, o ajusta --repeticiones $n." >&2
        exit 1
    fi
    for s in $SEMILLAS; do
        case "$s" in ''|*[!0-9]*) echo "ERROR: '$s' no es un entero." >&2; exit 1 ;; esac
    done

else
    case "$SEED_ARG" in
        ''|*[!0-9]*) echo "ERROR: --seed espera un entero, una lista separada por comas, o 'random'; no '$SEED_ARG'" >&2; exit 1 ;;
    esac
    MODO="fija"
    SEMILLAS=$(for _ in $(seq "$REPETICIONES"); do printf '%s ' "$SEED_ARG"; done)
fi

TANDA="${PREFIJO}_$(date +%Y%m%d_%H%M%S)"
LOGS="logs/bayes"
mkdir -p "$LOGS"
printf '%s\n' $SEMILLAS > "$LOGS/${TANDA}_semillas.txt"

[ -x ./Optimizer_3.1_FV/mineplan ] || echo "AVISO: falta Optimizer_3.1_FV/mineplan. Corre ./build_linux.sh" >&2

echo "### tanda        : $TANDA"
echo "### semillas     : $SEMILLAS   ($MODO)"
echo "###                -> $LOGS/${TANDA}_semillas.txt"
echo "### repeticiones : $REPETICIONES   ·   trials: $TRIALS   ·   escenarios: $ESCENARIOS"
echo "### corridas     : 4 metodos x $REPETICIONES repeticiones = $((4 * REPETICIONES))"

# Con una semilla fija, cada repeticion es la MISMA corrida: los cuatro
# algoritmos son deterministas a semilla dada y mineplan devuelve el mismo NPV
# para la misma secuencia a escenarios fijos. Sirve para reproducir una corrida
# concreta, no para medir dispersion: la desviacion estandar saldria 0 y no
# significaria que el metodo es estable.
if [ "$MODO" = "fija" ] && [ "$REPETICIONES" -gt 1 ]; then
    echo "###"
    echo "### AVISO: una sola semilla repetida $REPETICIONES veces da $REPETICIONES corridas IDENTICAS."
    echo "###        Los cuatro metodos son deterministas a semilla fija. La desviacion"
    echo "###        estandar va a dar 0, y eso NO quiere decir que el metodo sea estable."
    echo "###        Para medir dispersion usa --seed random o una lista de semillas distintas."
fi
echo

ok=0; fallos=0; i=0
declare -A VISTAS=()
for SEED in $SEMILLAS; do
    i=$((i + 1))
    # Los CSV se abren en modo "w": dos corridas con el mismo run-id se
    # pisarian. Con semillas repetidas se desempata con el numero de
    # repeticion.
    RUN_ID="${PREFIJO}_s$SEED"
    if [ -n "${VISTAS[$SEED]:-}" ]; then
        RUN_ID="${PREFIJO}_s${SEED}_r${i}"
    fi
    VISTAS[$SEED]=1

    echo "######## repeticion $i/$REPETICIONES  semilla $SEED  ($(date '+%F %T'))"

    for METODO in bo_gp combo smac_directo tpe_directo; do
        case "$METODO" in
            # combo en exhaustive, no en su default local: asi su adquisicion
            # es comparable con la de bo_gp, que evalua EI sobre todas las
            # candidatas validas. Es tambien lo que usa run_test.sh run_all.
            combo) POS=("$TRIALS" "$SEED" "$N0" exhaustive) ;;
            bo_gp) POS=("$TRIALS" "$SEED" "$N0") ;;
            *)     POS=("$TRIALS" "$SEED") ;;
        esac

        # El RUN_ID entero en el nombre, sin quitarle el prefijo: si se le
        # quita, dos tandas con las mismas semillas y distinto prefijo se
        # pisan el log aunque los resultados ya esten separados.
        LOG="$LOGS/${RUN_ID}_${METODO}.log"
        desde=$(date +%s)
        # stdout al log y stderr HEREDADO, nunca "2>&1". console_ui.py usa los
        # dos streams a proposito: la vista animada va a stderr (y solo si es
        # un terminal) y una linea limpia sin codigos de color por corrida va a
        # stdout. Fusionarlos deja el log lleno de ANSI y, peor, apaga la
        # vista: al redirigir stderr a un archivo sys.stderr.isatty() da falso.
        if ./run_test.sh "$METODO" "${POS[@]}" \
               --scenarios "$ESCENARIOS" --run-id "$RUN_ID" > "$LOG"; then
            VPN=$(grep -oE '^NPV: .*' "$LOG" | tail -1 | cut -d' ' -f2-)
            echo "    $METODO  OK  $(( $(date +%s) - desde ))s  NPV=${VPN:-?}"
            ok=$((ok + 1))
        else
            echo "    $METODO  FALLO  $(( $(date +%s) - desde ))s  -> $LOG"
            fallos=$((fallos + 1))
        fi
    done
done

echo
echo "### terminado: $ok correctas, $fallos con fallo"
echo "### resultados: resultados/runs/${PREFIJO}_s<semilla>/"
echo "### logs      : $LOGS/"
[ "$fallos" -eq 0 ] || exit 1
