#!/usr/bin/env bash
# Prueba de los optimizadores BAYESIANOS: 5 semillas aleatorias por metodo,
# 20 trials, 1 escenario.
#
#   chmod +x prueba_bayes.sh
#   nohup ./prueba_bayes.sh > bayes.out 2>&1 &
#   tail -f bayes.out
#
# En primer plano (./prueba_bayes.sh) se ve la vista animada de cada
# optimizador, porque stderr sigue siendo el terminal. Con nohup no hay
# terminal, la animacion se desactiva sola y el avance se sigue por las
# lineas de esta tanda en bayes.out.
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

[ -x ./Optimizer_3.1_FV/mineplan ] || echo "AVISO: falta Optimizer_3.1_FV/mineplan. Corre ./build_linux.sh" >&2

# Las semillas se sortean UNA vez y se guardan. Una semilla aleatoria solo
# sirve si queda registrada; si no, la corrida no es reproducible, que es
# justamente para lo que existe la semilla. random.sample las da DISTINTAS
# (sin reemplazo) y es portable: shuf no esta en macOS.
SEMILLAS=$(python3 -c "import random; print(*random.sample(range(1, 1000000), 5))")
TANDA="bayes_$(date +%Y%m%d_%H%M%S)"
LOGS="logs/bayes"

mkdir -p "$LOGS"
printf '%s\n' $SEMILLAS > "$LOGS/${TANDA}_semillas.txt"
echo "### tanda    : $TANDA"
echo "### semillas : $SEMILLAS"
echo "###            -> $LOGS/${TANDA}_semillas.txt"
echo "### corridas : 4 metodos x 5 semillas = 20 (400 evaluaciones de mineplan)"
echo

# --trials cuenta SECUENCIAS DISTINTAS, no rondas del algoritmo: las repetidas
# las sirve la cache sin gastar una corrida real, para que los cuatro metodos
# se comparen con el mismo numero de corridas de mineplan.
TRIALS=20
ESCENARIOS=1
N0=5

ok=0; fallos=0
for SEED in $SEMILLAS; do
    # La semilla va en el --run-id: los CSV se abren en modo "w", asi que sin
    # un run-id por semilla las 5 repeticiones se pisarian el mismo archivo.
    # Los cuatro metodos de UNA semilla si comparten carpeta, que es lo que
    # permite compararlos a semilla fija.
    RUN_ID="bayes_s$SEED"
    echo "######## semilla $SEED  ($(date '+%F %T'))"

    for METODO in bo_gp combo smac_directo tpe_directo; do
        case "$METODO" in
            # combo en exhaustive, no en su default local: asi su adquisicion
            # es comparable con la de bo_gp, que evalua EI sobre todas las
            # candidatas validas. Es tambien lo que usa run_test.sh run_all.
            combo) POS=("$TRIALS" "$SEED" "$N0" exhaustive) ;;
            bo_gp) POS=("$TRIALS" "$SEED" "$N0") ;;
            *)     POS=("$TRIALS" "$SEED") ;;
        esac

        LOG="$LOGS/${METODO}_s${SEED}.log"
        desde=$(date +%s)
        # stdout al log y stderr HEREDADO, nunca "2>&1". console_ui.py usa los
        # dos streams a proposito: la vista animada va a stderr (y solo si es
        # un terminal), y una linea limpia sin codigos de color por corrida va
        # a stdout. Fusionarlos deja el log lleno de ANSI y, peor, apaga la
        # vista: al redirigir stderr a un archivo sys.stderr.isatty() da falso.
        # Asi, en primer plano se ve la animacion; con nohup, stderr cae en
        # bayes.out. Es el mismo criterio que usa run_test.sh run_all.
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
echo "### resultados: resultados/runs/bayes_s<semilla>/"
echo "### logs      : $LOGS/"
[ "$fallos" -eq 0 ] || exit 1
