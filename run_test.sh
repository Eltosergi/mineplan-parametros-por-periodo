#!/bin/bash
# Dispatcher unificado de las pruebas de optimizadores (reemplaza los diez
# scripts run_testN_*.sh que habia antes, uno por prueba).
#
# OJO, son dos cosas distintas:
#   TRIALS      = cuantas SECUENCIAS se prueban (cuantas corridas de mineplan).
#   --scenarios = NumberOfScenarios, cuantas realizaciones geologicas promedia
#                 CADA corrida. Es el valor que sale en la columna
#                 number_of_scenarios del CSV de resultados.
# El valor de NumberOfScenarios que tenga configuration/configuration.txt NO se usa durante
# una corrida de optimizador: el optimizador lo sobreescribe con --scenarios
# (default 1) y restaura el archivo al terminar. Para correr con 50
# escenarios hay que pasar el flag explicitamente.
#
# Uso:
#   ./run_test.sh <prueba> [posicionales...] [--flags...]
#
# run_all acepta un flag propio (no se pasa a Python):
#   --skip a,b     deja optimizadores fuera de la tanda
#
#   ./run_test.sh run_all 50 0 5 --scenarios 50
#   ./run_test.sh run_all 50 0 5 --scenarios 50 --skip mcs
#
# Cualquier flag extra (empieza con "-") se pasa tal cual al script de
# Python, asi que --scenarios, --h-column, --base-id, etc. funcionan:
#   ./run_test.sh tpe 50 0 --scenarios 50
#   ./run_test.sh combo --scenarios 50 --acq-mode exhaustive
#
# Pruebas:
#   run_all        [TRIALS=50] [SEED=0] [N0=5]         -> los 7 optimizadores en secuencia
#
# Sobre Optuna (optimizers/optimizer_optuna.py --sampler X), un solo bucle
# ask/tell para todos; el metodo es el sampler:
#   random_search  [TRIALS=50] [SEED=0]                -> --sampler random
#   tpe            [TRIALS=20] [SEED=0]                -> --sampler tpe
#   smac           [TRIALS=20] [SEED=0]                -> --sampler smac   (SMAC3 via OptunaHub)
#   gp             [TRIALS=20] [SEED=0] [N0=5]         -> --sampler gp     (necesita PyTorch)
#
# Implementaciones propias, sin equivalente en Optuna:
#   gridsearch     [TRIALS=50] [LEVELS=auto]           -> optimizers/optimizer_gridsearch.py
#   mcs            [TRIALS=50]                         -> optimizers/optimizer_mcs.py
#   bo_gp          [TRIALS=20] [SEED=0] [N0=5]         -> optimizers/optimizer_bo_gp.py
#   combo          [TRIALS=20] [SEED=0] [N0=5] [ACQ_MODE=local] -> optimizers/optimizer_combo.py
#
# Las de antes de unificar, para poder comparar encoding contra encoding
# (no entran en run_all):
#   smac_directo   [TRIALS=20] [SEED=0]                -> optimizer_smac.py (SMAC3 directo,
#                                                         ConfigSpace con forbidden clauses,
#                                                         exacto sobre las 1287 validas)
#   tpe_directo    [TRIALS=20] [SEED=0]                -> optimizer_tpe.py
#   random_directo [TRIALS=50] [SEED=0]                -> optimizer_random_search.py
#
# run_all corre, con los MISMOS parametros para todos (COMBO en exhaustive):
#   random_search -> gridsearch -> smac -> combo -> bo_gp -> tpe -> mcs
# y deja una carpeta por ejecucion, con fecha, hora e ID, en DOS lugares con
# el mismo nombre para poder cruzarlos:
#   logs/<AAAAMMDD>_<HHMMSS>_id<PID>/
#       00_resumen.log      avance, duracion y codigo de salida de cada uno
#       <optimizador>.log   solo la salida del optimizador
#   resultados/runs/<mismo id>/
#       resultados_<optimizador>.csv  y  metadata_<optimizador>.json
#
# Requiere los binarios compilados (./build_linux.sh): este dispatcher corre
# los optimizadores de Python, que a su vez corren Optimizer_3.1_FV/mineplan.
# Si un optimizador falla, los siguientes siguen corriendo.
#
# Para DETENER una tanda que quedo en background no alcanza con matar el PID
# del id: eso mata solo este script, y el python3/mineplan en curso siguen
# vivos reescribiendo configuration.txt. Hay que matar el grupo de procesos:
#   kill -- -<PGID>        (PGID: ps -o pgid= -p <pid de run_test.sh>)
#   pkill -f optimizer_    (alternativa directa)
# Mientras una corrida este viva existe
# Optimizer_3.1_FV/configuration/configuration.txt.lock, que impide que otra
# arranque en paralelo y corrompa la configuracion compartida.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PRUEBA="${1:-}"
[ $# -gt 0 ] && shift

# Separa posicionales de flags: en cuanto aparece el primer argumento que
# empieza con "-", todo lo que sigue se considera flag y se reenvia al
# script de Python sin interpretarlo.
POS=()
FLAGS=()
for arg in "$@"; do
    if [ "${#FLAGS[@]}" -gt 0 ]; then
        FLAGS+=("$arg")
    else
        case "$arg" in
            -*) FLAGS+=("$arg") ;;
            *)  POS+=("$arg") ;;
        esac
    fi
done

# "${POS[0]:-50}" da el posicional si vino, o el default; y
# ${FLAGS[@]+"${FLAGS[@]}"} expande el array de flags sin romper con "set -u"
# cuando esta vacio.
case "$PRUEBA" in
    run_all)
        TRIALS="${POS[0]:-50}"
        SEED="${POS[1]:-0}"
        N0="${POS[2]:-5}"

        # ID de esta ejecucion: fecha, hora y PID. El MISMO id va a los logs
        # y a --run-id de los optimizadores, asi que resultados/runs/<id>/
        # queda correlacionado con logs/<id>/.
        #
        # Si el usuario pasa su propio --run-id, se respeta para AMBAS
        # carpetas: pasarlo igual despues del nuestro haria que argparse se
        # quedara con el suyo para los CSV mientras los logs usaban el
        # nuestro, y quedarian descorrelacionados.
        # --skip es de run_all, no de los optimizadores: se saca de FLAGS
        # para no pasarlo a Python (argparse lo rechazaria).
        RUN_ID=""
        SKIP=""
        RESTO=()
        skip_next=0
        for ((i = 0; i < ${#FLAGS[@]}; i++)); do
            if [ "$skip_next" -eq 1 ]; then skip_next=0; continue; fi
            case "${FLAGS[$i]}" in
                --run-id)   RUN_ID="${FLAGS[$((i + 1))]:-}"; RESTO+=("${FLAGS[$i]}" "${FLAGS[$((i + 1))]:-}"); skip_next=1 ;;
                --run-id=*) RUN_ID="${FLAGS[$i]#*=}"; RESTO+=("${FLAGS[$i]}") ;;
                --skip)     SKIP="${FLAGS[$((i + 1))]:-}"; skip_next=1 ;;
                --skip=*)   SKIP="${FLAGS[$i]#*=}" ;;
                *)          RESTO+=("${FLAGS[$i]}") ;;
            esac
        done
        FLAGS=(${RESTO[@]+"${RESTO[@]}"})
        if [ -n "$RUN_ID" ]; then
            # Ya viene en FLAGS; no hay que volver a pasarlo a los hijos.
            RUN_ID_ARGS=()
        else
            RUN_ID="$(date +%Y%m%d)_$(date +%H%M%S)_id$$"
            RUN_ID_ARGS=(--run-id "$RUN_ID")
        fi
        RUN_DIR="logs/$RUN_ID"
        mkdir -p "$RUN_DIR"
        RESUMEN="$RUN_DIR/00_resumen.log"

        anotar() { echo "$*" | tee -a "$RESUMEN"; }

        # Mismos parametros para todos; cada metodo recibe solo los
        # posicionales que su caso entiende. COMBO va en exhaustive.
        TODOS=(
            "random_search:$TRIALS $SEED"
            "gridsearch:$TRIALS"
            "smac:$TRIALS $SEED"
            "combo:$TRIALS $SEED $N0 exhaustive"
            "bo_gp:$TRIALS $SEED $N0"
            "tpe:$TRIALS $SEED"
            "mcs:$TRIALS"
        )
        # "gp" no entra por defecto: el GPSampler de Optuna necesita PyTorch,
        # y bo_gp ya cubre BO con proceso gaussiano sin esa dependencia.
        CASOS=()
        OMITIDOS=()
        for caso in "${TODOS[@]}"; do
            m="${caso%%:*}"
            # --skip acepta una lista separada por comas: --skip mcs,tpe
            if [[ ",$SKIP," == *",$m,"* ]]; then
                OMITIDOS+=("$m")
            else
                CASOS+=("$caso")
            fi
        done
        if [ "${#CASOS[@]}" -eq 0 ]; then
            echo "Error: --skip '$SKIP' omite todos los optimizadores." >&2
            exit 1
        fi

        anotar "Ejecucion $RUN_ID  inicio $(date '+%F %T')"
        anotar "Parametros: TRIALS=$TRIALS SEED=$SEED N0=$N0 ${FLAGS[@]+${FLAGS[@]}}"
        anotar "Orden: $(IFS=' -> '; printf '%s' "$(for c in "${CASOS[@]}"; do printf '%s -> ' "${c%%:*}"; done)" | sed 's/ -> $//')"
        [ "${#OMITIDOS[@]}" -gt 0 ] && anotar "Omitidos (--skip): ${OMITIDOS[*]}"
        anotar "Logs:       $RUN_DIR/"
        anotar "Resultados: resultados/runs/$RUN_ID/"
        anotar ""

        fallos=0
        for caso in "${CASOS[@]}"; do
            metodo="${caso%%:*}"
            posicionales="${caso#*:}"
            desde=$(date +%s)
            anotar "--- $metodo  inicio $(date '+%F %T')"

            # Sin tee aqui: asi $? es el codigo real del optimizador. El
            # stdout de mineplan ya viene filtrado por executer.py, asi
            # que este log queda solo con la salida del optimizador.
            # stdout al log (lineas limpias, sin colores); stderr al
            # terminal, que es donde se pinta la vista animada. Por eso NO
            # se usa 2>&1: fusionarlos llenaria el log de codigos ANSI y
            # dejaria la pantalla sin animacion.
            set +e
            "$0" "$metodo" $posicionales ${RUN_ID_ARGS[@]+"${RUN_ID_ARGS[@]}"} ${FLAGS[@]+"${FLAGS[@]}"} > "$RUN_DIR/$metodo.log"
            estado=$?
            set -e

            duracion=$(( $(date +%s) - desde ))
            if [ "$estado" -eq 0 ]; then
                anotar "    $metodo OK     ${duracion}s"
            else
                anotar "    $metodo FALLO (exit $estado)  ${duracion}s  ->  $RUN_DIR/$metodo.log"
                fallos=$((fallos + 1))
            fi
        done

        anotar ""
        if [ "$fallos" -eq 0 ]; then
            anotar "Ejecucion $RUN_ID terminada OK $(date '+%F %T')"
        else
            anotar "Ejecucion $RUN_ID terminada con $fallos fallo(s) $(date '+%F %T')"
        fi
        exit "$fallos"
        ;;
    random_search)
        python3 optimizers/optimizer_optuna.py --sampler random --name random_search \
            --trials "${POS[0]:-50}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    gridsearch)
        python3 optimizers/optimizer_gridsearch.py \
            --trials "${POS[0]:-50}" ${POS[1]:+--levels "${POS[1]}"} ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    mcs)
        python3 optimizers/optimizer_mcs.py \
            --trials "${POS[0]:-50}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    tpe)
        python3 optimizers/optimizer_optuna.py --sampler tpe --name tpe \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    smac)
        python3 optimizers/optimizer_optuna.py --sampler smac --name smac \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    gp)
        python3 optimizers/optimizer_optuna.py --sampler gp --name gp \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" --n0 "${POS[2]:-5}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    smac_directo)
        python3 optimizers/optimizer_smac.py \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    tpe_directo)
        python3 optimizers/optimizer_tpe.py \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    random_directo)
        python3 optimizers/optimizer_random_search.py \
            --trials "${POS[0]:-50}" --seed "${POS[1]:-0}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    bo_gp)
        python3 optimizers/optimizer_bo_gp.py \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" --n0 "${POS[2]:-5}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    combo)
        python3 optimizers/optimizer_combo.py \
            --trials "${POS[0]:-20}" --seed "${POS[1]:-0}" --n0 "${POS[2]:-5}" \
            --acq-mode "${POS[3]:-local}" ${FLAGS[@]+"${FLAGS[@]}"}
        ;;
    *)
        echo "Uso: $0 <prueba> [posicionales...] [--flags...]" >&2
        echo "Pruebas: run_all random_search gridsearch mcs tpe smac gp bo_gp combo" >&2
        echo "         (de antes de unificar: smac_directo tpe_directo random_directo)" >&2
        echo "Para 50 escenarios: $0 <prueba> <TRIALS> <SEED> --scenarios 50" >&2
        exit 1
        ;;
esac
