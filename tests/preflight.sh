#!/usr/bin/env bash
# Comprueba que el servidor esta listo ANTES de reservar 50 horas.
#
#   ./tests/preflight.sh
#
# Hace una corrida real y chica de mineplan para medir el tiempo por
# evaluacion EN ESTA MAQUINA y proyectar cuanto durara la tanda. Limpia
# despues de si: todo lo que crea lleva el prefijo preflight_.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ESCENARIOS="9 47 64 106 117"
VALIDAS=3003
SEMILLAS=60
TRIALS=60
fallos=0
ok()    { printf "  \033[32mOK\033[0m    %s\n" "$1"; }
mal()   { printf "  \033[31mFALLA\033[0m %s\n" "$1"; fallos=$((fallos+1)); }
aviso() { printf "  \033[33mAVISO\033[0m %s\n" "$1"; }

echo "=== 1. Repositorio"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 && ok "es un repo git" || mal "no es un repo git"
git fetch -q origin 2>/dev/null
tras=$(git rev-list --count HEAD..origin/main 2>/dev/null || echo "?")
[ "$tras" = "0" ] && ok "al dia con origin/main" || aviso "$tras commits por detras: haz git pull"
[ -f tests/prueba_finde.sh ] && ok "existe tests/prueba_finde.sh" || mal "falta tests/prueba_finde.sh (haz git pull)"
sucio=$(git status --porcelain | wc -l | tr -d ' ')
[ "$sucio" = "0" ] && ok "arbol limpio" || aviso "$sucio archivos sin commitear"

echo
echo "=== 2. Binarios"
for b in Optimizer_3.1_FV/mineplan MineFlow/mineflow; do
    [ -x "$b" ] && ok "$b" || mal "$b no existe o no es ejecutable -> ./build_linux.sh"
done
if [ -x Optimizer_3.1_FV/mineplan ] && command -v ldd >/dev/null; then
    ldd Optimizer_3.1_FV/mineplan 2>/dev/null | grep -qi 'gomp\|omp' \
        && ok "OpenMP enlazado" || aviso "sin libgomp: el binario puede ser secuencial"
fi

echo
echo "=== 3. Python y dependencias"
python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' \
    && ok "python3 $(python3 -V 2>&1 | cut -d' ' -f2)" || mal "python3 demasiado viejo (hace falta 3.10+)"
for m in numpy scipy sklearn optuna ConfigSpace smac; do
    python3 -c "import $m" 2>/dev/null && ok "$m" || mal "falta $m -> pip install -r requirements.txt"
done

echo
echo "=== 4. Datos de entrada"
faltan=0
for i in $(seq 0 149); do
    f=$(printf "Optimizer_3.1_FV/mineblocks/realizacion%02d.txt" $i)
    [ -f "$f" ] || faltan=$((faltan+1))
done
[ "$faltan" = "0" ] && ok "las 150 realizaciones geologicas" || mal "faltan $faltan realizaciones"
[ -f Optimizer_3.1_FV/configuration/configuration.txt ] && ok "configuration.txt" || mal "falta configuration.txt"
[ -f Optimizer_3.1_FV/configuration/configuration.txt.lock ] \
    && aviso "hay un .lock: si no corre nada, borralo" || ok "sin candado colgado"

echo
echo "=== 5. Colisiones con los run_id de la tanda"
cho=$(ls resultados/runs 2>/dev/null | grep -cE '^(enum_sc|fds_sc)' || true)
[ "$cho" = "0" ] && ok "ningun enum_* ni fds_* previo" \
    || aviso "ya hay $cho carpetas enum_*/fds_*: la tanda las saltara (es reanudable)"

echo
echo "=== 6. Espacio en disco"
libre=$(df -Pm . | awk 'NR==2{print $4}')
[ "$libre" -gt 500 ] && ok "${libre} MB libres (la tanda necesita ~10 MB)" \
    || mal "solo ${libre} MB libres"

echo
echo "=== 7. Corrida real de mineplan (mide el tiempo en ESTA maquina)"
if [ "$fallos" -gt 0 ]; then
    aviso "se salta: arregla primero lo de arriba"
else
    t0=$(date +%s)
    bash ./run_test.sh gridsearch 6 2 --scenarios 1 --scene-index 9 \
        --run-id preflight_tmp >/tmp/preflight.log 2>&1
    rc=$?; dur=$(( $(date +%s) - t0 ))
    csv=resultados/runs/preflight_tmp/resultados_gridsearch.csv
    if [ "$rc" -eq 0 ] && [ -f "$csv" ]; then
        n=$(( $(grep -c '' "$csv") - 1 ))
        seg=$(python3 -c "
import csv
v=[float(r['wall_time_s']) for r in csv.DictReader(open('$csv'))]
print(f'{sum(v)/len(v):.2f}')")
        ok "mineplan corre: $n evaluaciones en ${dur}s"
        ok "tiempo por evaluacion en esta maquina: ${seg} s"
        python3 -c "
seg=float('$seg'); ev=6*($VALIDAS + 2*$SEMILLAS*$TRIALS)
h=ev*seg/3600
print(f'  \033[36mPROYECCION\033[0m {ev:,} evaluaciones x {seg} s = {h:.1f} h'.replace(',','.'))
print('  \033[32m          \033[0m cabe en el fin de semana' if h<=57 else
      f'  \033[33m  AVISO   \033[0m se pasa de las 57 h de limite: baja semillas o escenarios')"
    else
        mal "mineplan no completo la corrida de prueba (ver /tmp/preflight.log)"
        tail -3 /tmp/preflight.log | sed 's/^/        /'
    fi
    # limpieza: solo lo que creo este chequeo
    rm -rf resultados/runs/preflight_tmp
    rm -f logs/preflight_tmp* resultados/resultados_gridsearch.csv 2>/dev/null
    git checkout -- Optimizer_3.1_FV/configuration/configuration.txt 2>/dev/null
fi

echo
if [ "$fallos" -eq 0 ]; then
    printf "\033[32m### TODO LISTO\033[0m — lanza: screen -S finde  y dentro:  ./tests/prueba_finde.sh\n"
else
    printf "\033[31m### %s COMPROBACIONES FALLARON\033[0m — arreglalas antes de lanzar\n" "$fallos"
fi
exit $fallos
