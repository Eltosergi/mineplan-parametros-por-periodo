#!/usr/bin/env bash
# Comprueba que el servidor esta listo ANTES de reservar 50 horas.
#
#   ./experimentos/preflight.sh
#
# Hace una corrida real y chica de mineplan para medir el tiempo por
# evaluacion EN ESTA MAQUINA y proyectar cuanto durara la tanda. Limpia
# despues de si: todo lo que crea lleva el prefijo preflight_.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# La configuracion se LEE de prueba_finde.py. Tenerla duplicada aca hacia
# que el preflight proyectara una tanda distinta de la que se iba a correr
# (proyectaba 6 escenarios x 60 semillas cuando ya eran 7 x 50).
eval "$(python3 - <<'EOF'
import importlib.util
s = importlib.util.spec_from_file_location("pf", "experimentos/prueba_finde.py")
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
esc = len(m.ESCENARIOS_BASE) + m.N_EXTRA
print(f"ESC={esc}")
print(f"VALIDAS={m.VALIDAS}")
print(f"SEMILLAS={m.N_SEMILLAS}")
print(f"TRIALS={m.TRIALS}")
print(f"EV_ENUM={esc * m.VALIDAS}")
print(f"EV_BUSQ={esc * 2 * m.N_SEMILLAS * m.TRIALS}")
EOF
)"

# Tiempos de referencia, medidos sobre 25.200 evaluaciones reales guardadas
# en resultados/corridas.db. Son TRES y no uno porque el tiempo de
# evaluacion crece con la capacidad (1,61 s en el nivel 1, 3,47 s en el 10):
#   S_K2    las 6 secuencias de la rejilla k=2, que es lo que mide el paso 7
#   S_ENUM  el espacio entero, que es lo que recorre la fase 1
#   S_BUSQ  la zona de capacidad alta, donde se concentran TPE y Random
# El paso 7 mide S_K2 en ESTA maquina y de ahi sale el factor de velocidad
# con el que se escalan los otros dos. Proyectar la tanda entera al ritmo de
# k=2 la subestimaba en un 19 %.
S_K2_REF=2.461
S_ENUM_REF=3.049
S_BUSQ_REF=3.356
fallos=0
ok()    { printf "  \033[32mOK\033[0m    %s\n" "$1"; }
mal()   { printf "  \033[31mFALLA\033[0m %s\n" "$1"; fallos=$((fallos+1)); }
aviso() { printf "  \033[33mAVISO\033[0m %s\n" "$1"; }

echo "=== 1. Repositorio"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 && ok "es un repo git" || mal "no es un repo git"
# GIT_TERMINAL_PROMPT=0: sin esto, un remoto por HTTPS sin credenciales
# cacheadas se queda pidiendo usuario y contrasena, y un chequeo previo no
# tiene por que bloquear. Si no puede consultar, lo dice y sigue.
if GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>/dev/null; then
    tras=$(git rev-list --count HEAD..origin/main 2>/dev/null || echo "?")
    [ "$tras" = "0" ] && ok "al dia con origin/main" \
        || aviso "$tras commits por detras: haz git pull"
else
    aviso "no se pudo consultar origin (sin red o sin credenciales): haz git pull a mano"
fi
[ -f experimentos/prueba_finde.sh ] && ok "existe experimentos/prueba_finde.sh" \
    || mal "falta experimentos/prueba_finde.sh (haz git pull)"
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
seg = float('$seg')
factor = seg / $S_K2_REF          # >1 = esta maquina es mas lenta
s_enum, s_busq = $S_ENUM_REF * factor, $S_BUSQ_REF * factor
h_enum = $EV_ENUM * s_enum / 3600
h_busq = $EV_BUSQ * s_busq / 3600
ev, h = $EV_ENUM + $EV_BUSQ, h_enum + h_busq
print(f'  \033[36mVELOCIDAD\033[0m  esta maquina {factor:.3f}x la de referencia '
      f'({seg:.2f} s vs {$S_K2_REF} s en la rejilla k=2)')
print(f'  \033[36mPROYECCION\033[0m fase 1  {$EV_ENUM:,} eval x {s_enum:.2f} s = {h_enum:5.1f} h'.replace(',','.'))
print(f'  \033[36m          \033[0m fase 2  {$EV_BUSQ:,} eval x {s_busq:.2f} s = {h_busq:5.1f} h'.replace(',','.'))
print(f'  \033[36m          \033[0m total   {ev:,} eval            = {h:5.1f} h'.replace(',','.'))
print(f'  \033[32m          \033[0m holgado para el fin de semana' if h <= 55 else
      f'  \033[32m          \033[0m cabe en el fin de semana' if h <= 60 else
      f'  \033[33m  AVISO   \033[0m se pasa de las 60 h: baja --semillas')"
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
    printf "\033[32m### TODO LISTO\033[0m — lanza: screen -S finde  y dentro:  ./experimentos/prueba_finde.sh\n"
else
    printf "\033[31m### %s COMPROBACIONES FALLARON\033[0m — arreglalas antes de lanzar\n" "$fallos"
fi
exit $fallos
