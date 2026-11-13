#!/usr/bin/env bash
# Compila los dos programas en Linux: MineFlow y el optimizador (mineplan).
# Uso:  ./build_linux.sh
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT="$RAIZ/Optimizer_3.1_FV"
MF="$RAIZ/MineFlow"

command -v g++ >/dev/null || { echo "ERROR: g++ no esta instalado."; exit 1; }
echo "==> g++: $(g++ --version | head -1)"

# ---------------------------------------------------------------- 1) MineFlow
echo "==> Compilando MineFlow..."
cd "$MF"
g++ -std=c++1z -O3 -DMVD_MINEFLOW_EXE mineflow.cpp -o mineflow
[ -x ./mineflow ] || { echo "ERROR: no se genero MineFlow/mineflow"; exit 1; }
echo "    OK: $MF/mineflow"

# ------------------------------------------------------- 2) Optimizador OpenMP
echo "==> Compilando el optimizador (con OpenMP)..."
cd "$OPT"
# Respalda el binario previo (p.ej. el que venia en la carpeta) antes de pisarlo
if [ -e mineplan ] && [ ! -e mineplan.orig ]; then
    cp -p mineplan mineplan.orig
    echo "    respaldo del binario previo -> mineplan.orig"
fi
g++ -std=c++17 -O2 -fopenmp -I. \
    main.cpp DataStructures.cpp LoadAndSaveData.cpp \
    ProcessingOptimizer.cpp Optimization.cpp \
    -o mineplan
[ -x ./mineplan ] || { echo "ERROR: no se genero mineplan"; exit 1; }
echo "    OK: $OPT/mineplan"

# ----------------------------------------------------------------- 3) Chequeos
# Carpetas de trabajo que el binario necesita y git no versiona si estan vacias
mkdir -p "$OPT/dataForUPL" "$OPT/sensor"
echo "    carpetas de trabajo listas: dataForUPL/, sensor/"

echo "==> Verificando que OpenMP quedo enlazado:"
if ldd ./mineplan | grep -qi 'gomp\|omp'; then
    echo "    OK: $(ldd ./mineplan | grep -i 'gomp\|omp' | head -1 | awk '{print $1}')"
else
    echo "    ADVERTENCIA: no se detecto libgomp. El binario puede ser secuencial."
fi

echo "==> Listo."
ls -la "$MF/mineflow" "$OPT/mineplan"
