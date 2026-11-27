#!/usr/bin/env bash
# Lanzador de tests/prueba_finde.py. Ver el encabezado de ese archivo.
#   screen -S finde
#   ./tests/prueba_finde.sh
#   (Ctrl-A, D para soltarlo; "screen -r finde" para volver)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 tests/prueba_finde.py "$@"
