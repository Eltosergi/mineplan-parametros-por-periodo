#!/usr/bin/env bash
# Lanzador de tests/prueba_masiva.py. Ver el encabezado de ese archivo.
#
#   screen -S masiva
#   ./tests/prueba_masiva.sh
#   (Ctrl-A, D para soltarlo)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 tests/prueba_masiva.py "$@"
