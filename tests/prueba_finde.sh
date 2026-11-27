#!/usr/bin/env bash
# Lanzador de tests/prueba_finde.py. Ver el encabezado de ese archivo.
#   tmux new -s finde
#   ./tests/prueba_finde.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 tests/prueba_finde.py "$@"
