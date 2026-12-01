#!/usr/bin/env bash
# Lanzador de tests/mttpe.py. Ver el encabezado de ese archivo.
#
#   screen -S mttpe
#   ./tests/mttpe.sh
#   (Ctrl-A, D para soltarlo; "screen -r mttpe" para volver)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 tests/mttpe.py "$@"
