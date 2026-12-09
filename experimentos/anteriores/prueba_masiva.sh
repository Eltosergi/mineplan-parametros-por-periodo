#!/usr/bin/env bash
# Lanzador de experimentos/anteriores/prueba_masiva.py. Ver el encabezado de ese archivo.
#
#   screen -S masiva
#   ./experimentos/anteriores/prueba_masiva.sh
#   (Ctrl-A, D para soltarlo)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python3 experimentos/anteriores/prueba_masiva.py "$@"
