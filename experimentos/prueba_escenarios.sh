#!/usr/bin/env bash
# Lanzador de experimentos/prueba_escenarios.py
#
# Uso:
#   ./experimentos/prueba_escenarios.sh
#   ./experimentos/prueba_escenarios.sh --scenes 1,5,10,20,30
#   ./experimentos/prueba_escenarios.sh --seeds 7,42,123,456,789,1000,2000,3000,4000,5000
#   ./experimentos/prueba_escenarios.sh --trials 20 --scenes 0,1,2,3,4
#
#   nohup ./experimentos/prueba_escenarios.sh > escenarios.out 2>&1 &
#   tail -f escenarios.out
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 experimentos/prueba_escenarios.py "$@"
