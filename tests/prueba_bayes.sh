#!/usr/bin/env bash
# Lanzador de tests/prueba_bayes.py
#
# Uso:
#   ./tests/prueba_bayes.sh                                    5 rep., semillas y escenas aleatorias
#   ./tests/prueba_bayes.sh --seed 42                          semilla fija, escena 0
#   ./tests/prueba_bayes.sh --seed 1,2,3,4,5                  lista de semillas, escena 0
#
#   # Escenas aleatorias (una diferente por repeticion):
#   ./tests/prueba_bayes.sh --randomScene --repeticiones 20
#   ./tests/prueba_bayes.sh --randomScene --repeticiones 20 --CantScene 100
#   ./tests/prueba_bayes.sh --randomScene --repeticiones 20 --seed random
#
#   nohup ./tests/prueba_bayes.sh --randomScene --repeticiones 20 > bayes.out 2>&1 &
#   tail -f bayes.out
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 tests/prueba_bayes.py "$@"
