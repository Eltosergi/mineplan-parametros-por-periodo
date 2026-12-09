#!/usr/bin/env bash
# Lanzador de experimentos/anteriores/prueba_bayes_py.py
#
# Uso:
#   ./experimentos/anteriores/prueba_bayes_py.sh                                    5 rep., semillas y escenas aleatorias
#   ./experimentos/anteriores/prueba_bayes_py.sh --seed 42                          semilla fija, escena 0
#   ./experimentos/anteriores/prueba_bayes_py.sh --seed 1,2,3,4,5                  lista de semillas, escena 0
#
#   # Escenas aleatorias (una diferente por repeticion):
#   ./experimentos/anteriores/prueba_bayes_py.sh --randomScene --repeticiones 20
#   ./experimentos/anteriores/prueba_bayes_py.sh --randomScene --repeticiones 20 --CantScene 100
#   ./experimentos/anteriores/prueba_bayes_py.sh --randomScene --repeticiones 20 --seed random
#
#   nohup ./experimentos/anteriores/prueba_bayes_py.sh --randomScene --repeticiones 20 > bayes.out 2>&1 &
#   tail -f bayes.out
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python3 experimentos/anteriores/prueba_bayes_py.py "$@"
