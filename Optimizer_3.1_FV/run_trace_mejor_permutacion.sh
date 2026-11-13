#!/bin/bash
set -e

echo "=========================================================="
echo "Compilando traceador exhaustivo de la Mejor Permutacion Fija..."
echo "=========================================================="
g++ -O3 -fopenmp -std=c++14 DataStructures.cpp LoadAndSaveData.cpp ProcessingOptimizer.cpp Optimization.cpp trace_mejor_permutacion.cpp -o trace_mejor_permutacion

echo ""
echo "=========================================================="
echo "Ejecutando trazabilidad exhaustiva sobre configuration1.txt..."
echo "=========================================================="
export OMP_NUM_THREADS=40
./trace_mejor_permutacion configuration/configuration1.txt | tee salida_trace_mejor_permutacion.txt

echo ""
echo "=========================================================="
echo "Trazabilidad finalizada con exito!"
echo "Salida guardada en: salida_trace_mejor_permutacion.txt"
echo "=========================================================="
