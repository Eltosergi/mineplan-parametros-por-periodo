#!/bin/bash

set -e

for i in {1..50}
do
    echo "Ejecutando escenario ${i}..."

    ./mineplan configuration/configuration${i}.txt | tee ${i}_scenarios.txt
    cp sensor/result.txt sensor/result_${i}_scenario.txt
done
