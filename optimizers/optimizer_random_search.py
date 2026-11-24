#!/usr/bin/env python3
"""Random Search (linea base).

Muestrea UNIFORMEMENTE y SIN REEMPLAZO del conjunto de secuencias validas
(capacity_problem.valid_sequences()): se enumeran todas, se permutan con la
semilla y se evaluan las primeras `--trials`.

Por que uniforme, y no el camino aleatorio no-decreciente que se usaba
antes (en cada periodo, elegir al azar entre quedarse o subir): ese camino
NO muestrea uniformemente el espacio valido. Como una vez que sube no puede
bajar, los niveles altos lo absorben: medido sobre 200.000 sorteos con base
ID3 (9 elegibles, 1287 validas), (ID11,ID11,ID11,ID11,ID11) salia el 11% de
las veces y (ID3,ID3,ID3,ID3,ID6) el 0,0005% -- una razon de 22.000x. Sin
capacidad previa, que es el default actual (11 elegibles, 3003 validas), el
sesgo es del mismo tipo y algo menor: 9,2% contra 0,001%, razon 9.164x. Eso
daba dos problemas para usarlo como linea base:

  1. "Random search" en la literatura (Bergstra & Bengio, 2012) es muestreo
     uniforme del espacio de busqueda; un camino sesgado es otra cosa.
  2. El sesgo FAVORECE a la linea base en este problema: concentra el
     presupuesto en los niveles altos de capacidad, que es donde esta el
     optimo, asi que ganaba por construccion y no por merito del azar.

Ademas, la linea base del estudio piloto (analysis/pilot_optimizers.py)
siempre fue uniforme sin reemplazo: con esto las dos son el mismo algoritmo
y sus resultados son comparables entre si.

`--trials` cuenta secuencias distintas, igual que en los otros cinco
optimizadores (el muestreo sin reemplazo lo garantiza por construccion).

Uso:
    python3 optimizers/optimizer_random_search.py --trials 50 --seed 0
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp


def sample_sequences(sequences, n: int, seed: int) -> "list[tuple[str, ...]]":
    """`n` secuencias distintas, uniformemente al azar y sin reemplazo.
    Determinista dada la semilla, e invariante a permutar las filas de
    Ejemplo.csv porque `sequences` llega en el orden canonico de
    valid_sequences()."""
    order = [tuple(s) for s in sequences]
    random.Random(seed).shuffle(order)
    return order[:n]


def main() -> int:
    args = cp.cli_parser(
        "Random Search (muestreo uniforme sin reemplazo) sobre la secuencia de capacidad.",
        trials_default=50,
    ).parse_args()

    with cp.RealRun("random_search", args, title="Random Search") as run:
        sequences = run.valid_sequences()
        print(f"Secuencias validas totales: {len(sequences)}")

        chosen = sample_sequences(sequences, args.trials, args.seed)
        if len(chosen) < args.trials:
            print(
                f"Advertencia: se pidieron {args.trials} secuencias pero solo "
                f"existen {len(sequences)} validas.",
                file=sys.stderr,
            )

        best_npv = None
        best_sequence = None
        for sequence in chosen:
            npv = run.objective_fn(sequence)
            if best_npv is None or npv > best_npv:
                best_npv, best_sequence = npv, sequence

        run.report(best_sequence, best_npv, n_evaluated=len(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
