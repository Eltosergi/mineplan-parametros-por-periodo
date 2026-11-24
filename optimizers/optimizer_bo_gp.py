#!/usr/bin/env python3
"""Metodo propuesto: Optimizacion Bayesiana con Proceso Gaussiano (BO-GP) y
transformacion categorica, sobre la secuencia de capacidad.

Garrido-Merchan & Hernandez-Lobato (2020), "Dealing with Categorical and
Integer-valued Variables in Bayesian Optimization with Gaussian
Processes", Neurocomputing 380. Cada secuencia de T IDs se codifica como
T bloques one-hot de largo m (m = IDs elegibles, orden canonico), un
vector en R^(T*m). El GP modela el NPV normalizado con kernel
Matern(nu=2.5) ARD por dimension, mas un ruido chico FIJO (estabilidad
numerica del Cholesky, no ruido real: la evaluacion es determinista a
NumberOfScenarios fijo).

Expected Improvement se evalua exhaustivamente sobre TODAS las secuencias
validas aun no evaluadas: el espacio es finito y chico (1287 en el caso
real), no hace falta optimizar la adquisicion con un metodo aparte.

run_bo_gp() es el algoritmo puro: solo ve objective_fn(secuencia) -> float
a MAXIMIZAR, nunca repite una secuencia (CachedEvaluator) y solo propone
secuencias de valid_sequences.

Uso:
    python3 optimizers/optimizer_bo_gp.py --trials 20 --seed 0 --n0 5
"""
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capacity_problem as cp


def _encoder(eligible_ids: Sequence[str]) -> "tuple[dict[str, int], int]":
    """Indice de cada ID dentro del orden canonico de `eligible_ids` (su
    posicion dentro del bloque one-hot que le corresponde), y m = numero de
    IDs elegibles (largo de cada bloque)."""
    index_of = {id_: i for i, id_ in enumerate(eligible_ids)}
    return index_of, len(eligible_ids)


def _encode_sequence(sequence: Sequence[str], index_of: "dict[str, int]", T: int, m: int) -> "np.ndarray":
    """Codifica una secuencia de T IDs como un vector one-hot de largo T*m:
    un bloque de largo m por periodo, con un 1 en index_of[id_elegido]."""
    vector = np.zeros(T * m)
    for t, id_ in enumerate(sequence):
        vector[t * m + index_of[id_]] = 1.0
    return vector


def _encode_batch(sequences: Sequence[Sequence[str]], index_of: "dict[str, int]", T: int, m: int) -> "np.ndarray":
    return np.array([_encode_sequence(s, index_of, T, m) for s in sequences])


def expected_improvement(mu: "np.ndarray", sigma: "np.ndarray", f_best: float, xi: float = 0.0) -> "np.ndarray":
    """EI de maximizacion: E[max(f(x) - f_best - xi, 0)] bajo
    f(x) ~ N(mu, sigma^2). Devuelve 0 donde sigma es practicamente 0 (sin
    incertidumbre, nada que explorar ahi)."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    with_uncertainty = sigma > 1e-12

    imp = mu - f_best - xi
    z = np.zeros_like(mu)
    z[with_uncertainty] = imp[with_uncertainty] / sigma[with_uncertainty]

    ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(with_uncertainty, ei, 0.0)


def _build_kernel(n_dims: int):
    return (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(n_dims), length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1e-6, noise_level_bounds="fixed")
    )


def run_bo_gp(
    valid_sequences: Sequence[Sequence[str]],
    eligible_ids: Sequence[str],
    T: int,
    objective_fn: Callable[[Sequence[str]], float],
    n0: int,
    seed: int,
    budget: int,
    n_restarts_optimizer: int = 10,
) -> "tuple[list[tuple[str, ...]], list[float], tuple[str, ...], float]":
    """Algoritmo BO-GP puro: no sabe nada de mineplan, Decimal ni CSV, solo
    ve objective_fn(sequence) -> float a MAXIMIZAR. Evalua como maximo
    `budget` secuencias reales en total (n0 del diseno inicial + el resto
    por EI), nunca repite una secuencia (via CachedEvaluator) y solo
    propone secuencias de `valid_sequences` (nada de reparar ni descartar).

    Devuelve (secuencias_evaluadas_en_orden, valores, best_sequence,
    best_value)."""
    valid_sequences = [tuple(s) for s in valid_sequences]
    index_of, m = _encoder(eligible_ids)
    n_dims = T * m

    evaluator = cp.CachedEvaluator(objective_fn)

    design = cp.initial_design(valid_sequences, n0, seed)
    for s in design:
        if evaluator.n_real_evaluations >= budget:
            break
        evaluator.evaluate(s)

    kernel = _build_kernel(n_dims)

    while evaluator.n_real_evaluations < budget:
        evaluated = evaluator.evaluated()
        y = np.array([evaluator.cache[s] for s in evaluated], dtype=float)

        y_mean = y.mean()
        y_std = y.std()
        if y_std < 1e-12:
            y_std = 1.0
        y_norm = (y - y_mean) / y_std

        X = _encode_batch(evaluated, index_of, T, m)

        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=False,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=seed,
        )
        gp.fit(X, y_norm)

        evaluated_set = set(evaluated)
        pending = [s for s in valid_sequences if s not in evaluated_set]
        if not pending:
            break

        X_pending = _encode_batch(pending, index_of, T, m)
        mu, sigma = gp.predict(X_pending, return_std=True)

        ei = expected_improvement(mu, sigma, f_best=float(y_norm.max()))
        next_sequence = pending[int(np.argmax(ei))]
        evaluator.evaluate(next_sequence)

    evaluated = evaluator.evaluated()
    objective_values = [evaluator.cache[s] for s in evaluated]
    best_idx = max(range(len(objective_values)), key=lambda i: objective_values[i])
    return evaluated, objective_values, evaluated[best_idx], objective_values[best_idx]


def _cli_main() -> int:
    parser = cp.cli_parser("BO-GP (Proceso Gaussiano + transformacion categorica) sobre la secuencia de capacidad.")
    parser.add_argument("--n0", type=int, default=5, help="Tamano del diseno inicial (default: 5).")
    args = parser.parse_args()

    if args.n0 > args.trials:
        print(f"Error: --n0 ({args.n0}) no puede ser mayor que --trials ({args.trials})", file=sys.stderr)
        return 1

    with cp.RealRun("bo_gp", args, title="BO-GP") as run:
        sequences = run.valid_sequences()
        print(f"Secuencias validas totales: {len(sequences)}")

        evaluated, _objective_values, best_sequence, best_npv = run_bo_gp(
            valid_sequences=sequences,
            eligible_ids=run.eligible_ids,
            T=run.T,
            objective_fn=run.objective_fn,
            n0=args.n0,
            seed=args.seed,
            budget=args.trials,
        )

        run.report(best_sequence, best_npv, n_evaluated=len(evaluated))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
