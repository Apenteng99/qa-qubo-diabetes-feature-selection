"""
Quantum annealing solvers for MI-QUBO feature selection.

Implements manuscript Section 3.4:
  - D-Wave Advantage via Ocean SDK when credentials are configured
  - Automatic fallback to SimulatedAnnealingSampler
  - 1000 anneals per instance; reject reads with |S| != k
  - Select lowest-energy feasible solution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import dimod
import numpy as np

import config
from src.qubo import CardinalityQUBOBundle, qubo_energy, selected_feature_names


@dataclass
class QASolution:
    """Result from a single cardinality-constrained QUBO solve."""

    k: int
    backend: str
    num_reads: int
    total_reads: int
    valid_reads: int
    alpha_l: float
    solution: np.ndarray
    energy: float
    selected_features: list[str]
    reference_energy: float
    reference_solution: np.ndarray
    matches_reference: bool
    energy_gap: float


def qubo_matrix_to_bqm(Q: np.ndarray) -> dimod.BinaryQuadraticModel:
    """Convert symmetric QUBO matrix to a dimod BinaryQuadraticModel."""
    n = Q.shape[0]
    linear = {i: float(Q[i, i]) for i in range(n)}
    quadratic = {
        (i, j): float(Q[i, j])
        for i in range(n)
        for j in range(i + 1, n)
        if Q[i, j] != 0.0
    }
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def sample_to_vector(sample: dict, n: int) -> np.ndarray:
    """Convert dimod sample dict to binary numpy vector."""
    return np.array([int(sample[i]) for i in range(n)], dtype=int)


def resolve_sampler(
    num_reads: int = config.QA_NUM_READS,
) -> Tuple[Any, str, dict]:
    """
    Resolve quantum or classical annealing backend.

    Returns (sampler, backend_name, backend_info).
    """
    try:
        from dwave.system import DWaveSampler, EmbeddingComposite

        qpu = DWaveSampler()
        _ = qpu.properties
        sampler = EmbeddingComposite(qpu)
        info = {
            "qpu": qpu.solver.name,
            "num_reads": num_reads,
            "annealing_time_us": config.QA_ANNEALING_TIME_US,
        }
        return sampler, "dwave_qpu", info
    except Exception as exc:
        from dwave.samplers import SimulatedAnnealingSampler

        sampler = SimulatedAnnealingSampler()
        info = {
            "fallback_reason": str(exc),
            "num_reads": num_reads,
        }
        return sampler, "simulated_annealing", info


def sample_qubo(
    Q: np.ndarray,
    k: int,
    num_reads: int = config.QA_NUM_READS,
    seed: int = config.RANDOM_SEED,
    sampler: Optional[Any] = None,
    backend: Optional[str] = None,
    max_reads: int = 50000,
) -> Tuple[np.ndarray, float, int, str, int]:
    """
    Sample a cardinality-constrained QUBO and return the best feasible solution.

    Retries with increasing num_reads when no |S|=k samples are observed,
    matching the manuscript rejection workflow.

    Returns (solution, energy, valid_reads, backend_name, total_reads).
    """
    n = Q.shape[0]
    bqm = qubo_matrix_to_bqm(Q)

    if sampler is None or backend is None:
        sampler, backend, _ = resolve_sampler(num_reads=num_reads)

    reads_attempted = 0
    reads_target = num_reads
    best_x = None
    best_energy = np.inf
    total_valid = 0

    while reads_attempted < max_reads:
        batch = min(reads_target, max_reads - reads_attempted)
        sample_kwargs: dict = {"num_reads": batch}
        if backend == "simulated_annealing":
            sample_kwargs["seed"] = seed + reads_attempted

        if backend == "dwave_qpu":
            response = sampler.sample(
                bqm,
                num_reads=batch,
                annealing_time=config.QA_ANNEALING_TIME_US,
            )
        else:
            response = sampler.sample(bqm, **sample_kwargs)

        reads_attempted += batch

        for sample, energy in response.data(["sample", "energy"]):
            x = sample_to_vector(sample, n)
            if int(x.sum()) != k:
                continue
            total_valid += 1
            if energy < best_energy:
                best_energy = float(energy)
                best_x = x.copy()

        if best_x is not None:
            return best_x, best_energy, total_valid, backend, reads_attempted

        reads_target = min(reads_target * 2, max_reads - reads_attempted)
        if reads_target <= 0:
            break

    raise RuntimeError(
        f"No valid samples with cardinality k={k} after {reads_attempted} reads "
        f"(backend={backend})."
    )


def solve_cardinality_qubo(
    bundle: CardinalityQUBOBundle,
    num_reads: int = config.QA_NUM_READS,
    seed: int = config.RANDOM_SEED,
    sampler: Optional[Any] = None,
    backend: Optional[str] = None,
) -> QASolution:
    """Solve one tuned QUBO instance and compare against Phase 3 reference."""
    x, energy, valid_reads, backend_name, total_reads = sample_qubo(
        bundle.Q,
        k=bundle.k,
        num_reads=num_reads,
        seed=seed,
        sampler=sampler,
        backend=backend,
    )

    if backend is None:
        backend = backend_name

    recomputed = qubo_energy(bundle.Q, x)
    selected = selected_feature_names(x, bundle.feature_names)
    matches = np.array_equal(x, bundle.solution)
    gap = float(energy - bundle.energy)

    return QASolution(
        k=bundle.k,
        backend=backend,
        num_reads=num_reads,
        total_reads=total_reads,
        valid_reads=valid_reads,
        alpha_l=bundle.alpha_l,
        solution=x,
        energy=recomputed,
        selected_features=selected,
        reference_energy=bundle.energy,
        reference_solution=bundle.solution.copy(),
        matches_reference=matches,
        energy_gap=gap,
    )


def solve_all_cardinality_qubos(
    bundles: Dict[int, CardinalityQUBOBundle],
    num_reads: int = config.QA_NUM_READS,
    seed: int = config.RANDOM_SEED,
) -> Tuple[Dict[int, QASolution], str, dict]:
    """
    Solve all cardinality QUBOs with a shared backend.

    Returns (solutions_by_k, backend_name, backend_info).
    """
    sampler, backend, backend_info = resolve_sampler(num_reads=num_reads)
    solutions: Dict[int, QASolution] = {}

    for k in sorted(bundles):
        solutions[k] = solve_cardinality_qubo(
            bundles[k],
            num_reads=num_reads,
            seed=seed + k,
            sampler=sampler,
            backend=backend,
        )

    return solutions, backend, backend_info
