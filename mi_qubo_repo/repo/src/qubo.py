"""
QUBO matrix construction for MI-QUBO feature selection.

Implements manuscript Section 3.4:
  Q = -I + R + α_l L

  Diagonal:    Q_ii = -I(x_i; y) + α_l
  Off-diagonal: Q_ij = I(x_i; x_j)  (i != j)
  Cardinality:  L_ii = 1 (linear penalty on selected features)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import config


@dataclass
class QUBOResult:
    """Container for a constructed QUBO matrix and metadata."""

    Q: np.ndarray
    relevance: np.ndarray
    redundancy: np.ndarray
    alpha_l: float
    k: Optional[int]
    feature_names: list[str]
    solution: Optional[np.ndarray] = None
    energy: Optional[float] = None
    objective_j: Optional[float] = None

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


@dataclass
class CardinalityQUBOBundle:
    """Tuned QUBO and solver output for a fixed cardinality k."""

    k: int
    alpha_l: float
    Q: np.ndarray
    solution: np.ndarray
    energy: float
    objective_j: float
    feature_names: list[str]


def load_mi_matrices(
    mi_dir: Optional[Path | str] = None,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Load Phase 2 MI arrays from disk."""
    path = config.MI_DIR if mi_dir is None else Path(mi_dir)
    relevance = np.load(path / "feature_target_mi_discrete.npy")
    redundancy = np.load(path / "pairwise_mi_discrete.npy")

    with open(path / "mi_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    feature_names = metadata["feature_names"]

    return relevance, redundancy, feature_names


def compute_objective_j(
    x: np.ndarray,
    relevance: np.ndarray,
    redundancy: np.ndarray,
) -> float:
    """
    Compute J(S) = Σ I(x_i; y) - Σ_{i<j} I(x_i; x_j) for binary vector x.

    This is the information-theoretic objective from manuscript Section 2.4.
    """
    selected = np.where(x.astype(bool))[0]
    if len(selected) == 0:
        return 0.0

    rel_term = float(np.sum(relevance[selected]))
    red_term = 0.0
    for i, j in combinations(selected, 2):
        red_term += redundancy[i, j]

    return rel_term - red_term


def qubo_energy(
    Q: np.ndarray,
    x: np.ndarray,
) -> float:
    """
    Compute QUBO energy E(x) = Σ_i Q_ii x_i + Σ_{i<j} Q_ij x_i x_j.

    Off-diagonal terms are counted once (upper-triangle convention).
    """
    x = x.astype(float)
    energy = float(np.dot(np.diag(Q), x))
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            energy += Q[i, j] * x[i] * x[j]
    return energy


def build_qubo_matrix(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    alpha_l: float = 0.0,
) -> np.ndarray:
    """
    Build the 8×8 QUBO matrix from MI components.

    Parameters
    ----------
    relevance : array (n,)
        Feature-target MI values I(x_i; y).
    redundancy : array (n, n)
        Pairwise MI matrix; off-diagonal entries used as penalties.
    alpha_l : float
        Cardinality penalty coefficient (L_ii = 1).

    Returns
    -------
    Q : array (n, n)
        QUBO matrix with Q_ii = -I(x_i;y) + α_l and Q_ij = I(x_i;x_j).
    """
    n = len(relevance)
    Q = np.zeros((n, n), dtype=float)

    for i in range(n):
        Q[i, i] = -relevance[i] + alpha_l

    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] = redundancy[i, j]
            Q[j, i] = redundancy[i, j]

    return Q


def build_qubo_result(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    feature_names: list[str],
    alpha_l: float = 0.0,
    k: Optional[int] = None,
) -> QUBOResult:
    """Construct QUBOResult with computed Q matrix."""
    Q = build_qubo_matrix(relevance, redundancy, alpha_l)
    return QUBOResult(
        Q=Q,
        relevance=relevance,
        redundancy=redundancy,
        alpha_l=alpha_l,
        k=k,
        feature_names=list(feature_names),
    )


def exhaustive_optimal_subset(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, float]:
    """
    Find the subset of exactly k features maximising J(S) via brute force.

    Returns (binary vector, J(S)).
    """
    n = len(relevance)
    best_x = None
    best_j = -np.inf

    for subset in combinations(range(n), k):
        x = np.zeros(n, dtype=int)
        x[list(subset)] = 1
        j_val = compute_objective_j(x, relevance, redundancy)
        if j_val > best_j:
            best_j = j_val
            best_x = x.copy()

    return best_x, float(best_j)


def exhaustive_min_energy(
    Q: np.ndarray,
    k: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Find binary vector minimising QUBO energy (optionally with |S| = k).

    Searches all 2^n subsets (n=8 → 256, trivial).
    """
    n = Q.shape[0]
    best_x = None
    best_energy = np.inf

    for bits in range(1 << n):
        x = np.array([(bits >> i) & 1 for i in range(n)], dtype=int)
        if k is not None and x.sum() != k:
            continue
        energy = qubo_energy(Q, x)
        if energy < best_energy:
            best_energy = energy
            best_x = x.copy()

    if best_x is None:
        raise ValueError(f"No subset found with cardinality k={k}")

    return best_x, float(best_energy)


def verify_energy_objective_consistency(
    Q: np.ndarray,
    x: np.ndarray,
    relevance: np.ndarray,
    redundancy: np.ndarray,
    alpha_l: float,
    tol: float = 1e-9,
) -> bool:
    """Check E(x) = -J(x) + alpha_l * |x|_0."""
    j_val = compute_objective_j(x, relevance, redundancy)
    expected = -j_val + alpha_l * int(x.sum())
    return abs(qubo_energy(Q, x) - expected) < tol


def tune_alpha_l(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
    alpha_init: float = 0.0,
    alpha_increase: float = config.ALPHA_L_INCREASE,
    alpha_decrease: float = config.ALPHA_L_DECREASE,
    max_iterations: int = 200,
) -> Tuple[float, np.ndarray, float]:
    """
    Tune α_l deterministically per manuscript Section 3.4.

    Uses exhaustive energy minimisation as the solver (validation stand-in
    for quantum annealing in Phase 4). Adjusts α_l until the minimum-energy
    solution has exactly k selected features.

    Returns (alpha_l, binary solution, energy).
    """
    alpha_l = alpha_init
    n = len(relevance)

    for _ in range(max_iterations):
        Q = build_qubo_matrix(relevance, redundancy, alpha_l)
        x, energy = exhaustive_min_energy(Q, k=None)
        cardinality = int(x.sum())

        if cardinality == k:
            return alpha_l, x, energy
        if cardinality > k:
            alpha_l += alpha_increase
        else:
            alpha_l = max(0.0, alpha_l - alpha_decrease)

    # Fallback: constrain search to cardinality k
    Q = build_qubo_matrix(relevance, redundancy, alpha_l)
    x, energy = exhaustive_min_energy(Q, k=k)
    return alpha_l, x, energy


def selected_feature_names(
    x: np.ndarray,
    feature_names: list[str],
) -> List[str]:
    """Return names of selected features."""
    return [feature_names[i] for i in range(len(x)) if x[i] == 1]


def build_cardinality_qubo(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    feature_names: list[str],
    k: int,
) -> CardinalityQUBOBundle:
    """Build tuned QUBO and exhaustive reference solution for cardinality k."""
    alpha_l, x, energy = tune_alpha_l(relevance, redundancy, k)
    Q = build_qubo_matrix(relevance, redundancy, alpha_l)
    j_val = compute_objective_j(x, relevance, redundancy)
    return CardinalityQUBOBundle(
        k=k,
        alpha_l=alpha_l,
        Q=Q,
        solution=x,
        energy=energy,
        objective_j=j_val,
        feature_names=list(feature_names),
    )


def load_qubo_metadata(qubo_dir: Optional[Path | str] = None) -> dict:
    """Load Phase 3 QUBO metadata JSON."""
    path = config.QUBO_DIR if qubo_dir is None else Path(qubo_dir)
    with open(path / "qubo_metadata.json", encoding="utf-8") as f:
        return json.load(f)


def load_cardinality_bundles_from_disk(
    qubo_dir: Optional[Path | str] = None,
) -> Dict[int, CardinalityQUBOBundle]:
    """Load tuned QUBO matrices and reference solutions saved in Phase 3."""
    path = config.QUBO_DIR if qubo_dir is None else Path(qubo_dir)
    metadata = load_qubo_metadata(path)
    feature_names = metadata["feature_names"]
    bundles: Dict[int, CardinalityQUBOBundle] = {}

    for k_str, info in metadata["bundles"].items():
        k = int(k_str)
        alpha_l = float(info["alpha_l"])
        q_path = next(path.glob(f"Q_k{k}_alpha*.npy"))
        Q = np.load(q_path)
        solution = np.array(info["solution_vector"], dtype=int)
        bundles[k] = CardinalityQUBOBundle(
            k=k,
            alpha_l=alpha_l,
            Q=Q,
            solution=solution,
            energy=float(info["energy"]),
            objective_j=float(info["objective_j"]),
            feature_names=feature_names,
        )

    return bundles


def build_all_cardinality_qubos(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    feature_names: list[str],
    k_values: Optional[list[int]] = None,
) -> Dict[int, CardinalityQUBOBundle]:
    """Build tuned QUBO matrices for each target cardinality k."""
    k_values = k_values or config.CARDINALITY_K_VALUES
    return {
        k: build_cardinality_qubo(relevance, redundancy, feature_names, k)
        for k in k_values
    }
