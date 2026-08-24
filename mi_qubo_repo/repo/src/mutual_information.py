"""
Mutual information computation for the MI-QUBO feature selection pipeline.

Implements manuscript Section 3.4:
  - Feature-target MI  I(x_i; y)  — primary: discretised training data
  - Pairwise feature MI  I(x_i; x_j)  — primary: discretised + mutual_info_regression
  - Cross-validation estimates on z-score normalised continuous training data
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import mutual_info_score

import config


@dataclass
class MIResults:
    """Container for mutual information matrices and metadata."""

    feature_target_discrete: np.ndarray
    feature_target_continuous: np.ndarray
    pairwise_discrete: np.ndarray
    pairwise_continuous: np.ndarray
    feature_names: list[str]

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def compute_feature_target_mi_discrete(
    X_discretized: np.ndarray,
    y: np.ndarray,
    random_state: int = config.RANDOM_SEED,
) -> np.ndarray:
    """
    Compute I(x_i; y) from discretised training features (primary QUBO estimator).

    Uses sklearn mutual_info_classif with discrete_features=True, which
    estimates MI from empirical joint probability distributions.
    """
    y_arr = np.asarray(y)
    mi = mutual_info_classif(
        X_discretized,
        y_arr,
        discrete_features=True,
        random_state=random_state,
    )
    return mi.astype(float)


def compute_feature_target_mi_continuous(
    X_scaled: np.ndarray,
    y: np.ndarray,
    n_neighbors: int = config.MI_N_NEIGHBORS,
    random_state: int = config.RANDOM_SEED,
) -> np.ndarray:
    """
    Compute I(x_i; y) from z-score normalised continuous features.

    Cross-validation estimator per manuscript Section 3.4.
    """
    y_arr = np.asarray(y)
    mi = mutual_info_classif(
        X_scaled,
        y_arr,
        discrete_features=False,
        n_neighbors=n_neighbors,
        random_state=random_state,
    )
    return mi.astype(float)


def compute_pairwise_mi_discrete(
    X_discretized: np.ndarray,
    n_neighbors: int = config.MI_N_NEIGHBORS,
    random_state: int = config.RANDOM_SEED,
) -> np.ndarray:
    """
    Compute pairwise I(x_i; x_j) from discretised training features.

    Off-diagonal entries use mutual_info_regression (manuscript Section 3.4).
    Diagonal entries use mutual_info_score (self-MI = H(x_i)).
    """
    n_features = X_discretized.shape[1]
    matrix = np.zeros((n_features, n_features), dtype=float)

    for i in range(n_features):
        matrix[i, i] = mutual_info_score(
            X_discretized[:, i],
            X_discretized[:, i],
        )

    for i in range(n_features):
        for j in range(i + 1, n_features):
            mi_ij = mutual_info_regression(
                X_discretized[:, [i]],
                X_discretized[:, j],
                n_neighbors=n_neighbors,
                random_state=random_state,
            )[0]
            matrix[i, j] = mi_ij
            matrix[j, i] = mi_ij

    return matrix


def compute_pairwise_mi_continuous(
    X_scaled: np.ndarray,
    n_neighbors: int = config.MI_N_NEIGHBORS,
    random_state: int = config.RANDOM_SEED,
) -> np.ndarray:
    """
    Compute pairwise MI from continuous normalised features (cross-validation).

    Uses k-NN MI estimators for off-diagonal; entropy on diagonal via
    discretising with unique-value counts for self-information bounds.
    """
    n_features = X_scaled.shape[1]
    matrix = np.zeros((n_features, n_features), dtype=float)

    for i in range(n_features):
        matrix[i, i] = mutual_info_regression(
            X_scaled[:, [i]],
            X_scaled[:, i],
            n_neighbors=n_neighbors,
            random_state=random_state,
        )[0]

    for i in range(n_features):
        for j in range(i + 1, n_features):
            mi_ij = mutual_info_regression(
                X_scaled[:, [i]],
                X_scaled[:, j],
                n_neighbors=n_neighbors,
                random_state=random_state,
            )[0]
            mi_ij_rev = mutual_info_regression(
                X_scaled[:, [j]],
                X_scaled[:, i],
                n_neighbors=n_neighbors,
                random_state=random_state,
            )[0]
            sym_mi = (mi_ij + mi_ij_rev) / 2.0
            matrix[i, j] = sym_mi
            matrix[j, i] = sym_mi

    return matrix


def compute_all_mi(
    X_train_discretized: np.ndarray,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    feature_names: Optional[list[str]] = None,
    random_state: int = config.RANDOM_SEED,
) -> MIResults:
    """
    Compute all MI matrices used in QUBO construction and validation.

    All estimates are computed on training data only to prevent leakage.
    """
    names = feature_names or config.FEATURE_COLUMNS

    ft_discrete = compute_feature_target_mi_discrete(
        X_train_discretized, y_train, random_state=random_state
    )
    ft_continuous = compute_feature_target_mi_continuous(
        X_train_scaled, y_train, random_state=random_state
    )
    pw_discrete = compute_pairwise_mi_discrete(
        X_train_discretized, random_state=random_state
    )
    pw_continuous = compute_pairwise_mi_continuous(
        X_train_scaled, random_state=random_state
    )

    return MIResults(
        feature_target_discrete=ft_discrete,
        feature_target_continuous=ft_continuous,
        pairwise_discrete=pw_discrete,
        pairwise_continuous=pw_continuous,
        feature_names=list(names),
    )


def rank_features_by_mi(
    feature_target_mi: np.ndarray,
    feature_names: list[str],
) -> list[Tuple[str, float]]:
    """Return features ranked by descending I(x_i; y)."""
    ranked_idx = np.argsort(feature_target_mi)[::-1]
    return [(feature_names[i], float(feature_target_mi[i])) for i in ranked_idx]
