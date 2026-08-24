"""
Data preprocessing for the Pima Indians Diabetes MI-QUBO pipeline.

Implements manuscript Section 3.3:
  1. Missing-data identification (biologically implausible zeros)
  2. Class-stratified median imputation
  3. Stratified train/test split (70/30)
  4. Z-score normalisation (fit on train only)
  5. Quantile discretisation for MI estimation (fit on train only)
  6. SMOTE augmentation helper (robustness experiments only)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


@dataclass
class PreprocessedData:
    """Container for all preprocessing artefacts."""

    raw: pd.DataFrame
    imputed: pd.DataFrame
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    X_train_discretized: np.ndarray
    X_test_discretized: np.ndarray
    scaler: StandardScaler
    imputation_values: Dict[str, Dict[int, float]]
    missing_counts: Dict[str, int]
    discretization_edges: Dict[str, np.ndarray]


def load_raw_data(path: Optional[str] = None) -> pd.DataFrame:
    """Load the Pima Indians Diabetes dataset from CSV."""
    data_path = path or config.DATA_PATH
    df = pd.read_csv(data_path)

    expected_cols = config.FEATURE_COLUMNS + [config.TARGET_COLUMN]
    missing_cols = set(expected_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing columns: {sorted(missing_cols)}")

    df = df[expected_cols].copy()
    df[config.FEATURE_COLUMNS] = df[config.FEATURE_COLUMNS].astype(float)
    return df


def count_missing_zeros(df: pd.DataFrame) -> Dict[str, int]:
    """Count zero values treated as missing for each feature."""
    counts = {}
    for col in config.MISSING_ZERO_FEATURES:
        counts[col] = int((df[col] == 0).sum())
    return counts


def impute_class_stratified_median(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Dict[int, float]]]:
    """
    Replace biologically implausible zeros with class-stratified medians.

    Pregnancies zeros are retained (valid: no prior pregnancies).
    """
    imputed = df.copy()
    imputation_values: Dict[str, Dict[int, float]] = {}

    for col in config.MISSING_ZERO_FEATURES:
        imputation_values[col] = {}
        mask = imputed[col] == 0

        for outcome in (0, 1):
            class_mask = imputed[config.TARGET_COLUMN] == outcome
            class_values = imputed.loc[class_mask & ~mask, col]
            median_val = float(class_values.median())
            imputation_values[col][outcome] = median_val

            replace_mask = mask & class_mask
            imputed.loc[replace_mask, col] = median_val

    return imputed, imputation_values


def split_train_test(
    df: pd.DataFrame,
    test_size: float = config.TRAIN_TEST_SPLIT,
    random_state: int = config.RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 70/30 train/test split."""
    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.EXPECTED_TEST_SIZE,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def fit_zscore_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit StandardScaler on training features only."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def transform_zscore(
    scaler: StandardScaler,
    X: pd.DataFrame,
) -> np.ndarray:
    """Apply fitted z-score normalisation."""
    return scaler.transform(X)


def fit_discretization_edges(
    X_train_scaled: np.ndarray,
    n_bins: int = config.N_DISCRETIZATION_BINS,
) -> Dict[str, np.ndarray]:
    """
    Compute quantile bin edges from scaled training data.

    Uses pandas qcut on each feature independently.
    """
    edges: Dict[str, np.ndarray] = {}
    train_df = pd.DataFrame(X_train_scaled, columns=config.FEATURE_COLUMNS)

    for col in config.FEATURE_COLUMNS:
        _, bin_edges = pd.qcut(
            train_df[col],
            q=n_bins,
            duplicates="drop",
            retbins=True,
        )
        edges[col] = bin_edges

    return edges


def discretize_with_edges(
    X_scaled: np.ndarray,
    edges: Dict[str, np.ndarray],
) -> np.ndarray:
    """Discretize scaled features using precomputed bin edges."""
    n_samples = X_scaled.shape[0]
    discretized = np.zeros((n_samples, len(config.FEATURE_COLUMNS)), dtype=int)

    for j, col in enumerate(config.FEATURE_COLUMNS):
        bin_edges = edges[col]
        # np.digitize returns 1..len(edges)-1; subtract 1 for 0-based bins
        discretized[:, j] = np.digitize(X_scaled[:, j], bin_edges[1:-1])

    return discretized


def apply_smote(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    k_neighbors: int = config.SMOTE_K_NEIGHBORS,
    random_state: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to training data (robustness experiments only).

    Manuscript: applied post-feature-selection for classifier training;
    this helper is provided for Phase 8 robustness experiments.
    """
    smote = SMOTE(
        sampling_strategy="minority",
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)
    return X_resampled, y_resampled


def preprocess_pipeline(
    path: Optional[str] = None,
    apply_smote: bool = False,
) -> PreprocessedData:
    """
    Execute the full preprocessing pipeline (Steps 1-5).

    Parameters
    ----------
    path : str, optional
        Path to diabetes.csv. Defaults to config.DATA_PATH.
    apply_smote : bool
        If True, return SMOTE-augmented training arrays (robustness only).
        Default False for baseline pipeline.

    Returns
    -------
    PreprocessedData
        All preprocessing artefacts.
    """
    raw = load_raw_data(path)
    missing_counts = count_missing_zeros(raw)
    imputed, imputation_values = impute_class_stratified_median(raw)

    X_train, X_test, y_train, y_test = split_train_test(imputed)

    scaler = fit_zscore_scaler(X_train)
    X_train_scaled = transform_zscore(scaler, X_train)
    X_test_scaled = transform_zscore(scaler, X_test)

    edges = fit_discretization_edges(X_train_scaled)
    X_train_discretized = discretize_with_edges(X_train_scaled, edges)
    X_test_discretized = discretize_with_edges(X_test_scaled, edges)

    if apply_smote:
        X_train_scaled, y_train_arr = apply_smote(X_train_scaled, y_train)
        y_train = pd.Series(y_train_arr, name=config.TARGET_COLUMN)
        edges = fit_discretization_edges(X_train_scaled)
        X_train_discretized = discretize_with_edges(X_train_scaled, edges)

    return PreprocessedData(
        raw=raw,
        imputed=imputed,
        X_train_raw=X_train,
        X_test_raw=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        X_train_discretized=X_train_discretized,
        X_test_discretized=X_test_discretized,
        scaler=scaler,
        imputation_values=imputation_values,
        missing_counts=missing_counts,
        discretization_edges=edges,
    )
