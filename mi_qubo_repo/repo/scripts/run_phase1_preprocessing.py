"""
Phase 1: Data Preprocessing — validation and verification script.

Runs the preprocessing pipeline, performs integrity checks against
manuscript-reported values, and generates diagnostic figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.preprocessing import preprocess_pipeline

sns.set_theme(style="whitegrid", context="notebook")


def _ensure_output_dirs() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_integrity_checks(data) -> dict:
    """Return a dict of check_name -> (passed: bool, detail: str)."""
    checks = {}

    n = len(data.raw)
    checks["sample_size"] = (
        n == config.EXPECTED_N_SAMPLES,
        f"N={n} (expected {config.EXPECTED_N_SAMPLES})",
    )

    pos_rate = data.raw[config.TARGET_COLUMN].mean()
    checks["positive_rate"] = (
        abs(pos_rate - config.EXPECTED_POSITIVE_RATE) < 0.005,
        f"{pos_rate:.1%} (expected ~{config.EXPECTED_POSITIVE_RATE:.1%})",
    )

    checks["train_size"] = (
        len(data.y_train) == config.EXPECTED_TRAIN_SIZE,
        f"train={len(data.y_train)} (expected {config.EXPECTED_TRAIN_SIZE})",
    )

    checks["test_size"] = (
        len(data.y_test) == config.EXPECTED_TEST_SIZE,
        f"test={len(data.y_test)} (expected {config.EXPECTED_TEST_SIZE})",
    )

    for feat, expected in config.EXPECTED_MISSING_COUNTS.items():
        actual = data.missing_counts[feat]
        checks[f"missing_{feat}"] = (
            actual == expected,
            f"{feat}: {actual} zeros (expected {expected})",
        )

    # No remaining zeros in imputed missing features
    for feat in config.MISSING_ZERO_FEATURES:
        remaining = int((data.imputed[feat] == 0).sum())
        checks[f"no_zeros_after_impute_{feat}"] = (
            remaining == 0,
            f"{feat}: {remaining} zeros remaining after imputation",
        )

    # Pregnancies zeros should remain (biologically valid)
    preg_zeros = int((data.imputed["Pregnancies"] == 0).sum())
    checks["pregnancies_zeros_preserved"] = (
        preg_zeros > 0,
        f"Pregnancies zeros preserved: {preg_zeros}",
    )

    # Z-score on train: mean ~0, std ~1
    train_means = data.X_train_scaled.mean(axis=0)
    train_stds = data.X_train_scaled.std(axis=0, ddof=0)
    checks["zscore_train_mean"] = (
        np.allclose(train_means, 0, atol=1e-10),
        f"train means: {train_means.round(4)}",
    )
    checks["zscore_train_std"] = (
        np.allclose(train_stds, 1, atol=1e-10),
        f"train stds: {train_stds.round(4)}",
    )

    # Discretization bin counts
    n_bins_train = len(np.unique(data.X_train_discretized))
    checks["discretization_bins"] = (
        n_bins_train >= 15,  # duplicates='drop' may reduce bins slightly
        f"unique bin indices across features: up to 20 per feature",
    )

    # No NaN/Inf after preprocessing
    checks["no_nan_scaled"] = (
        not np.any(np.isnan(data.X_train_scaled))
        and not np.any(np.isnan(data.X_test_scaled)),
        "scaled arrays contain no NaN",
    )
    checks["no_inf_scaled"] = (
        not np.any(np.isinf(data.X_train_scaled))
        and not np.any(np.isinf(data.X_test_scaled)),
        "scaled arrays contain no Inf",
    )

    return checks


def print_summary_statistics(data) -> None:
    """Print descriptive statistics for raw and preprocessed data."""
    print("\n" + "=" * 70)
    print("PHASE 1: DATA PREPROCESSING — SUMMARY STATISTICS")
    print("=" * 70)

    print(f"\n--- Raw Dataset (N={len(data.raw)}) ---")
    print(data.raw.describe().round(2).to_string())

    print(f"\n--- Class Distribution ---")
    counts = data.raw[config.TARGET_COLUMN].value_counts().sort_index()
    for label, count in counts.items():
        print(f"  Outcome={label}: {count} ({count/len(data.raw):.1%})")

    print(f"\n--- Missing Zero Counts (before imputation) ---")
    for feat, count in data.missing_counts.items():
        pct = 100 * count / len(data.raw)
        print(f"  {feat:20s}: {count:4d} ({pct:.2f}%)")

    print(f"\n--- Class-Stratified Imputation Values ---")
    for feat, class_vals in data.imputation_values.items():
        print(
            f"  {feat:20s}: "
            f"negative={class_vals[0]:.1f}, positive={class_vals[1]:.1f}"
        )

    print(f"\n--- Imputed Dataset (post-imputation) ---")
    print(data.imputed[config.FEATURE_COLUMNS].describe().round(2).to_string())

    print(f"\n--- Train/Test Split ---")
    print(f"  Train: {len(data.y_train)} "
          f"(positive={data.y_train.sum()}, "
          f"{data.y_train.mean():.1%})")
    print(f"  Test:  {len(data.y_test)} "
          f"(positive={data.y_test.sum()}, "
          f"{data.y_test.mean():.1%})")

    print(f"\n--- Z-Score Normalised Training Features ---")
    train_scaled_df = pd.DataFrame(
        data.X_train_scaled, columns=config.FEATURE_COLUMNS
    )
    print(train_scaled_df.describe().round(3).to_string())

    print(f"\n--- Discretized Training Features (bin indices) ---")
    disc_df = pd.DataFrame(
        data.X_train_discretized, columns=config.FEATURE_COLUMNS
    )
    print(disc_df.describe().round(1).to_string())


def generate_figures(data) -> None:
    """Create publication-quality diagnostic figures."""
    fig_dir = config.FIGURES_DIR

    # 1. Missing data bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    feats = list(data.missing_counts.keys())
    counts = [data.missing_counts[f] for f in feats]
    bars = ax.bar(feats, counts, color="steelblue", edgecolor="black")
    ax.set_ylabel("Count of zero (missing) values")
    ax.set_title("Missing Data: Biologically Implausible Zeros")
    ax.tick_params(axis="x", rotation=45)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "missing_data_counts.png", dpi=150)
    plt.close(fig)

    # 2. Feature distributions before vs after imputation (Glucose, Insulin)
    for feat in ["Glucose", "Insulin", "SkinThickness"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        raw_vals = data.raw[feat].replace(0, np.nan)
        axes[0].hist(raw_vals.dropna(), bins=30, color="coral", edgecolor="black")
        axes[0].set_title(f"{feat} — Before Imputation (zeros excluded)")
        axes[0].set_xlabel(feat)

        axes[1].hist(data.imputed[feat], bins=30, color="seagreen", edgecolor="black")
        axes[1].set_title(f"{feat} — After Class-Stratified Imputation")
        axes[1].set_xlabel(feat)
        fig.tight_layout()
        fig.savefig(fig_dir / f"distribution_{feat.lower()}.png", dpi=150)
        plt.close(fig)

    # 3. Class balance
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["No Diabetes (0)", "Diabetes (1)"]
    sizes = [
        (data.raw[config.TARGET_COLUMN] == 0).sum(),
        (data.raw[config.TARGET_COLUMN] == 1).sum(),
    ]
    ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90,
           colors=["#66b3ff", "#ff9999"])
    ax.set_title("Class Distribution (N=768)")
    fig.savefig(fig_dir / "class_balance.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap (scaled training data)
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = pd.DataFrame(
        data.X_train_scaled, columns=config.FEATURE_COLUMNS
    ).corr()
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, ax=ax, vmin=-1, vmax=1,
    )
    ax.set_title("Feature Correlation (Z-Score Normalised, Train Set)")
    fig.tight_layout()
    fig.savefig(fig_dir / "correlation_heatmap_train.png", dpi=150)
    plt.close(fig)

    # 5. Boxplots of scaled features by outcome (train)
    train_df = pd.DataFrame(data.X_train_scaled, columns=config.FEATURE_COLUMNS)
    train_df[config.TARGET_COLUMN] = data.y_train.values
    melted = train_df.melt(
        id_vars=config.TARGET_COLUMN,
        var_name="Feature",
        value_name="Z-Score",
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(
        data=melted, x="Feature", y="Z-Score",
        hue=config.TARGET_COLUMN, ax=ax,
    )
    ax.set_title("Scaled Feature Distributions by Outcome (Train Set)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(fig_dir / "scaled_features_by_outcome.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved to: {fig_dir}")


def save_processed_artifacts(data) -> None:
    """Persist processed arrays and metadata for downstream phases."""
    out = config.PROCESSED_DIR

    np.save(out / "X_train_scaled.npy", data.X_train_scaled)
    np.save(out / "X_test_scaled.npy", data.X_test_scaled)
    np.save(out / "X_train_discretized.npy", data.X_train_discretized)
    np.save(out / "X_test_discretized.npy", data.X_test_discretized)
    np.save(out / "y_train.npy", data.y_train.values)
    np.save(out / "y_test.npy", data.y_test.values)

    data.imputed.to_csv(out / "imputed_full.csv", index=False)
    data.X_train_raw.to_csv(out / "X_train_raw.csv", index=False)
    data.X_test_raw.to_csv(out / "X_test_raw.csv", index=False)

    metadata = {
        "random_seed": config.RANDOM_SEED,
        "n_samples": len(data.raw),
        "train_size": len(data.y_train),
        "test_size": len(data.y_test),
        "positive_rate": float(data.raw[config.TARGET_COLUMN].mean()),
        "missing_counts": data.missing_counts,
        "imputation_values": {
            k: {str(ok): ov for ok, ov in v.items()}
            for k, v in data.imputation_values.items()
        },
        "feature_columns": config.FEATURE_COLUMNS,
        "scaler_mean": data.scaler.mean_.tolist(),
        "scaler_scale": data.scaler.scale_.tolist(),
    }
    with open(out / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Processed artefacts saved to: {out}")


def main() -> int:
    _ensure_output_dirs()
    print("Running preprocessing pipeline...")
    data = preprocess_pipeline()

    print_summary_statistics(data)

    print("\n" + "=" * 70)
    print("INTEGRITY CHECKS")
    print("=" * 70)
    checks = run_integrity_checks(data)
    all_passed = True
    for name, (passed, detail) in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {name}: {detail}")

    generate_figures(data)
    save_processed_artifacts(data)

    print("\n" + "=" * 70)
    if all_passed:
        print("PHASE 1 COMPLETE — All integrity checks passed.")
    else:
        print("PHASE 1 COMPLETE — Some checks failed (see above).")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
