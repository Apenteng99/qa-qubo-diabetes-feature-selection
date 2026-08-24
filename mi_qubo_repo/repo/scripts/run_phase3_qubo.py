"""
Phase 3: QUBO Construction — validation and verification script.

Builds 8×8 MI-QUBO matrices, validates structure, tunes cardinality
penalties, and saves artefacts for Phase 4 quantum annealing.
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
from src.qubo import (
    build_all_cardinality_qubos,
    build_qubo_matrix,
    build_qubo_result,
    compute_objective_j,
    exhaustive_optimal_subset,
    load_mi_matrices,
    qubo_energy,
    selected_feature_names,
    verify_energy_objective_consistency,
)

sns.set_theme(style="whitegrid", context="notebook")


def _ensure_output_dirs() -> None:
    config.QUBO_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR_PHASE3.mkdir(parents=True, exist_ok=True)


def print_qubo_summary(
    base_result,
    bundles: dict,
    feature_names: list[str],
) -> None:
    """Print QUBO matrices and cardinality tuning results."""
    print("\n" + "=" * 70)
    print("PHASE 3: QUBO CONSTRUCTION — SUMMARY")
    print("=" * 70)

    print("\n--- Base QUBO (alpha_l = 0) - Diagonal = -I(x_i; y) ---")
    diag_df = pd.DataFrame({
        "Feature": feature_names,
        "I(x;y)": base_result.relevance,
        "Q_ii": np.diag(base_result.Q),
    })
    print(diag_df.round(4).to_string(index=False))

    print("\n--- Base QUBO (alpha_l = 0) - Full 8x8 Matrix ---")
    q_df = pd.DataFrame(
        base_result.Q, index=feature_names, columns=feature_names
    )
    print(q_df.round(4).to_string())

    print("\n--- Cardinality-Tuned QUBO Solutions ---")
    for k in sorted(bundles):
        bundle = bundles[k]
        names = selected_feature_names(bundle.solution, feature_names)
        print(
            f"  k={k}: alpha_l={bundle.alpha_l:.3f}, "
            f"energy={bundle.energy:.4f}, J(S)={bundle.objective_j:.4f}, "
            f"subset={names}"
        )

    # Manuscript-reported k=3 reference
    idx = {name: i for i, name in enumerate(feature_names)}
    ms_x = np.zeros(len(feature_names), dtype=int)
    for name in config.MANUSCRIPT_K3_SUBSET:
        ms_x[idx[name]] = 1
    ms_j = compute_objective_j(
        ms_x, base_result.relevance, base_result.redundancy
    )
    ms_e = qubo_energy(base_result.Q, ms_x)
    print("\n--- Manuscript-Reported k=3 Subset (Reference, Not Reproduced) ---")
    print(f"  Subset: {config.MANUSCRIPT_K3_SUBSET}")
    print(f"  J(S) = {ms_j:.4f}  |  E(x) at alpha_l=0 = {ms_e:.4f}")
    print(f"  Manuscript reported energy = {config.MANUSCRIPT_K3_ENERGY}")


def run_integrity_checks(
    base_result,
    bundles: dict,
    feature_names: list[str],
) -> dict:
    """Return check_name -> (passed, detail)."""
    checks = {}
    n = len(feature_names)
    Q0 = base_result.Q
    rel = base_result.relevance
    red = base_result.redundancy

    checks["matrix_shape"] = (
        Q0.shape == (n, n),
        f"shape={Q0.shape}, expected ({n}, {n})",
    )

    expected_diag = -rel
    diag_err = np.max(np.abs(np.diag(Q0) - expected_diag))
    checks["diagonal_relevance"] = (
        diag_err < 1e-10,
        f"max |Q_ii + I(x_i;y)| = {diag_err:.2e}",
    )

    off_mask = ~np.eye(n, dtype=bool)
    off_err = np.max(np.abs(Q0[off_mask] - red[off_mask]))
    checks["offdiagonal_redundancy"] = (
        off_err < 1e-10,
        f"max |Q_ij - I(x_i;x_j)| off-diagonal = {off_err:.2e}",
    )

    sym_err = np.max(np.abs(Q0 - Q0.T))
    checks["matrix_symmetry"] = (
        sym_err < 1e-10,
        f"max |Q - Q^T| = {sym_err:.2e}",
    )

    # Q diagonal must use feature-target MI, not pairwise self-MI (entropy)
    entropy_diag = np.diag(red)
    checks["diagonal_not_entropy"] = (
        not np.allclose(np.diag(Q0), -entropy_diag, atol=1e-6),
        "Q_ii uses -I(x;y), not -H(x) from pairwise matrix",
    )

    checks["energy_objective_identity"] = (
        verify_energy_objective_consistency(Q0, np.ones(n), rel, red, 0.0),
        "E(x)=-J(x)+alpha_l|x| verified for all-ones test vector",
    )

    for k, bundle in bundles.items():
        checks[f"cardinality_k{k}"] = (
            int(bundle.solution.sum()) == k,
            f"|S|={int(bundle.solution.sum())}, expected {k}",
        )
        checks[f"energy_consistency_k{k}"] = (
            verify_energy_objective_consistency(
                bundle.Q, bundle.solution, rel, red, bundle.alpha_l
            ),
            f"E=-J+alpha_l*k verified (alpha_l={bundle.alpha_l:.3f})",
        )

    # Exhaustive J(S) optimum should match cardinality-constrained QUBO at tuned α
    for k, bundle in bundles.items():
        ex_x, ex_j = exhaustive_optimal_subset(rel, red, k)
        checks[f"exhaustive_j_matches_k{k}"] = (
            abs(ex_j - bundle.objective_j) < 1e-9,
            f"exhaustive J={ex_j:.6f}, tuned QUBO J={bundle.objective_j:.6f}",
        )

    # k=3 reproduced vs manuscript (informational — may differ)
    k3 = bundles[3]
    k3_names = set(selected_feature_names(k3.solution, feature_names))
    ms_names = set(config.MANUSCRIPT_K3_SUBSET)
    overlap = k3_names & ms_names
    checks["k3_manuscript_overlap_note"] = (
        True,
        f"reproduced k=3={sorted(k3_names)}, manuscript={sorted(ms_names)}, "
        f"overlap={sorted(overlap)} (reported vs reproduced)",
    )

    return checks


def generate_figures(base_result, bundles: dict, feature_names: list[str]) -> None:
    """Create QUBO diagnostic figures."""
    fig_dir = config.FIGURES_DIR_PHASE3

    # 1. Base QUBO heatmap (α_l=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        pd.DataFrame(base_result.Q, index=feature_names, columns=feature_names),
        annot=True, fmt=".3f", cmap="RdBu_r", center=0, square=True, ax=ax,
    )
    ax.set_title("MI-QUBO Matrix Q (α_l = 0)\nDiagonal = −I(x;y), Off-diagonal = I(x_i;x_j)")
    fig.tight_layout()
    fig.savefig(fig_dir / "qubo_matrix_base.png", dpi=150)
    plt.close(fig)

    # 2. Decomposed view: relevance vs redundancy structure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        pd.DataFrame(-np.diag(base_result.Q), index=feature_names, columns=["−Q_ii"]),
        annot=True, fmt=".3f", cmap="Blues", ax=axes[0], cbar=True,
    )
    axes[0].set_title("Diagonal: Feature Relevance I(x;y)")

    off_red = base_result.redundancy.copy()
    np.fill_diagonal(off_red, np.nan)
    sns.heatmap(
        pd.DataFrame(off_red, index=feature_names, columns=feature_names),
        annot=True, fmt=".3f", cmap="Oranges", square=True, ax=axes[1],
    )
    axes[1].set_title("Off-diagonal: Pairwise Redundancy I(x_i;x_j)")
    fig.tight_layout()
    fig.savefig(fig_dir / "qubo_decomposition.png", dpi=150)
    plt.close(fig)

    # 3. α_l vs tuned energy and J(S) by k
    ks = sorted(bundles)
    alphas = [bundles[k].alpha_l for k in ks]
    energies = [bundles[k].energy for k in ks]
    objectives = [bundles[k].objective_j for k in ks]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar([str(k) for k in ks], alphas, color="steelblue", alpha=0.8, label="α_l")
    ax1.set_xlabel("Cardinality k")
    ax1.set_ylabel("Tuned α_l", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot([str(k) for k in ks], energies, "o-", color="crimson", label="Energy E(x)")
    ax2.plot([str(k) for k in ks], [-j for j in objectives], "s--", color="green",
             label="−J(S)")
    ax2.set_ylabel("Energy / Objective", color="black")
    ax1.set_title("Cardinality Penalty Tuning Results")
    fig.tight_layout()
    fig.savefig(fig_dir / "cardinality_tuning.png", dpi=150)
    plt.close(fig)

    # 4. k=3 tuned Q heatmap
    bundle3 = bundles[3]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        pd.DataFrame(bundle3.Q, index=feature_names, columns=feature_names),
        annot=True, fmt=".3f", cmap="RdBu_r", center=0, square=True, ax=ax,
    )
    sel = selected_feature_names(bundle3.solution, feature_names)
    ax.set_title(f"QUBO at k=3 (α_l={bundle3.alpha_l:.3f})\nSelected: {sel}")
    fig.tight_layout()
    fig.savefig(fig_dir / "qubo_matrix_k3.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved to: {fig_dir}")


def save_qubo_artifacts(base_result, bundles: dict, feature_names: list[str]) -> None:
    """Persist QUBO matrices and tuning metadata."""
    out = config.QUBO_DIR

    np.save(out / "Q_base_alpha0.npy", base_result.Q)
    np.save(out / "relevance.npy", base_result.relevance)
    np.save(out / "redundancy.npy", base_result.redundancy)

    bundle_meta = {}
    for k, bundle in bundles.items():
        np.save(out / f"Q_k{k}_alpha{bundle.alpha_l:.3f}.npy", bundle.Q)
        np.save(out / f"solution_k{k}.npy", bundle.solution)
        bundle_meta[str(k)] = {
            "k": k,
            "alpha_l": bundle.alpha_l,
            "energy": bundle.energy,
            "objective_j": bundle.objective_j,
            "selected_features": selected_feature_names(
                bundle.solution, feature_names
            ),
            "solution_vector": bundle.solution.tolist(),
        }

    metadata = {
        "random_seed": config.RANDOM_SEED,
        "feature_names": feature_names,
        "formulation": "Q_ii = -I(x_i;y) + alpha_l, Q_ij = I(x_i;x_j)",
        "alpha_l_increase": config.ALPHA_L_INCREASE,
        "alpha_l_decrease": config.ALPHA_L_DECREASE,
        "cardinality_k_values": config.CARDINALITY_K_VALUES,
        "base_qubo_alpha_l": 0.0,
        "bundles": bundle_meta,
        "manuscript_k3_reference": {
            "subset": config.MANUSCRIPT_K3_SUBSET,
            "reported_energy": config.MANUSCRIPT_K3_ENERGY,
            "note": "Reported manuscript values; reproduced pipeline may differ.",
        },
    }
    with open(out / "qubo_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    pd.DataFrame(
        base_result.Q, index=feature_names, columns=feature_names
    ).to_csv(out / "Q_base_alpha0.csv")

    print(f"QUBO artefacts saved to: {out}")


def main() -> int:
    _ensure_output_dirs()

    print("Loading MI matrices from Phase 2...")
    relevance, redundancy, feature_names = load_mi_matrices()

    print("Building base QUBO matrix (alpha_l = 0)...")
    base_result = build_qubo_result(
        relevance, redundancy, feature_names, alpha_l=0.0, k=None
    )

    print("Tuning cardinality penalties for k in {2, 3, 4, 5, 6}...")
    bundles = build_all_cardinality_qubos(relevance, redundancy, feature_names)

    print_qubo_summary(base_result, bundles, feature_names)

    print("\n" + "=" * 70)
    print("INTEGRITY CHECKS")
    print("=" * 70)
    checks = run_integrity_checks(base_result, bundles, feature_names)
    all_passed = True
    for name, (passed, detail) in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed and not name.endswith("_note"):
            all_passed = False
        print(f"  [{status}] {name}: {detail}")

    generate_figures(base_result, bundles, feature_names)
    save_qubo_artifacts(base_result, bundles, feature_names)

    print("\n" + "=" * 70)
    if all_passed:
        print("PHASE 3 COMPLETE — All integrity checks passed.")
    else:
        print("PHASE 3 COMPLETE — Some checks failed (see above).")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
