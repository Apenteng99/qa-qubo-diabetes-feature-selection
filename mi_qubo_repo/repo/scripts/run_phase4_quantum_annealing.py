"""
Phase 4: Quantum Annealing — validation and verification script.

Solves Phase 3 QUBO matrices using D-Wave Ocean SDK when available,
otherwise SimulatedAnnealingSampler, and validates selected subsets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.qubo import load_cardinality_bundles_from_disk, selected_feature_names
from src.quantum_annealing import solve_all_cardinality_qubos


def _ensure_output_dirs() -> None:
    config.QA_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR_PHASE4.mkdir(parents=True, exist_ok=True)


def print_qa_summary(
    solutions: dict,
    backend: str,
    backend_info: dict,
) -> None:
    """Print solver results for each cardinality."""
    print("\n" + "=" * 70)
    print("PHASE 4: QUANTUM ANNEALING — SUMMARY")
    print("=" * 70)

    print(f"\n--- Solver Backend ---")
    print(f"  Backend: {backend}")
    for key, value in backend_info.items():
        print(f"  {key}: {value}")

    print(f"\n--- Solutions (num_reads={config.QA_NUM_READS}) ---")
    for k in sorted(solutions):
        sol = solutions[k]
        ref_names = selected_feature_names(
            sol.reference_solution,
            config.FEATURE_COLUMNS,
        )
        print(
            f"  k={k}: energy={sol.energy:.4f} "
            f"(ref={sol.reference_energy:.4f}, gap={sol.energy_gap:+.2e}) | "
            f"|S|={int(sol.solution.sum())} | "
            f"valid_reads={sol.valid_reads}/{sol.total_reads}"
        )
        print(f"         QA subset:  {sol.selected_features}")
        print(f"         Ref subset: {ref_names}")
        print(f"         Match ref:  {sol.matches_reference}")


def run_integrity_checks(solutions: dict, backend: str) -> dict:
    """Return check_name -> (passed, detail)."""
    checks = {}

    checks["backend_resolved"] = (
        backend in {"dwave_qpu", "simulated_annealing"},
        f"backend={backend}",
    )

    checks["num_reads_config"] = (
        all(sol.num_reads == config.QA_NUM_READS for sol in solutions.values()),
        f"num_reads={config.QA_NUM_READS} for all k",
    )

    for k, sol in solutions.items():
        checks[f"cardinality_k{k}"] = (
            int(sol.solution.sum()) == k,
            f"|S|={int(sol.solution.sum())}, expected {k}",
        )
        checks[f"valid_reads_k{k}"] = (
            sol.valid_reads > 0,
            f"{sol.valid_reads}/{sol.total_reads} reads satisfied |S|={k}",
        )
        checks[f"energy_finite_k{k}"] = (
            np.isfinite(sol.energy),
            f"energy={sol.energy:.6f}",
        )
        checks[f"matches_reference_k{k}"] = (
            sol.matches_reference,
            f"QA={sol.selected_features}, ref="
            f"{selected_feature_names(sol.reference_solution, config.FEATURE_COLUMNS)}",
        )
        checks[f"energy_gap_k{k}"] = (
            abs(sol.energy_gap) < 1e-6,
            f"gap={sol.energy_gap:+.2e} vs Phase 3 reference",
        )

    all_match = all(sol.matches_reference for sol in solutions.values())
    checks["all_k_match_reference"] = (
        all_match,
        f"{sum(s.matches_reference for s in solutions.values())}/"
        f"{len(solutions)} cardinalities match Phase 3 optimum",
    )

    return checks


def generate_figures(solutions: dict, backend: str) -> None:
    """Create QA diagnostic figures."""
    fig_dir = config.FIGURES_DIR_PHASE4
    ks = sorted(solutions)

    # 1. Energy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    qa_e = [solutions[k].energy for k in ks]
    ref_e = [solutions[k].reference_energy for k in ks]
    x = np.arange(len(ks))
    width = 0.35
    ax.bar(x - width / 2, qa_e, width, label="QA energy", color="steelblue")
    ax.bar(x + width / 2, ref_e, width, label="Phase 3 reference", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Cardinality k")
    ax.set_ylabel("QUBO Energy E(x)")
    ax.set_title(f"QA vs Reference Energy ({backend})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "qa_energy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Valid read fraction
    fig, ax = plt.subplots(figsize=(8, 4))
    fractions = [solutions[k].valid_reads / solutions[k].total_reads for k in ks]
    ax.bar([str(k) for k in ks], fractions, color="seagreen", edgecolor="black")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Cardinality k")
    ax.set_ylabel("Valid reads fraction")
    ax.set_title(f"Cardinality-feasible reads (|S|=k) out of {config.QA_NUM_READS}")
    fig.tight_layout()
    fig.savefig(fig_dir / "qa_valid_read_fraction.png", dpi=150)
    plt.close(fig)

    # 3. Match matrix
    rows = []
    for k in ks:
        sol = solutions[k]
        rows.append({
            "k": k,
            "match_reference": int(sol.matches_reference),
            "energy_gap": sol.energy_gap,
            "valid_reads": sol.valid_reads,
        })
    fig, ax = plt.subplots(figsize=(7, 4))
    df = pd.DataFrame(rows)
    ax.axis("off")
    table = ax.table(
        cellText=df.round(6).values,
        colLabels=df.columns,
        loc="center",
    )
    table.scale(1.2, 1.4)
    ax.set_title(f"QA Validation Summary ({backend})", pad=20)
    fig.tight_layout()
    fig.savefig(fig_dir / "qa_validation_table.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved to: {fig_dir}")


def save_qa_artifacts(
    solutions: dict,
    backend: str,
    backend_info: dict,
) -> None:
    """Persist QA solutions for Phase 5 feature selection."""
    out = config.QA_DIR

    payload = {
        "random_seed": config.RANDOM_SEED,
        "num_reads": config.QA_NUM_READS,
        "backend": backend,
        "backend_info": backend_info,
        "solutions": {},
    }

    for k, sol in sorted(solutions.items()):
        np.save(out / f"qa_solution_k{k}.npy", sol.solution)
        payload["solutions"][str(k)] = {
            "k": k,
            "alpha_l": sol.alpha_l,
            "energy": sol.energy,
            "reference_energy": sol.reference_energy,
            "energy_gap": sol.energy_gap,
            "selected_features": sol.selected_features,
            "solution_vector": sol.solution.tolist(),
            "valid_reads": sol.valid_reads,
            "total_reads": sol.total_reads,
            "num_reads_target": sol.num_reads,
            "matches_reference": sol.matches_reference,
        }

    with open(out / "qa_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"QA artefacts saved to: {out}")


def main() -> int:
    _ensure_output_dirs()

    print("Loading Phase 3 QUBO bundles...")
    bundles = load_cardinality_bundles_from_disk()

    print(f"Solving QUBOs ({config.QA_NUM_READS} reads per k)...")
    solutions, backend, backend_info = solve_all_cardinality_qubos(bundles)

    print_qa_summary(solutions, backend, backend_info)

    print("\n" + "=" * 70)
    print("INTEGRITY CHECKS")
    print("=" * 70)
    checks = run_integrity_checks(solutions, backend)
    all_passed = True
    for name, (passed, detail) in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {name}: {detail}")

    generate_figures(solutions, backend)
    save_qa_artifacts(solutions, backend, backend_info)

    print("\n" + "=" * 70)
    if all_passed:
        print("PHASE 4 COMPLETE — All integrity checks passed.")
    else:
        print("PHASE 4 COMPLETE — Some checks failed (see above).")
    if backend == "simulated_annealing":
        print("Note: D-Wave QPU unavailable; used SimulatedAnnealingSampler fallback.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
