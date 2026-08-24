# MI-QUBO: Quantum Annealing for Chronic Disease Prediction

A QUBO-based feature selection pipeline that combines mutual information (MI)
estimation with quantum annealing to select predictive feature subsets for
chronic disease classification. This repository accompanies the manuscript
*"Quantum Annealing for Chronic Disease Prediction: A QUBO-Based Feature
Selection Pipeline Using Mutual Information Optimization"* and provides the
full, reproducible pipeline used to generate the reported results.

## Overview

The pipeline reformulates feature selection as a Quadratic Unconstrained
Binary Optimization (QUBO) problem:

```
Q_ii = -I(x_i; y) + α_l      (diagonal: negative feature-target relevance)
Q_ij =  I(x_i; x_j)          (off-diagonal: pairwise feature redundancy)
```

where `I(x_i; y)` is the mutual information between feature `x_i` and the
outcome `y`, `I(x_i; x_j)` is the pairwise mutual information between
features, and `α_l` is a cardinality penalty tuned so that the minimum-energy
solution selects exactly `k` features. The resulting QUBO matrix is solved
using a D-Wave quantum annealer (Ocean SDK) when hardware access is
configured, with an automatic fallback to a classical simulated-annealing
sampler otherwise.

The pipeline runs in four validated phases:

| Phase | Script | Purpose |
|---|---|---|
| 1 | `scripts/run_phase1_preprocessing.py` | Missing-data handling, class-stratified imputation, train/test split, z-score normalisation, quantile discretisation |
| 2 | `scripts/run_phase2_mutual_information.py` | Feature-target and pairwise mutual information matrices (discretised + continuous cross-validation estimators) |
| 3 | `scripts/run_phase3_qubo.py` | QUBO matrix construction and cardinality-penalty (`α_l`) tuning for k ∈ {2, 3, 4, 5, 6} |
| 4 | `scripts/run_phase4_quantum_annealing.py` | Solves each cardinality-constrained QUBO on D-Wave hardware (or simulated annealing fallback) and validates against the Phase 3 reference solution |

Each phase script performs built-in integrity/sanity checks against expected
values, prints a summary report, saves diagnostic figures, and persists
artefacts consumed by the next phase.

## Dataset

The pipeline uses the **Pima Indians Diabetes Dataset** (`diabetes.csv`,
N = 768 patients, 8 features, binary outcome). This dataset is in the public
domain (originally released by the National Institute of Diabetes and
Digestive and Kidney Diseases, NIDDK) and is included in this repository for
reproducibility.

Features: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`,
`Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`. Target: `Outcome`
(0 = no diabetes, 1 = diabetes).

Biologically implausible zero values (in `Glucose`, `BloodPressure`,
`SkinThickness`, `Insulin`, `BMI`) are treated as missing and imputed using
class-stratified medians (Phase 1); `Pregnancies` zeros are retained as
biologically valid.

## Repository Structure

```
.
├── config.py                          # Central configuration (paths, seeds, hyperparameters)
├── diabetes.csv                       # Pima Indians Diabetes dataset
├── requirements.txt                   # Python dependencies
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Phase 1: cleaning, imputation, scaling, discretisation
│   ├── mutual_information.py          # Phase 2: MI estimation (feature-target + pairwise)
│   ├── qubo.py                        # Phase 3: QUBO matrix construction, α_l tuning
│   └── quantum_annealing.py           # Phase 4: D-Wave / simulated-annealing solvers
├── scripts/
│   ├── run_phase1_preprocessing.py
│   ├── run_phase2_mutual_information.py
│   ├── run_phase3_qubo.py
│   └── run_phase4_quantum_annealing.py
└── outputs/                           # Generated at runtime (figures, processed arrays, JSON metadata) — not tracked in git
```

## Requirements

- Python ≥ 3.11
- Dependencies listed in `requirements.txt`:
  `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`,
  `imbalanced-learn`, `dimod`, `dwave-ocean-sdk`

Install with:

```bash
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate
pip install -r requirements.txt
```

### Quantum hardware access (optional)

Phase 4 attempts to connect to a D-Wave Advantage QPU via the Ocean SDK. To
use real quantum hardware, configure your D-Wave API token:

```bash
dwave setup
# or
dwave config create
```

If no D-Wave credentials are configured (or the QPU is unreachable), Phase 4
automatically falls back to `dwave.samplers.SimulatedAnnealingSampler`, and
this is reported in the run summary and saved metadata
(`backend: "simulated_annealing"`). **No D-Wave account is required to
reproduce the pipeline end-to-end.**

## Running the Pipeline

Run phases sequentially from the repository root (each phase depends on
artefacts saved by the previous one):

```bash
python scripts/run_phase1_preprocessing.py
python scripts/run_phase2_mutual_information.py
python scripts/run_phase3_qubo.py
python scripts/run_phase4_quantum_annealing.py
```

Each script prints:
- A summary of computed statistics/matrices
- Pass/fail integrity checks against manuscript-reported reference values
- Confirmation of where figures and processed artefacts were saved

Outputs are written under `outputs/`:
- `outputs/processed/` — preprocessed arrays and metadata (Phase 1)
- `outputs/processed/mi/` — mutual information matrices (Phase 2)
- `outputs/processed/qubo/` — QUBO matrices and cardinality bundles (Phase 3)
- `outputs/processed/quantum_annealing/` — solver results (Phase 4)
- `outputs/figures/phase1` … `phase4` — diagnostic PNG figures per phase

## Reproducibility

- A fixed random seed (`RANDOM_SEED = 42` in `config.py`) is used throughout
  for imputation, train/test splitting, discretisation, and sampler
  initialisation.
- Preprocessing statistics (sample size, class balance, missing-value counts,
  train/test sizes) are checked against manuscript-reported expected values
  at runtime (see `EXPECTED_*` constants in `config.py`).
- Because Phase 4 quantum annealing results depend on QPU access,
  availability, and calibration drift over time, exact energy values from
  real D-Wave hardware runs may not be bit-for-bit reproducible; the
  simulated-annealing fallback is deterministic given the fixed seed and is
  provided so the full pipeline can always be reproduced without hardware
  access.

## License

Add a license file (e.g., MIT, Apache 2.0, or CC-BY-4.0 for pairing a code
repository with a PLOS ONE submission) appropriate to your institution's and
journal's requirements before publishing this repository.

## Citation

If you use this pipeline, please cite the associated manuscript (citation
details to be added upon publication).
