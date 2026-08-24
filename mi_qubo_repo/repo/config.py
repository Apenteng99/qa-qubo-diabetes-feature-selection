"""Project-wide configuration constants."""

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "diabetes.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed"
FIGURES_DIR = OUTPUT_DIR / "figures" / "phase1"
FIGURES_DIR_PHASE2 = OUTPUT_DIR / "figures" / "phase2"
MI_DIR = PROCESSED_DIR / "mi"
QUBO_DIR = PROCESSED_DIR / "qubo"
QA_DIR = PROCESSED_DIR / "quantum_annealing"
FIGURES_DIR_PHASE3 = OUTPUT_DIR / "figures" / "phase3"
FIGURES_DIR_PHASE4 = OUTPUT_DIR / "figures" / "phase4"

# QUBO / cardinality parameters (manuscript Section 3.4)
CARDINALITY_K_VALUES = [2, 3, 4, 5, 6]
ALPHA_L_INCREASE = 0.1
ALPHA_L_DECREASE = 0.05
QA_NUM_READS = 1000
QA_ANNEALING_TIME_US = 20  # manuscript: 20 us on D-Wave hardware
MANUSCRIPT_K3_SUBSET = ["Glucose", "BMI", "DiabetesPedigreeFunction"]
MANUSCRIPT_K3_ENERGY = -1.743  # reported; reproduced value may differ

# Mutual information parameters (manuscript Section 3.4)
MI_N_NEIGHBORS = 3

# Expected top feature-target MI features (literature / manuscript context)
EXPECTED_TOP_MI_FEATURES = ["Glucose", "BMI", "DiabetesPedigreeFunction", "Age"]

# Dataset schema
FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"

# Features where zero indicates missing (biologically implausible)
MISSING_ZERO_FEATURES = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Preprocessing parameters (manuscript Section 3.3)
TRAIN_TEST_SPLIT = 0.30  # 30% test
N_DISCRETIZATION_BINS = 20
SMOTE_K_NEIGHBORS = 5

# Expected dataset properties for validation
EXPECTED_N_SAMPLES = 768
EXPECTED_POSITIVE_RATE = 0.349  # 34.9%
EXPECTED_TRAIN_SIZE = 538
EXPECTED_TEST_SIZE = 230

# Manuscript-reported missing-zero counts (Section 3.3)
EXPECTED_MISSING_COUNTS = {
    "Glucose": 5,
    "BloodPressure": 35,
    "SkinThickness": 227,
    "Insulin": 374,
    "BMI": 11,
}
