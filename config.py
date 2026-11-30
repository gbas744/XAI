"""
Configuration module for the Explainable Sensitivity-Aware Encryption Framework.
Defines feature names, sensitivity weights, encryption policies, and model parameters.
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "model")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

for d in [DATA_DIR, MODEL_DIR, FIGURES_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Dataset ─────────────────────────────────────────────────────────────
MAX_EMAILS = int(os.environ.get("MAX_EMAILS", 50000))
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80/20 split -> 40,000 train / 10,000 test

# ─── Feature vector (fixed order for reproducibility) ────────────────────
FEATURE_NAMES = [
    "word_count",
    "char_count",
    "recipient_count",
    "attachment_count",
    "text_entropy",
    "password_count",
    "api_key_count",
    "financial_count",
    "pii_count",
    "confidential_count",
    "has_password",
    "has_api_key",
    "has_financial",
    "has_pii",
    "has_confidential",
]

# ─── Sensitivity weights (rule-based scoring) ────────────────────────────
SENSITIVITY_WEIGHTS = {
    "password":      30,
    "api_key":       25,
    "financial":     20,
    "pii":           15,
    "confidential":  10,
}

# ─── Sensitivity level thresholds ────────────────────────────────────────
SENSITIVITY_LEVELS = [
    ("LOW",      0,  25),
    ("MEDIUM",  25,  50),
    ("HIGH",    50,  75),
    ("CRITICAL",75, 100),
]

def score_to_level(score: float) -> str:
    for label, lo, hi in SENSITIVITY_LEVELS:
        if lo <= score < hi:
            return label
    return "CRITICAL"  # score == 100

LEVEL_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# ─── Encryption policies per level ───────────────────────────────────────
ENCRYPTION_POLICIES = {
    "LOW":      {"aes_bits": 128, "use_ecc": False, "hash_func": "sha256"},
    "MEDIUM":   {"aes_bits": 192, "use_ecc": True,  "hash_func": "sha256"},
    "HIGH":     {"aes_bits": 256, "use_ecc": True,  "hash_func": "sha3_256"},
    "CRITICAL": {"aes_bits": 256, "use_ecc": True,  "hash_func": "sha3_512"},
}

# ─── Random Forest hyper-parameters ─────────────────────────────────────
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# ─── Matplotlib defaults ────────────────────────────────────────────────
PLOT_DPI = 300
PLOT_STYLE = "seaborn-v0_8-whitegrid"
