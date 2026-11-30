"""
Rule-based sensitivity scoring.
Computes a weighted sensitivity score [0–100] from extracted features
and maps it to one of four levels: LOW, MEDIUM, HIGH, CRITICAL.
"""
from typing import Dict
import numpy as np

from config import SENSITIVITY_WEIGHTS, score_to_level


def compute_sensitivity_score(features: Dict[str, float]) -> float:
    """
    RawScore  = Σ (W_i × F_i)
    Score     = min(100, RawScore)
    """
    raw = 0.0
    raw += SENSITIVITY_WEIGHTS["password"]     * features.get("password_count", 0)
    raw += SENSITIVITY_WEIGHTS["api_key"]      * features.get("api_key_count", 0)
    raw += SENSITIVITY_WEIGHTS["financial"]    * features.get("financial_count", 0)
    raw += SENSITIVITY_WEIGHTS["pii"]          * features.get("pii_count", 0)
    raw += SENSITIVITY_WEIGHTS["confidential"] * features.get("confidential_count", 0)
    return min(100.0, raw)


def compute_scores_batch(feature_matrix: np.ndarray,
                         feature_names: list) -> np.ndarray:
    """Vectorised scoring over the whole feature matrix."""
    # Build weight vector aligned to feature_names
    weight_map = {
        "password_count":     SENSITIVITY_WEIGHTS["password"],
        "api_key_count":      SENSITIVITY_WEIGHTS["api_key"],
        "financial_count":    SENSITIVITY_WEIGHTS["financial"],
        "pii_count":          SENSITIVITY_WEIGHTS["pii"],
        "confidential_count": SENSITIVITY_WEIGHTS["confidential"],
    }
    w = np.zeros(len(feature_names), dtype=np.float64)
    for i, fname in enumerate(feature_names):
        w[i] = weight_map.get(fname, 0.0)

    raw = feature_matrix @ w
    scores = np.minimum(100.0, raw)
    return scores


def classify_level(score: float) -> str:
    return score_to_level(score)


def classify_levels_batch(scores: np.ndarray) -> list:
    return [score_to_level(s) for s in scores]
