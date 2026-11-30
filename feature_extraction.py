"""
Feature extraction module.
Extracts structural features and sensitive-information indicators
from parsed email dicts.
"""
import re
import math
from collections import Counter
from typing import Dict, List

import numpy as np

from config import FEATURE_NAMES

# ═══════════════════════════════════════════════════════════════════════════
# Regex patterns for sensitive-information detection
# ═══════════════════════════════════════════════════════════════════════════

_RE_PASSWORD = re.compile(
    r"(?i)\b(?:password|passwd|pwd|pass)\s*[:=]\s*\S+", re.MULTILINE
)
_RE_API_KEY = re.compile(
    r"(?i)\b(?:api[_\-]?key|apikey|api[_\-]?secret|token|access[_\-]?key)"
    r"\s*[:=]\s*[A-Za-z0-9_\-]{16,}",
    re.MULTILINE,
)
_RE_FINANCIAL = re.compile(
    r"(?i)\b(?:invoice|payment|wire\s*transfer|routing\s*number|"
    r"account\s*number|bank\s*account|credit\s*card|iban|swift|"
    r"purchase\s*order|remittance|billing)\b"
)
_RE_PII = re.compile(
    r"(?i)(?:"
    r"\b(?:social\s*security|ssn|date\s*of\s*birth|dob|passport\s*(?:no|number)|"
    r"driver'?s?\s*licen[cs]e|national\s*id)\b"
    r"|\b\d{3}[-.]?\d{2}[-.]?\d{4}\b"              # SSN pattern
    r"|\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"  # US phone
    r")"
)
_RE_CONFIDENTIAL = re.compile(
    r"(?i)\b(?:confidential|proprietary|internal\s*only|"
    r"do\s*not\s*distribute|restricted|classified|"
    r"trade\s*secret|private\s*and\s*confidential|"
    r"not\s*for\s*public|nda|non[_\-]?disclosure)\b"
)

_PATTERNS = {
    "password":     _RE_PASSWORD,
    "api_key":      _RE_API_KEY,
    "financial":    _RE_FINANCIAL,
    "pii":          _RE_PII,
    "confidential": _RE_CONFIDENTIAL,
}


# ═══════════════════════════════════════════════════════════════════════════
# Structural features
# ═══════════════════════════════════════════════════════════════════════════

def _text_entropy(text: str) -> float:
    """Compute Shannon entropy of text at the character level."""
    if not text:
        return 0.0
    freq = Counter(text)
    length = len(text)
    return -sum(
        (c / length) * math.log2(c / length)
        for c in freq.values() if c > 0
    )


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def extract_features(email_dict: Dict) -> Dict[str, float]:
    """
    Convert one parsed email dict into a feature dict
    whose keys match config.FEATURE_NAMES.
    """
    subj = str(email_dict.get("subject", "") or "")
    body = str(email_dict.get("body", "") or "")
    text = subj + " " + body

    # Structural
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    recipient_count = email_dict.get("recipient_count", 0)
    attachment_count = email_dict.get("attachment_count", 0)
    entropy = _text_entropy(text)

    # Sensitive indicators (counts)
    counts = {}
    has_flags = {}
    for name, pattern in _PATTERNS.items():
        matches = pattern.findall(text)
        counts[name] = len(matches)
        has_flags[name] = 1.0 if len(matches) > 0 else 0.0

    return {
        "word_count":        float(word_count),
        "char_count":        float(char_count),
        "recipient_count":   float(recipient_count),
        "attachment_count":  float(attachment_count),
        "text_entropy":      entropy,
        "password_count":    float(counts["password"]),
        "api_key_count":     float(counts["api_key"]),
        "financial_count":   float(counts["financial"]),
        "pii_count":         float(counts["pii"]),
        "confidential_count":float(counts["confidential"]),
        "has_password":      has_flags["password"],
        "has_api_key":       has_flags["api_key"],
        "has_financial":     has_flags["financial"],
        "has_pii":           has_flags["pii"],
        "has_confidential":  has_flags["confidential"],
    }


def extract_features_batch(emails: List[Dict]) -> np.ndarray:
    """Return (N, len(FEATURE_NAMES)) numpy array in canonical order."""
    rows = []
    for em in emails:
        feat = extract_features(em)
        rows.append([feat[f] for f in FEATURE_NAMES])
    return np.array(rows, dtype=np.float64)
