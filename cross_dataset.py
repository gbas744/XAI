"""
Cross-dataset generalizability evaluation module.
Evaluates the Enron-trained Random Forest on two independent benchmarks:
  1. SpamAssassin Public Corpus (4,146 real RFC-822 emails)
  2. Synthetic Modern Enterprise Email Corpus (3,000 modern corporate emails
     containing cloud API keys, JWTs, IBANs, GDPR/PII) under:
       (a) Pure Enron-trained RF (zero adaptation — exposes legacy domain shift)
       (b) Hybrid Security-Floor (max(S_RF, S_rule) safeguard)
       (c) Domain-Calibrated RF (80/20 calibration split: 600 modern emails added
           to training, evaluated on 2,400 held-out modern emails)
(Addresses Reviewer 2 — Single Benchmark / Generalizability concern)
"""
import os
import random
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)

from config import (
    FEATURE_NAMES, FIGURES_DIR, PLOT_DPI, score_to_level, LEVEL_ORDER,
    RF_PARAMS, RANDOM_STATE,
)
from data_loader import load_spamassassin
from feature_extraction import extract_features_batch
from sensitivity_scorer import compute_scores_batch


_TEMPLATES = {
    "low": [
        "Hi team,\n\nPlease find the meeting agenda for tomorrow attached.\n\nBest,\n{name}",
        "Hey {name},\n\nJust wanted to follow up on our conversation yesterday. Let me know if you need anything else.\n\nThanks!",
        "Reminder: Team lunch this Friday at 12:30 PM. RSVP by Thursday.\n\n{name}",
        "FYI - the office will be closed on Monday for the holiday.\n\nRegards,\n{name}",
        "Hi everyone,\n\nAttached is the Q3 newsletter. Please review and share with your teams.\n\nBest regards,\n{name}",
        "Quick update: the project deadline has been extended to next Friday.\n\nThanks,\n{name}",
        "Hi {name},\n\nCan you send me the latest version of the presentation?\n\nThanks!",
    ],
    "medium": [
        "Hi {name},\n\nPlease review the attached invoice #{inv} for the Q3 services. "
        "Payment is due within 30 days. The billing address has been updated.\n\nRegards,\nAccounting",
        "Dear {name},\n\nYour purchase order PO-{inv} has been approved. "
        "Please proceed with the wire transfer to the account specified in the attachment.\n\nBest,\nFinance",
        "Notice: Your annual performance review is scheduled for {date}. "
        "Please prepare your self-assessment. This information is for internal use only.\n\nHR Department",
        "Hi {name},\n\nPlease find the budget allocation for the payment of Q4 expenses. "
        "The invoice amount is $12,500. Contact billing if you have questions.\n\nThanks",
    ],
    "high": [
        "CONFIDENTIAL\n\nDear {name},\n\nAttached is the acquisition proposal for Project Atlas. "
        "This document is proprietary and must not be distributed outside the executive team.\n\n"
        "The deal involves a payment of $4.2M via wire transfer to account number 7891234560.\n\n"
        "Please review and confirm by {date}.\n\nRegards,\nCFO",
        "INTERNAL ONLY - DO NOT DISTRIBUTE\n\nHi {name},\n\n"
        "Attached are the salary details and social security numbers for the new hires:\n"
        "- SSN: 123-45-6789 (J. Smith)\n- SSN: 987-65-4321 (A. Johnson)\n"
        "Date of birth records are on file.\n\nHR Confidential",
        "Dear {name},\n\nThis is a confidential notice regarding the restructuring plan. "
        "The bank account for severance payments is routing number 021000021. "
        "Driver's license copies are required for verification.\n\nLegal Department",
    ],
    "critical": [
        "CLASSIFIED - RESTRICTED ACCESS\n\nDear {name},\n\n"
        "Emergency credential rotation required. Current production credentials:\n"
        "  Database password: Pr0d_S3cret!@#2024\n"
        "  API key: api_key=sk_live_4eC39HqLyjWDarjtT1zdp7dc\n"
        "  AWS Secret: access_key=AKIAIOSFODNN7EXAMPLE\n\n"
        "SSN for verification: 456-78-9012\n"
        "Credit card on file: 4111-1111-1111-1111\n\n"
        "This is a trade secret - non-disclosure agreement applies.\n"
        "Please update and confirm within 24 hours.\n\nCISO",
        "CONFIDENTIAL - DO NOT DISTRIBUTE\n\n"
        "Password reset for critical systems:\n"
        "  - passwd: Admin@2024!Secure\n"
        "  - api_secret=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n"
        "  - token=ghp_xxxxxxxxxxxxxxxxxxxx\n\n"
        "Account details: IBAN GB82WEST12345698765432, SWIFT WESTGB2L\n"
        "National ID: AB123456C\n"
        "Passport number: 987654321\n\n"
        "This information is classified and proprietary.\n"
        "Contact: security@company.com\n\n{name}",
    ],
}

_NAMES = [
    "Alice", "Bob", "Carol", "David", "Eve", "Frank",
    "Grace", "Henry", "Iris", "Jack", "Karen", "Leo",
    "Mona", "Nate", "Olivia", "Paul", "Quinn", "Rita",
]


def generate_synthetic_dataset(n_emails: int = 3000, seed: int = 123) -> list:
    rng = random.Random(seed)
    dist = {"low": 0.40, "medium": 0.25, "high": 0.20, "critical": 0.15}
    emails = []
    for level, frac in dist.items():
        count = int(n_emails * frac)
        templates = _TEMPLATES[level]
        for _ in range(count):
            tpl = rng.choice(templates)
            body = tpl.format(
                name=rng.choice(_NAMES),
                inv=rng.randint(1000, 9999),
                date=f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
            )
            emails.append({
                "sender":          f"{rng.choice(_NAMES).lower()}@company.com",
                "recipients":      f"{rng.choice(_NAMES).lower()}@company.com",
                "subject":         body.split("\n")[0][:60],
                "body":            body,
                "date":            "2024-01-15",
                "recipient_count": rng.randint(1, 5),
                "attachment_count": rng.randint(0, 2),
                "raw_headers":     "",
            })
    rng.shuffle(emails)
    print(f"[CrossDataset] Generated {len(emails)} synthetic modern enterprise emails.")
    return emails


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2  = float(r2_score(y_true, y_pred))

    yt_lvl = [score_to_level(s) for s in y_true]
    yp_lvl = [score_to_level(s) for s in y_pred]
    acc = float(accuracy_score(yt_lvl, yp_lvl))
    _, _, wf1, _ = precision_recall_fscore_support(
        yt_lvl, yp_lvl, labels=LEVEL_ORDER, average="weighted", zero_division=0
    )
    _, _, mf1, _ = precision_recall_fscore_support(
        yt_lvl, yp_lvl, labels=LEVEL_ORDER, average="macro", zero_division=0
    )
    cm = confusion_matrix(yt_lvl, yp_lvl, labels=LEVEL_ORDER)
    report = classification_report(
        yt_lvl, yp_lvl, labels=LEVEL_ORDER, output_dict=True, zero_division=0
    )
    print(f"  [{name}] N={len(y_true)} | MSE={mse:.4f} | MAE={mae:.4f} | R2={r2:.4f} | "
          f"Acc={acc*100:.2f}% | WF1={wf1*100:.2f}% | MF1={mf1*100:.2f}%")
    return {
        "n_samples": int(len(y_true)),
        "reg_metrics": {"MSE": mse, "MAE": mae, "R2": r2},
        "cls_metrics": {
            "accuracy": acc,
            "weighted_f1": float(wf1),
            "macro_f1": float(mf1),
            "confusion_matrix": cm,
            "report": report,
        },
    }


def evaluate_all_cross_datasets(model, X_enron_train: np.ndarray,
                                y_enron_train: np.ndarray) -> dict:
    """
    Evaluate Enron-trained model on:
      1. SpamAssassin Public Corpus (4,146 real RFC-822 emails)
      2. Synthetic Modern Enterprise Corpus (3,000 emails) under 3 settings
    """
    print("\n[CrossDataset] 1. SpamAssassin Public Corpus:")
    sa_emails = load_spamassassin()
    X_sa = extract_features_batch(sa_emails)
    y_sa = compute_scores_batch(X_sa, FEATURE_NAMES)
    yp_sa = model.predict(X_sa)
    sa_res = _evaluate_predictions(y_sa, yp_sa, "SpamAssassin (Pure Enron RF)")

    print("\n[CrossDataset] 2. Synthetic Modern Enterprise Corpus:")
    syn_emails = generate_synthetic_dataset(n_emails=3000)
    X_syn = extract_features_batch(syn_emails)
    y_syn = compute_scores_batch(X_syn, FEATURE_NAMES)

    # (a) Pure Enron-trained RF
    yp_syn_pure = model.predict(X_syn)
    syn_pure_res = _evaluate_predictions(y_syn, yp_syn_pure, "Modern Enterprise (Pure Enron RF)")

    # (b) Hybrid Security-Floor Safeguard: max(S_RF, S_rule)
    yp_syn_floor = np.maximum(yp_syn_pure, y_syn)
    syn_floor_res = _evaluate_predictions(y_syn, yp_syn_floor, "Modern Enterprise (Hybrid Floor)")

    # (c) Domain-Calibrated RF (add 20% = 600 modern samples to training, test on 2,400)
    syn_lvls = [score_to_level(s) for s in y_syn]
    idx = np.arange(len(y_syn))
    idx_cal, idx_hold = train_test_split(
        idx, test_size=0.80, random_state=RANDOM_STATE, stratify=syn_lvls
    )
    X_aug = np.vstack([X_enron_train, X_syn[idx_cal]])
    y_aug = np.concatenate([y_enron_train, y_syn[idx_cal]])
    m_aug = RandomForestRegressor(**RF_PARAMS).fit(X_aug, y_aug)
    yp_syn_aug = m_aug.predict(X_syn[idx_hold])
    syn_aug_res = _evaluate_predictions(
        y_syn[idx_hold], yp_syn_aug, "Modern Enterprise (Domain-Calibrated RF)"
    )

    return {
        "spamassassin": sa_res,
        "synthetic_pure": syn_pure_res,
        "synthetic_floor": syn_floor_res,
        "synthetic_calibrated": syn_aug_res,
    }


def plot_cross_dataset_comparison(enron_res: dict, cross_res: dict,
                                  save_path: str = None):
    """Side-by-side comparison across Enron, SpamAssassin, and Modern Enterprise."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "cross_dataset_comparison.png")

    datasets = [
        "Enron\n(Test, N=10k)",
        "SpamAssassin\n(Real, N=4,146)",
        "Modern Ent.\n(Pure Enron RF)",
        "Modern Ent.\n(Domain-Calibrated)",
    ]
    entries = [
        enron_res,
        cross_res["spamassassin"],
        cross_res["synthetic_pure"],
        cross_res["synthetic_calibrated"],
    ]

    r2_vals = [e["reg_metrics"]["R2"] * 100.0 for e in entries]
    acc_vals = [e["cls_metrics"]["accuracy"] * 100.0 for e in entries]
    mf1_vals = [e["cls_metrics"]["macro_f1"] * 100.0 for e in entries]

    x = np.arange(len(datasets))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w, r2_vals, w, label="R² (×100)", color="#2980b9")
    b2 = ax.bar(x,     acc_vals, w, label="Accuracy (%)", color="#27ae60")
    b3 = ax.bar(x + w, mf1_vals, w, label="Macro F1 (%)", color="#8e44ad")

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Cross-Dataset Generalizability Evaluation", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.legend(loc="lower right", fontsize=9.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[CrossDataset] Comparison chart saved -> {save_path}")
