"""
Generates a clean, publication-quality architecture diagram (architecture_diagram.png)
matching the exact implemented pipeline: inline direct-tree RF + hybrid security floor +
tiered AES-ECC encryption, decoupled from the asynchronous SHAP audit worker.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from config import FIGURES_DIR, PLOT_DPI


def _box(ax, x, y, w, h, title, subtitle="", fc="#eef5fc", ec="#1f4e79",
         lw=1.6, title_size=9.5, sub_size=7.6, title_color="#0f2c4c"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.34, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#2c3e50", linespacing=1.28, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#1f4e79", lw=1.8, style="-|>", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=14,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def build_architecture_diagram(save_path=None):
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "architecture_diagram.png")

    fig, ax = plt.subplots(figsize=(14.5, 7.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.5, 0.962,
            "EXPLAINABLE SENSITIVITY-AWARE ADAPTIVE AES\u2013ECC FRAMEWORK ARCHITECTURE",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f2c4c")

    # Outer containers
    ax.add_patch(FancyBboxPatch((0.015, 0.35), 0.142, 0.56,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#f7f9fc", edgecolor="#7f8c8d", linewidth=1.3, zorder=1))
    ax.text(0.086, 0.885, "1. DATA INGESTION", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#34495e")

    ax.add_patch(FancyBboxPatch((0.18, 0.35), 0.625, 0.56,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#f2f7fd", edgecolor="#2980b9", linewidth=1.6, zorder=1))
    ax.text(0.4925, 0.885, "2. INLINE REAL-TIME POLICY & ENCRYPTION PATH (0.54\u20131.24 ms)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1f4e79")

    ax.add_patch(FancyBboxPatch((0.18, 0.03), 0.625, 0.275,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#fef9ef", edgecolor="#d68910", linewidth=1.5, linestyle="--", zorder=1))
    ax.text(0.54, 0.282, "3. ASYNCHRONOUS XAI AUDIT WORKER (NON-BLOCKING OFF CRITICAL PATH)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9c640c")

    ax.add_patch(FancyBboxPatch((0.828, 0.03), 0.157, 0.88,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#f4fbf7", edgecolor="#27ae60", linewidth=1.4, zorder=1))
    ax.text(0.9065, 0.885, "4. SECURE OUTPUT", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#1e8449")

    # Stage 1 boxes
    _box(ax, 0.026, 0.65, 0.12, 0.19, "Enterprise Emails",
         "Enron / SpamAssassin /\nModern Enterprise\n(Raw RFC-822 / MIME)",
         fc="#ffffff", ec="#5d6d7e")
    _box(ax, 0.026, 0.38, 0.12, 0.21, "RFC-822 Parser",
         "Headers (From, To, Subj)\nMultipart text/plain\nUTF-8 Normalization\nAttachment Metadata",
         fc="#ffffff", ec="#5d6d7e")

    # Stage 2 boxes
    _box(ax, 0.195, 0.40, 0.145, 0.43, "Feature Extraction",
         "15-D Canonical Vector\n\n\u2022 5 Structural\n  (words, chars, entropy)\n\u2022 5 Regex Counts\n  (PWD, API, FIN, PII, CONF)\n\u2022 5 Binary Flags",
         fc="#ffffff", ec="#2980b9", sub_size=7.4)

    _box(ax, 0.372, 0.64, 0.175, 0.19, "Rule-Based Scorer",
         "Weighted Risk Sum\nScore = min(100, \u03a3 W_i F_i)\nTarget Labels & Floor",
         fc="#ffffff", ec="#2980b9")

    _box(ax, 0.372, 0.40, 0.175, 0.19, "Random Forest (200 Trees)",
         "Direct Cython tree_.predict\n(0.848 ms single /\n0.144 ms Batch-100)",
         fc="#e8f4fd", ec="#1f4e79")

    _box(ax, 0.580, 0.64, 0.210, 0.19, "Adaptive Policy Generator",
         "Hybrid Security Floor:\nS_safe = max(S_RF, S_rule)\nTiers: LOW / MED / HIGH / CRIT",
         fc="#e8f4fd", ec="#1f4e79")

    _box(ax, 0.580, 0.40, 0.210, 0.19, "Hybrid AES\u2013ECC Engine",
         "LOW: AES-128 + SHA-256\nMED: AES-192 + ECC + SHA-256\nHIGH: AES-256 + ECC + SHA3-256\nCRIT: AES-256 + ECC + SHA3-512",
         fc="#eafaf1", ec="#1e8449", sub_size=7.0)

    # Stage 3 boxes
    _box(ax, 0.195, 0.06, 0.18, 0.18, "Audit Trigger Queue",
         "Triggered on HIGH / CRITICAL\nalerts or compliance sampling\n(Zero send-path delay)",
         fc="#ffffff", ec="#d68910", title_color="#9c640c")

    _box(ax, 0.408, 0.06, 0.185, 0.18, "SHAP TreeExplainer",
         "Exact Additive Shapley Values\nf(x) = \u03c6_0 + \u03a3 \u03c6_j\n(1.725 ms offline; err < 10\u207b\u00b9\u00b2)",
         fc="#ffffff", ec="#d68910", title_color="#9c640c")

    _box(ax, 0.625, 0.06, 0.165, 0.18, "XAI Audit Artifacts",
         "Global Beeswarm & Ranks\nLocal Waterfall & Force Plots\nCross-Fold Stability (\u03c1=0.987)",
         fc="#ffffff", ec="#d68910", title_color="#9c640c")

    # Stage 4 boxes
    _box(ax, 0.841, 0.44, 0.132, 0.36, "Encrypted Payload\n& Transport",
         "AES Ciphertext + IV\nECDH Ephemeral Key\n(when ECC enabled)\nSHA-2 / SHA-3 Digest",
         fc="#ffffff", ec="#27ae60", title_color="#1e8449")

    _box(ax, 0.841, 0.06, 0.132, 0.24, "Compliance &\nAudit Store",
         "Policy Tier Log\nSHAP Attribution\nRecord for Security\nOfficers",
         fc="#ffffff", ec="#27ae60", title_color="#1e8449")

    # Clear arrows terminating cleanly outside rounded pads
    _arrow(ax, 0.086, 0.642, 0.086, 0.598, color="#5d6d7e")
    _arrow(ax, 0.154, 0.49, 0.187, 0.58, color="#5d6d7e")
    _arrow(ax, 0.348, 0.72, 0.364, 0.735, color="#1f4e79")
    _arrow(ax, 0.348, 0.51, 0.364, 0.495, color="#1f4e79")
    _arrow(ax, 0.555, 0.735, 0.572, 0.735, color="#1f4e79")
    _arrow(ax, 0.555, 0.495, 0.572, 0.695, color="#1f4e79")
    _arrow(ax, 0.685, 0.632, 0.685, 0.598, color="#1e8449")
    _arrow(ax, 0.798, 0.495, 0.833, 0.59, color="#1e8449")

    # Async trigger from RF straight down to Audit Queue (clean vertical path, no banner overlap!)
    _arrow(ax, 0.41, 0.392, 0.285, 0.248, color="#d68910", ls="--", lw=1.7)
    _arrow(ax, 0.383, 0.15, 0.400, 0.15, color="#d68910")
    _arrow(ax, 0.601, 0.15, 0.617, 0.15, color="#d68910")
    _arrow(ax, 0.798, 0.15, 0.833, 0.17, color="#27ae60")

    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Architecture] Diagram saved -> {save_path}")


if __name__ == "__main__":
    build_architecture_diagram()
