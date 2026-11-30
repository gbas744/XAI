"""
Figure generation module.
Produces all paper-ready figures from evaluation results.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIGURES_DIR, PLOT_DPI, LEVEL_ORDER


def plot_confusion_matrix(cm: np.ndarray, title: str = "Confusion Matrix",
                          save_path: str = None):
    """Publication-quality confusion matrix heatmap."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LEVEL_ORDER, yticklabels=LEVEL_ORDER,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Figures] Confusion matrix saved → {save_path}")


def plot_predicted_vs_true(y_test, y_pred, save_path=None):
    """Scatter plot of predicted vs true sensitivity scores."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "predicted_vs_true.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, s=8, color="#2980b9")
    lims = [0, max(max(y_test), max(y_pred)) + 5]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y=x)")
    ax.set_xlabel("True Sensitivity Score", fontsize=12)
    ax.set_ylabel("Predicted Sensitivity Score", fontsize=12)
    ax.set_title("Predicted vs. True Sensitivity Scores", fontsize=13,
                 fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Figures] Predicted vs True saved → {save_path}")


def plot_score_distribution(scores, save_path=None):
    """Histogram of sensitivity score distribution."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "score_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(scores, bins=50, color="#2980b9", edgecolor="white", alpha=0.85)

    # Mark level boundaries
    for threshold, label in [(25, "MEDIUM"), (50, "HIGH"), (75, "CRITICAL")]:
        ax.axvline(threshold, color="#e74c3c", linestyle="--", linewidth=1.2)
        ax.text(threshold + 1, ax.get_ylim()[1] * 0.9, label,
                fontsize=9, color="#e74c3c", rotation=90, va="top")

    ax.set_xlabel("Sensitivity Score", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Sensitivity Scores (Enron Dataset)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Figures] Score distribution saved → {save_path}")


def plot_feature_importance(model, feature_names, save_path=None):
    """Random Forest built-in feature importances."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "rf_feature_importance.png")

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        range(len(feature_names)),
        importances[indices[::-1]],
        color="#2980b9",
        edgecolor="white",
    )
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]], fontsize=9)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title("Random Forest Feature Importances", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Figures] RF importances saved → {save_path}")


def plot_encryption_overhead_table(benchmark_results: dict, save_path=None):
    """Table-style figure showing encryption timing per level."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "encryption_overhead.png")

    rows = []
    for stage, stats in benchmark_results.items():
        if "Encrypt" in stage or "Static" in stage:
            label = stage.replace("\n", " ")
            rows.append([label, f"{stats['mean_ms']:.4f}",
                        f"{stats['median_ms']:.4f}",
                        f"{stats['std_ms']:.4f}"])

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Configuration", "Mean (ms)", "Median (ms)", "Std (ms)"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.6)

    # Style header
    for j in range(4):
        table[0, j].set_facecolor("#2980b9")
        table[0, j].set_text_props(color="white", fontweight="bold")

    plt.title("Encryption Latency Comparison", fontsize=13,
              fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Figures] Encryption overhead table saved → {save_path}")
