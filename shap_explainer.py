"""
SHAP explainability and quantitative interpretability module.
Generates global (summary beeswarm & bar) and local (waterfall & force) SHAP plots
and computes quantitative interpretability metrics:
  - Local additivity fidelity error
  - Top-k attribution concentration & semantic vs structural share
  - Cross-fold SHAP importance stability (Spearman rho, Kendall tau, Pearson r, Top-5 Jaccard)
"""
import os
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr, kendalltau, pearsonr

from config import FEATURE_NAMES, FIGURES_DIR, PLOT_DPI

_SEMANTIC_FEATURES = {
    "password_count", "api_key_count", "financial_count",
    "pii_count", "confidential_count",
    "has_password", "has_api_key", "has_financial",
    "has_pii", "has_confidential",
}


def compute_shap_values(model, X_test: np.ndarray,
                        max_samples: int = 2000,
                        seed: int = 42):
    """
    Use TreeExplainer for exact SHAP values on the Random Forest.
    If X_test is larger than max_samples, draw a stratified/diverse subsample
    that retains rare HIGH/CRITICAL rows alongside LOW/MEDIUM rows.
    """
    explainer = shap.TreeExplainer(model)

    if X_test.shape[0] > max_samples:
        preds = model.predict(X_test)
        rng = np.random.RandomState(seed)
        high_idx = np.where(preds >= 25.0)[0]
        low_idx = np.where(preds < 25.0)[0]
        n_high = min(len(high_idx), max_samples // 2)
        n_low = max_samples - n_high
        sel_high = rng.choice(high_idx, n_high, replace=False) if n_high > 0 else np.array([], dtype=int)
        sel_low = rng.choice(low_idx, min(len(low_idx), n_low), replace=False)
        idx = np.concatenate([sel_high, sel_low])
        rng.shuffle(idx)
        X_sample = X_test[idx]
    else:
        X_sample = X_test

    shap_values = explainer.shap_values(X_sample)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])

    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(X_sample.shape[0], base_val),
        data=X_sample,
        feature_names=FEATURE_NAMES,
    )
    print(f"[SHAP] Computed SHAP values for {X_sample.shape[0]} samples (base={base_val:.4f}).")
    return explanation, explainer


def plot_summary(explanation, save_path: str = None):
    """Global SHAP summary (beeswarm) plot."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "shap_summary.png")

    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        explanation.values, explanation.data,
        feature_names=FEATURE_NAMES,
        max_display=12,
        show=False, plot_size=None,
    )
    plt.title("Global SHAP Feature Impact Summary", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[SHAP] Summary plot saved -> {save_path}")


def plot_summary_bar(explanation, save_path: str = None):
    """Global SHAP bar plot (mean |SHAP|)."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "shap_bar.png")

    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(
        explanation.values, explanation.data,
        feature_names=FEATURE_NAMES,
        plot_type="bar",
        max_display=12,
        show=False, plot_size=None,
    )
    plt.title("Global Mean |SHAP| Attribution Magnitude", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[SHAP] Bar plot saved -> {save_path}")


def plot_waterfall(explanation, index: int, label: str = "",
                   save_path: str = None):
    """Local waterfall plot for one sample."""
    if save_path is None:
        tag = label.lower().replace(" ", "_") if label else str(index)
        save_path = os.path.join(FIGURES_DIR, f"shap_waterfall_{tag}.png")

    plt.figure(figsize=(9, 5.5))
    shap.waterfall_plot(explanation[index], max_display=10, show=False)
    if label:
        plt.title(f"Local SHAP Explanation — {label}", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[SHAP] Waterfall ({label or index}) saved -> {save_path}")


def plot_force(explanation, index: int, label: str = "",
               save_path: str = None):
    """Local force plot for one sample (rendered cleanly with matplotlib)."""
    if save_path is None:
        tag = label.lower().replace(" ", "_") if label else str(index)
        save_path = os.path.join(FIGURES_DIR, f"shap_force_{tag}.png")

    shap.force_plot(
        float(explanation[index].base_values),
        np.round(explanation[index].values, 2),
        np.round(explanation[index].data, 2),
        feature_names=FEATURE_NAMES,
        contribution_threshold=0.04,
        text_rotation=18,
        figsize=(14, 3.4),
        matplotlib=True,
        show=False,
    )
    # Prevent overlap of SHAP's 'higher' and 'lower' axis labels near f(x)
    fig = plt.gcf()
    for ax in fig.axes:
        for txt in ax.texts:
            content = txt.get_text().strip()
            if "higher" in content:
                x, y = txt.get_position()
                txt.set_position((x - 16, y + 0.03))
            elif "lower" in content:
                x, y = txt.get_position()
                txt.set_position((x + 16, y + 0.03))
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[SHAP] Force plot ({label or index}) saved -> {save_path}")


def compute_feature_importance_ranking(explanation):
    """Return feature names ranked by mean |SHAP| globally."""
    mean_abs = np.abs(explanation.values).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    order = np.argsort(-mean_abs)
    ranking = [(FEATURE_NAMES[i], float(mean_abs[i]), float(mean_abs[i] / total * 100.0)) for i in order]
    print("[SHAP] Global feature ranking (mean |SHAP|):")
    for rank, (name, val, pct) in enumerate(ranking, 1):
        print(f"        {rank:2d}. {name:22s}  {val:8.4f}  ({pct:5.2f}%)")
    return ranking


def compute_interpretability_metrics(model, explanation,
                                     fold_models_and_X: list = None,
                                     fold_shap_samples: int = 500):
    """
    Compute quantitative XAI metrics:
      1. Local additivity error: |f(x) - (phi_0 + sum(phi_i))|
      2. Attribution concentration: Top-3 / Top-5 share & Semantic vs Structural ratio
      3. Cross-fold SHAP stability across CV folds (Spearman, Kendall, Pearson, Top-5 Jaccard)
    """
    preds = model.predict(explanation.data)
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    add_errors = np.abs(preds - reconstructed)

    mean_abs = np.abs(explanation.values).mean(axis=0)
    total_abs = float(mean_abs.sum()) or 1.0
    sorted_abs = np.sort(mean_abs)[::-1]
    top3_share = float(sorted_abs[:3].sum() / total_abs)
    top5_share = float(sorted_abs[:5].sum() / total_abs)

    semantic_idx = [i for i, n in enumerate(FEATURE_NAMES) if n in _SEMANTIC_FEATURES]
    semantic_share = float(mean_abs[semantic_idx].sum() / total_abs)
    structural_share = float(1.0 - semantic_share)

    metrics = {
        "n_explained": int(explanation.values.shape[0]),
        "additivity_max_error": float(add_errors.max()),
        "additivity_mae": float(add_errors.mean()),
        "top3_attribution_share": top3_share,
        "top5_attribution_share": top5_share,
        "semantic_attribution_share": semantic_share,
        "structural_attribution_share": structural_share,
    }

    if fold_models_and_X and len(fold_models_and_X) >= 2:
        rng = np.random.RandomState(42)
        fold_vectors = []
        fold_top5_sets = []
        for m, X_val in fold_models_and_X:
            if X_val.shape[0] > fold_shap_samples:
                idx = rng.choice(X_val.shape[0], fold_shap_samples, replace=False)
                Xs = X_val[idx]
            else:
                Xs = X_val
            sv = shap.TreeExplainer(m).shap_values(Xs)
            vec = np.abs(sv).mean(axis=0)
            fold_vectors.append(vec)
            top5 = set(np.argsort(-vec)[:5].tolist())
            fold_top5_sets.append(top5)

        spearman_vals, kendall_vals, pearson_vals, jaccard_vals = [], [], [], []
        for i, j in itertools.combinations(range(len(fold_vectors)), 2):
            v1, v2 = fold_vectors[i], fold_vectors[j]
            spearman_vals.append(float(spearmanr(v1, v2).statistic))
            kendall_vals.append(float(kendalltau(v1, v2).statistic))
            pearson_vals.append(float(pearsonr(v1, v2).statistic))
            inter = len(fold_top5_sets[i] & fold_top5_sets[j])
            union = len(fold_top5_sets[i] | fold_top5_sets[j])
            jaccard_vals.append(inter / union if union else 1.0)

        metrics["cross_fold_stability"] = {
            "n_folds": len(fold_vectors),
            "spearman_mean": float(np.mean(spearman_vals)),
            "spearman_std": float(np.std(spearman_vals)),
            "kendall_mean": float(np.mean(kendall_vals)),
            "kendall_std": float(np.std(kendall_vals)),
            "pearson_mean": float(np.mean(pearson_vals)),
            "pearson_std": float(np.std(pearson_vals)),
            "top5_jaccard_mean": float(np.mean(jaccard_vals)),
        }

    print("\n[SHAP Quantitative Interpretability Metrics]")
    print(f"  Additivity Max Error : {metrics['additivity_max_error']:.2e}  "
          f"(MAE: {metrics['additivity_mae']:.2e})")
    print(f"  Top-3 Share          : {metrics['top3_attribution_share']*100:.2f}%  "
          f"| Top-5 Share: {metrics['top5_attribution_share']*100:.2f}%")
    print(f"  Semantic vs Struct   : {metrics['semantic_attribution_share']*100:.2f}% vs "
          f"{metrics['structural_attribution_share']*100:.2f}%")
    if "cross_fold_stability" in metrics:
        st = metrics["cross_fold_stability"]
        print(f"  Cross-Fold Stability : Spearman rho={st['spearman_mean']:.4f} +/- {st['spearman_std']:.4f}, "
              f"Pearson r={st['pearson_mean']:.4f}, Kendall tau={st['kendall_mean']:.4f}, "
              f"Top-5 Jaccard={st['top5_jaccard_mean']:.4f}")
    return metrics
