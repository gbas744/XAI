"""
Main pipeline — run_pipeline.py
Orchestrates the entire framework:
  1. Load & parse 50,000 Enron emails
  2. Extract 15 structural + sensitivity features
  3. Compute rule-based sensitivity scores & levels
  4. 80/20 stratified holdout (40k train / 10k test) + 5-fold Stratified CV
  5. Feature ablations (Full 15 vs Struct+Binary vs TF-IDF+Struct)
  6. Generate evaluation figures
  7. SHAP global/local plots (beeswarm, bar, waterfall, force) + XAI metrics
  8. Encryption verification + empirical latency & payload scaling benchmark
  9. Cross-dataset evaluation (SpamAssassin real corpus + Modern Enterprise)
 10. Save results_summary.json for exact paper reporting

Usage:
    cd code/
    python run_pipeline.py
"""
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np

from config import (
    FEATURE_NAMES, FIGURES_DIR, RESULTS_DIR, MAX_EMAILS, DATA_DIR,
    score_to_level, LEVEL_ORDER,
)
from data_loader import load_enron_csv
from feature_extraction import extract_features_batch
from sensitivity_scorer import compute_scores_batch, classify_levels_batch
from model_trainer import (
    train_model, run_cross_validation, run_feature_ablations, save_model,
)
from shap_explainer import (
    compute_shap_values, plot_summary, plot_summary_bar,
    plot_waterfall, plot_force, compute_feature_importance_ranking,
    compute_interpretability_metrics,
)
from encryption_engine import encrypt_email, decrypt_email
from latency_benchmark import (
    benchmark_pipeline_stages, print_benchmark_table,
    plot_latency_comparison, measure_resource_usage,
)
from cross_dataset import (
    evaluate_all_cross_datasets, plot_cross_dataset_comparison,
)
from generate_figures import (
    plot_confusion_matrix, plot_predicted_vs_true,
    plot_score_distribution, plot_feature_importance,
    plot_encryption_overhead_table,
)


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    return obj


def main():
    t_start = time.time()

    # 1. Load Enron emails
    print("\n" + "=" * 64)
    print("PHASE 1: Data Loading (Enron Email Dataset)")
    print("=" * 64)
    csv_path = os.path.join(DATA_DIR, "emails.csv")
    if not os.path.exists(csv_path):
        print(f"[ERROR] Enron CSV not found at {csv_path}")
        sys.exit(1)

    emails = load_enron_csv(csv_path, max_rows=MAX_EMAILS)

    # 2. Feature Extraction
    print("\n" + "=" * 64)
    print("PHASE 2: Feature Extraction")
    print("=" * 64)
    X = extract_features_batch(emails)
    print(f"[Features] Matrix shape: {X.shape}")

    # 3. Rule-based sensitivity scoring
    print("\n" + "=" * 64)
    print("PHASE 3: Sensitivity Scoring")
    print("=" * 64)
    y = compute_scores_batch(X, FEATURE_NAMES)
    levels = classify_levels_batch(y)
    class_counts = {lbl: levels.count(lbl) for lbl in LEVEL_ORDER}
    class_dist = {lbl: class_counts[lbl] / len(levels) for lbl in LEVEL_ORDER}
    for lbl in LEVEL_ORDER:
        cnt = class_counts[lbl]
        print(f"  {lbl:9s}: {cnt:6d}  ({100.0 * cnt / len(levels):.2f}%)")

    # 4. Holdout Model Training + 5-Fold Stratified CV
    print("\n" + "=" * 64)
    print("PHASE 4: Holdout Training & 5-Fold Cross-Validation")
    print("=" * 64)
    result = train_model(X, y, emails=emails)
    model = result["model"]
    save_model(model)

    cv_res = run_cross_validation(X, y, n_splits=5)

    # 5. Feature Ablations
    print("\n" + "=" * 64)
    print("PHASE 5: Feature Ablation Experiments")
    print("=" * 64)
    abl_res = run_feature_ablations(
        emails, X, y, result["idx_train"], result["idx_test"]
    )

    # 6. Standard Evaluation Figures
    print("\n" + "=" * 64)
    print("PHASE 6: Evaluation Figures")
    print("=" * 64)
    cm = result["cls_metrics"]["confusion_matrix"]
    plot_confusion_matrix(cm, title="Confusion Matrix — Enron Test Set (N=10,000)")
    plot_predicted_vs_true(result["y_test"], result["y_pred"])
    plot_score_distribution(y)
    plot_feature_importance(model, FEATURE_NAMES)

    # 7. SHAP Explainability Analysis & Quantitative Metrics
    print("\n" + "=" * 64)
    print("PHASE 7: SHAP Explainability & Interpretability Metrics")
    print("=" * 64)
    explanation, explainer = compute_shap_values(
        model, result["X_test"], max_samples=2000
    )
    plot_summary(explanation)
    plot_summary_bar(explanation)
    shap_ranking = compute_feature_importance_ranking(explanation)
    xai_metrics = compute_interpretability_metrics(
        model, explanation, fold_models_and_X=cv_res["fold_models_and_X"]
    )

    # Local explanations (Waterfall + Force) for representative emails
    y_pred_expl = model.predict(explanation.data)
    pred_levels_expl = [score_to_level(s) for s in y_pred_expl]
    local_examples = {}
    for target_level in ["CRITICAL", "HIGH", "LOW"]:
        indices = [i for i, l in enumerate(pred_levels_expl) if l == target_level]
        if indices:
            # Pick a representative sample (non-saturated if possible for CRITICAL/HIGH)
            idx = indices[0]
            if target_level == "CRITICAL":
                for cand in indices:
                    if 75.0 <= y_pred_expl[cand] <= 99.5:
                        idx = cand
                        break
            plot_waterfall(explanation, idx, label=f"{target_level} Email")
            if target_level in ("CRITICAL", "HIGH"):
                plot_force(explanation, idx, label=f"{target_level} Email")
            row_vals = {FEATURE_NAMES[j]: float(explanation.data[idx, j]) for j in range(len(FEATURE_NAMES))}
            row_shap = {FEATURE_NAMES[j]: float(explanation.values[idx, j]) for j in range(len(FEATURE_NAMES))}
            local_examples[target_level] = {
                "base_value": float(explanation.base_values[idx]),
                "predicted_score": float(y_pred_expl[idx]),
                "features": row_vals,
                "shap_values": row_shap,
            }
            print(f"  -> {target_level} sample: base={explanation.base_values[idx]:.2f}, "
                  f"pred={y_pred_expl[idx]:.2f}")

    # 8. Encryption Verification + Empirical Latency Benchmark
    print("\n" + "=" * 64)
    print("PHASE 8: Hybrid Encryption & Empirical Latency Breakdown")
    print("=" * 64)
    sample_body = emails[0]["body"].encode("utf-8") or b"Test enterprise payload"
    for level in LEVEL_ORDER:
        packet = encrypt_email(sample_body, level)
        decrypted = decrypt_email(packet)
        ok = decrypted == sample_body
        print(f"  {level:9s}  AES-{packet['policy']['aes_bits']}  "
              f"ECC={'Yes' if packet['policy']['use_ecc'] else 'No':3s}  "
              f"Hash={packet['policy']['hash_func']:10s}  "
              f"CT={len(packet['ciphertext'])} bytes  "
              f"Integrity={'OK' if ok else 'FAIL'}")

    bench_results = benchmark_pipeline_stages(
        emails[:200], model, class_distribution=class_dist, n_iter=100
    )
    print_benchmark_table(bench_results)
    plot_latency_comparison(bench_results)
    plot_encryption_overhead_table(bench_results["stages"])

    res_usage = measure_resource_usage()
    print(f"\n[Resources] CPU: {res_usage['cpu_percent']:.1f}%  "
          f"RSS: {res_usage['rss_mb']:.1f} MB  "
          f"VMS: {res_usage['vms_mb']:.1f} MB")

    # 9. Cross-Dataset Generalizability (SpamAssassin + Modern Enterprise)
    print("\n" + "=" * 64)
    print("PHASE 9: Cross-Dataset Evaluation")
    print("=" * 64)
    cross_res = evaluate_all_cross_datasets(
        model, result["X_train"], result["y_train"]
    )
    enron_res = {
        "reg_metrics": result["reg_metrics"],
        "cls_metrics": result["cls_metrics"],
    }
    plot_cross_dataset_comparison(enron_res, cross_res)
    plot_confusion_matrix(
        cross_res["spamassassin"]["cls_metrics"]["confusion_matrix"],
        title="Confusion Matrix — SpamAssassin Corpus (N=4,146)",
        save_path=os.path.join(FIGURES_DIR, "confusion_matrix_spamassassin.png"),
    )
    plot_confusion_matrix(
        cross_res["synthetic_pure"]["cls_metrics"]["confusion_matrix"],
        title="Confusion Matrix — Modern Enterprise (Pure Enron RF)",
        save_path=os.path.join(FIGURES_DIR, "confusion_matrix_synthetic.png"),
    )

    # 10. Save full JSON summary for exact paper reporting
    summary = {
        "enron_total": len(emails),
        "enron_class_counts": class_counts,
        "enron_class_dist": class_dist,
        "enron_holdout": {
            "n_train": int(len(result["y_train"])),
            "n_test": int(len(result["y_test"])),
            "reg_metrics": result["reg_metrics"],
            "cls_metrics": result["cls_metrics"],
        },
        "enron_cv5": {
            "folds": cv_res["folds"],
            "summary": cv_res["summary"],
        },
        "ablations": abl_res,
        "shap": {
            "global_ranking": [{"feature": f, "mean_abs_shap": v, "share_pct": p} for f, v, p in shap_ranking],
            "interpretability_metrics": xai_metrics,
            "local_examples": local_examples,
        },
        "latency_benchmark": bench_results,
        "resources": res_usage,
        "cross_dataset": cross_res,
    }
    summary_path = os.path.join(RESULTS_DIR, "results_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(summary), fh, indent=2)
    print(f"\n[Summary] Saved full results JSON -> {summary_path}")

    elapsed = time.time() - t_start
    print("\n" + "=" * 64)
    print(f"DONE — Total pipeline time: {elapsed:.1f}s")
    print(f"Figures directory: {FIGURES_DIR}")
    for f in sorted(os.listdir(FIGURES_DIR)):
        fpath = os.path.join(FIGURES_DIR, f)
        print(f"  - {f} ({os.path.getsize(fpath)/1024:.0f} KB)")
    print("=" * 64)


if __name__ == "__main__":
    main()
