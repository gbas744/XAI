"""
Latency & Resource Benchmark Module.
Empirically measures per-stage wall-clock latency, throughput, memory, and CPU
against straightforward symmetric baselines (Static AES-128, Static AES-256)
and Static Hybrid (AES-256 + ECC + SHA3-512) across payload sizes and
deployment architectures (Naive Sync vs. Proposed Inline + Async SHAP Audit
vs. Micro-Batch Gateway).
(Directly addresses Reviewer 2 — Limited Technical Novelty concern)
"""
import os
import email as py_email
import platform
import statistics
import time
import numpy as np
import psutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from config import (
    FEATURE_NAMES, FIGURES_DIR, PLOT_DPI, LEVEL_ORDER,
)
from feature_extraction import extract_features
from sensitivity_scorer import compute_sensitivity_score
from model_trainer import fast_rf_predict_single
from encryption_engine import (
    encrypt_email, static_aes128_encrypt,
    static_aes256_encrypt, static_hybrid_aes256_ecc_encrypt,
)


def _stats(times_ms: list) -> dict:
    s = sorted(times_ms)
    n = len(s)
    return {
        "mean_ms":   float(statistics.mean(s)),
        "median_ms": float(statistics.median(s)),
        "std_ms":    float(statistics.stdev(s)) if n > 1 else 0.0,
        "p95_ms":    float(s[min(n - 1, int(n * 0.95))]),
        "p99_ms":    float(s[min(n - 1, int(n * 0.99))]),
    }


def _bench_single(fn, *args, n_iter=100, warmup=10, **kwargs) -> dict:
    for _ in range(warmup):
        fn(*args, **kwargs)
    ts = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
    return _stats(ts)


def _bench_per_email_loop(items, fn, warmup_items=10) -> dict:
    for it in items[:warmup_items]:
        fn(it)
    ts = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
    return _stats(ts)


def get_system_info() -> dict:
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or "x86_64",
        "logical_cores": os.cpu_count(),
        "ram_gb": round(vm.total / (1024 ** 3), 2),
    }


def benchmark_pipeline_stages(sample_emails: list, model,
                              class_distribution: dict = None,
                              n_iter: int = 100) -> dict:
    """
    Comprehensive empirical latency & payload scaling benchmark.
    """
    sample = sample_emails[:200]
    feats = [extract_features(e) for e in sample]
    X = np.array([[f[k] for k in FEATURE_NAMES] for f in feats], dtype=np.float64)
    X_f32 = X.astype(np.float32)

    stages = {}

    # 1. Feature Extraction (per real email)
    stages["Feature Extraction"] = _bench_per_email_loop(sample, extract_features)

    # 2. Rule-Based Scoring (per email)
    stages["Rule-Based Scoring"] = _bench_per_email_loop(feats, compute_sensitivity_score)

    # 3. Naive sklearn single-sample RF predict (with n_jobs=1 to avoid thread pool overhead)
    orig_jobs = model.n_jobs
    model.n_jobs = 1
    stages["RF Single (sklearn)"] = _bench_per_email_loop(
        [X[i:i+1] for i in range(len(sample))], model.predict
    )

    # 4. Optimized Direct Cython tree traversal single-email RF inference
    trees = [est.tree_ for est in model.estimators_]
    stages["RF Single (Direct Tree)"] = _bench_per_email_loop(
        [X_f32[i:i+1] for i in range(len(sample))],
        lambda row: fast_rf_predict_single(trees, row),
    )

    # 5. Micro-batch (batch=100) RF predict amortized per email
    batch_X = X[:100]
    for _ in range(5):
        model.predict(batch_X)
    b_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict(batch_X)
        b_times.append((time.perf_counter() - t0) * 1000.0 / 100.0)
    stages["RF Batch-100 (per email)"] = _stats(b_times)
    model.n_jobs = orig_jobs

    # 6. SHAP TreeExplainer (single email)
    explainer = shap.TreeExplainer(model)
    stages["SHAP TreeExplainer (1 email)"] = _bench_per_email_loop(
        [X[i:i+1] for i in range(min(100, len(sample)))],
        explainer.shap_values,
        warmup_items=5,
    )

    # 7. Encryption per policy level & baselines (2 KB standard email body)
    body_2kb = b"A" * 2048
    for level in LEVEL_ORDER:
        stages[f"Encrypt {level}"] = _bench_single(encrypt_email, body_2kb, level, n_iter=n_iter)
    stages["Static AES-128"] = _bench_single(static_aes128_encrypt, body_2kb, n_iter=n_iter)
    stages["Static AES-256"] = _bench_single(static_aes256_encrypt, body_2kb, n_iter=n_iter)
    stages["Static Hybrid (AES-256+ECC)"] = _bench_single(
        static_hybrid_aes256_ecc_encrypt, body_2kb, n_iter=n_iter
    )

    # 8. Corpus-weighted End-to-End Architecture Modes (2 KB email)
    if class_distribution is None:
        class_distribution = {"LOW": 0.861, "MEDIUM": 0.091, "HIGH": 0.022, "CRITICAL": 0.026}

    weighted_crypto_ms = sum(
        class_distribution[lvl] * stages[f"Encrypt {lvl}"]["mean_ms"]
        for lvl in LEVEL_ORDER
    )
    fe_ms = stages["Feature Extraction"]["mean_ms"]
    rf_sk_ms = stages["RF Single (sklearn)"]["mean_ms"]
    rf_dir_ms = stages["RF Single (Direct Tree)"]["mean_ms"]
    rf_bat_ms = stages["RF Batch-100 (per email)"]["mean_ms"]
    shap_ms = stages["SHAP TreeExplainer (1 email)"]["mean_ms"]

    e2e_modes_2kb = {
        "Static AES-128 (Baseline 1)": stages["Static AES-128"]["mean_ms"],
        "Static AES-256 (Baseline 2)": stages["Static AES-256"]["mean_ms"],
        "Static Hybrid AES-256+ECC (Baseline 3)": stages["Static Hybrid (AES-256+ECC)"]["mean_ms"],
        "Naive Sync (sklearn + Sync SHAP)": fe_ms + rf_sk_ms + shap_ms + weighted_crypto_ms,
        "Proposed Inline (Direct RF + Async SHAP)": fe_ms + rf_dir_ms + weighted_crypto_ms,
        "Proposed Batch-100 Gateway (Async SHAP)": fe_ms + rf_bat_ms + weighted_crypto_ms,
        "Weighted Adaptive Crypto Only": weighted_crypto_ms,
    }

    # 9. Payload Size Scaling (2 KB, 100 KB, 1 MB, 5 MB)
    # Note: Feature extraction + RF classification stay constant (text/headers only)
    # while encryption + hashing scale with payload/attachment size.
    payload_sizes = [("2 KB", 2048), ("100 KB", 102400), ("1 MB", 1048576), ("5 MB", 5242880)]
    scaling = {}
    inline_ml_ms = fe_ms + rf_dir_ms
    batch_ml_ms = fe_ms + rf_bat_ms
    for label, n_bytes in payload_sizes:
        buf = b"A" * n_bytes
        iters = 80 if n_bytes <= 102400 else 30
        warm = 10 if n_bytes <= 102400 else 5
        s_aes256 = _bench_single(static_aes256_encrypt, buf, n_iter=iters, warmup=warm)["mean_ms"]
        s_hybrid = _bench_single(static_hybrid_aes256_ecc_encrypt, buf, n_iter=iters, warmup=warm)["mean_ms"]
        per_lvl = {
            lvl: _bench_single(encrypt_email, buf, lvl, n_iter=iters, warmup=warm)["mean_ms"]
            for lvl in LEVEL_ORDER
        }
        w_adp = sum(class_distribution[lvl] * per_lvl[lvl] for lvl in LEVEL_ORDER)
        scaling[label] = {
            "bytes": n_bytes,
            "Static AES-256": s_aes256,
            "Static Hybrid (AES-256+ECC+SHA3-512)": s_hybrid,
            "Adaptive Crypto Only (Weighted)": w_adp,
            "Proposed Inline + Async SHAP": inline_ml_ms + w_adp,
            "Proposed Batch-100 + Async SHAP": batch_ml_ms + w_adp,
        }

    return {
        "system": get_system_info(),
        "stages": stages,
        "e2e_modes_2kb": e2e_modes_2kb,
        "payload_scaling": scaling,
        "class_distribution": class_distribution,
    }


def print_benchmark_table(bench: dict):
    print("\n" + "=" * 78)
    print("SYSTEM:", bench["system"])
    print("-" * 78)
    print(f"{'Stage / Baseline':<32s} {'Mean(ms)':>9s} {'Median':>9s} "
          f"{'Std':>9s} {'P95':>9s} {'P99':>9s}")
    print("-" * 78)
    for stage, s in bench["stages"].items():
        print(f"{stage:<32s} {s['mean_ms']:9.4f} {s['median_ms']:9.4f} "
              f"{s['std_ms']:9.4f} {s['p95_ms']:9.4f} {s['p99_ms']:9.4f}")
    print("-" * 78)
    print("End-to-End Architecture Modes (2 KB Email, Corpus-Weighted):")
    for mode, val in bench["e2e_modes_2kb"].items():
        tp = 1000.0 / val if val > 0 else 0
        print(f"  {mode:<44s} {val:8.4f} ms  ({tp:8.1f} emails/sec)")
    print("-" * 78)
    print("Payload Size Scaling (End-to-End Mean ms):")
    for sz, vals in bench["payload_scaling"].items():
        print(f"  {sz:<6s} | AES-256={vals['Static AES-256']:6.3f} | "
              f"StaticHybrid={vals['Static Hybrid (AES-256+ECC+SHA3-512)']:6.3f} | "
              f"ProposedInline={vals['Proposed Inline + Async SHAP']:6.3f} | "
              f"ProposedBatch={vals['Proposed Batch-100 + Async SHAP']:6.3f}")
    print("=" * 78)


def plot_latency_comparison(bench: dict, save_path: str = None):
    """2-panel publication figure: (a) Stage breakdown & (b) Payload scaling crossover."""
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "latency_breakdown.png")

    stages = bench["stages"]
    scaling = bench["payload_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel (a): Stage latency breakdown (log scale to show sub-ms crypto & ms ML clearly)
    keys = [
        "Static AES-128",
        "Static AES-256",
        "Static Hybrid (AES-256+ECC)",
        "Encrypt LOW",
        "Encrypt CRITICAL",
        "Feature Extraction",
        "RF Batch-100 (per email)",
        "RF Single (Direct Tree)",
        "SHAP TreeExplainer (1 email)",
        "RF Single (sklearn)",
    ]
    labels = [
        "Static AES-128",
        "Static AES-256",
        "Static Hybrid\n(AES-256+ECC)",
        "Adaptive LOW\n(AES-128)",
        "Adaptive CRITICAL\n(AES-256+ECC)",
        "Feature\nExtraction",
        "RF Batch-100\n(per email)",
        "RF Direct Tree\n(single)",
        "SHAP Audit\n(async)",
        "RF sklearn\n(naive single)",
    ]
    means = [stages[k]["mean_ms"] for k in keys]
    colors = [
        "#e74c3c", "#e74c3c", "#c0392b",
        "#27ae60", "#27ae60",
        "#2980b9", "#2980b9", "#2980b9",
        "#f39c12", "#7f8c8d",
    ]
    y_pos = np.arange(len(keys))
    bars = ax1.barh(y_pos, means, color=colors, edgecolor="white", height=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xscale("log")
    ax1.set_xlabel("Mean Latency per Email (ms, log scale)", fontsize=10)
    ax1.set_title("(a) Per-Stage Latency Breakdown (2 KB Email)", fontsize=11, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.01, max(means) * 3.5)
    for bar, m in zip(bars, means):
        ax1.text(m * 1.15, bar.get_y() + bar.get_height() / 2,
                 f"{m:.3f} ms", va="center", fontsize=8)

    # Panel (b): Payload Scaling (2 KB -> 5 MB)
    sz_labels = list(scaling.keys())
    x = np.arange(len(sz_labels))
    ax2.plot(x, [scaling[s]["Static Hybrid (AES-256+ECC+SHA3-512)"] for s in sz_labels],
             marker="o", linewidth=2, color="#c0392b", label="Static Hybrid (AES-256+ECC+SHA3-512)")
    ax2.plot(x, [scaling[s]["Proposed Inline + Async SHAP"] for s in sz_labels],
             marker="s", linewidth=2, color="#2980b9", label="Proposed Inline (Direct RF + Async SHAP)")
    ax2.plot(x, [scaling[s]["Proposed Batch-100 + Async SHAP"] for s in sz_labels],
             marker="^", linewidth=2, linestyle="--", color="#27ae60", label="Proposed Batch-100 Gateway (Async SHAP)")
    ax2.plot(x, [scaling[s]["Static AES-256"] for s in sz_labels],
             marker="D", linewidth=1.8, linestyle=":", color="#7f8c8d", label="Static AES-256 (Symmetric Only)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(sz_labels, fontsize=9.5)
    ax2.set_xlabel("Email + Attachment Payload Size", fontsize=10)
    ax2.set_ylabel("End-to-End Latency per Email (ms)", fontsize=10)
    ax2.set_title("(b) End-to-End Scaling Across Payload Sizes", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"[Benchmark] Latency chart saved -> {save_path}")


def measure_resource_usage():
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    return {
        "cpu_percent": float(psutil.cpu_percent(interval=0.3)),
        "rss_mb": float(mem.rss / (1024 * 1024)),
        "vms_mb": float(mem.vms / (1024 * 1024)),
    }
