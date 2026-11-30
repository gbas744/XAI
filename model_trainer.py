"""
Random Forest model training, 5-fold cross-validation, feature ablations,
fast single-sample inference, and model persistence.
"""
import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)
from scipy.sparse import hstack, csr_matrix

from config import (
    FEATURE_NAMES, RF_PARAMS, MODEL_DIR, RANDOM_STATE,
    TEST_SIZE, score_to_level, LEVEL_ORDER,
)


def fast_rf_predict_single(trees: list, x_row_f32: np.ndarray) -> float:
    """
    Bypass scikit-learn's joblib/check_array dispatch for low-latency
    real-time single-message inference using compiled Cython tree_.predict.
    """
    return sum(t.predict(x_row_f32)[0, 0] for t in trees) / len(trees)


def _eval_split(y_true: np.ndarray, y_pred: np.ndarray):
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2  = float(r2_score(y_true, y_pred))

    y_true_lvl = [score_to_level(s) for s in y_true]
    y_pred_lvl = [score_to_level(s) for s in y_pred]

    acc = float(accuracy_score(y_true_lvl, y_pred_lvl))
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true_lvl, y_pred_lvl, labels=LEVEL_ORDER,
        average="weighted", zero_division=0,
    )
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(
        y_true_lvl, y_pred_lvl, labels=LEVEL_ORDER,
        average="macro", zero_division=0,
    )
    cm = confusion_matrix(y_true_lvl, y_pred_lvl, labels=LEVEL_ORDER)
    report = classification_report(
        y_true_lvl, y_pred_lvl, labels=LEVEL_ORDER,
        output_dict=True, zero_division=0,
    )
    return {
        "reg_metrics": {"MSE": mse, "MAE": mae, "R2": r2},
        "cls_metrics": {
            "accuracy": acc,
            "weighted_precision": float(p_w),
            "weighted_recall": float(r_w),
            "weighted_f1": float(f1_w),
            "macro_f1": float(f1_m),
            "confusion_matrix": cm,
            "report": report,
        },
    }


def train_model(X: np.ndarray, y: np.ndarray, emails: list = None):
    """
    80/20 stratified holdout train/test split -> fit Random Forest -> evaluate.
    """
    levels = [score_to_level(s) for s in y]
    indices = np.arange(len(y))
    idx_tr, idx_te = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=levels
    )
    X_train, X_test = X[idx_tr], X[idx_te]
    y_train, y_test = y[idx_tr], y[idx_te]

    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    eval_res = _eval_split(y_test, y_pred)

    reg = eval_res["reg_metrics"]
    cls = eval_res["cls_metrics"]
    print(f"[Model] Holdout (N_test={len(y_test)}) — "
          f"MSE: {reg['MSE']:.4f}  MAE: {reg['MAE']:.4f}  R2: {reg['R2']:.4f}")
    print(f"[Model] Holdout Accuracy: {cls['accuracy']*100:.2f}%  "
          f"Weighted F1: {cls['weighted_f1']*100:.2f}%  "
          f"Macro F1: {cls['macro_f1']*100:.2f}%")
    for lbl in LEVEL_ORDER:
        row = cls["report"].get(lbl, {})
        print(f"        {lbl:9s}  P={row.get('precision',0)*100:6.2f}%  "
              f"R={row.get('recall',0)*100:6.2f}%  "
              f"F1={row.get('f1-score',0)*100:6.2f}%  "
              f"Support={int(row.get('support',0))}")

    return {
        "model": model,
        "idx_train": idx_tr, "idx_test": idx_te,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred,
        "reg_metrics": reg,
        "cls_metrics": cls,
    }


def run_cross_validation(X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    """
    Stratified 5-fold cross-validation reporting mean, std, and 95% CI
    across folds, plus returning per-fold models & validation matrices
    for cross-fold SHAP stability analysis.
    """
    levels = [score_to_level(s) for s in y]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics = []
    fold_models_and_X = []

    for fold_idx, (tr, va) in enumerate(skf.split(X, levels), 1):
        m = RandomForestRegressor(**RF_PARAMS)
        m.fit(X[tr], y[tr])
        yp = m.predict(X[va])
        res = _eval_split(y[va], yp)
        fold_metrics.append({
            "fold": fold_idx,
            "MSE": res["reg_metrics"]["MSE"],
            "MAE": res["reg_metrics"]["MAE"],
            "R2": res["reg_metrics"]["R2"],
            "accuracy": res["cls_metrics"]["accuracy"],
            "weighted_f1": res["cls_metrics"]["weighted_f1"],
            "macro_f1": res["cls_metrics"]["macro_f1"],
        })
        fold_models_and_X.append((m, X[va]))

    summary = {}
    for key in ("MSE", "MAE", "R2", "accuracy", "weighted_f1", "macro_f1"):
        vals = np.array([f[key] for f in fold_metrics])
        mean = float(vals.mean())
        std = float(vals.std(ddof=1))
        ci95 = float(1.96 * std / np.sqrt(n_splits))
        summary[key] = {"mean": mean, "std": std, "ci95": ci95}

    print(f"\n[CV-{n_splits}] Mean +/- SD (95% CI):")
    print(f"  MSE        : {summary['MSE']['mean']:.4f} +/- {summary['MSE']['std']:.4f}")
    print(f"  MAE        : {summary['MAE']['mean']:.4f} +/- {summary['MAE']['std']:.4f}")
    print(f"  R2         : {summary['R2']['mean']:.4f} +/- {summary['R2']['std']:.4f}")
    print(f"  Accuracy   : {summary['accuracy']['mean']*100:.2f}% +/- {summary['accuracy']['std']*100:.2f}%")
    print(f"  Weighted F1: {summary['weighted_f1']['mean']*100:.2f}% +/- {summary['weighted_f1']['std']*100:.2f}%")
    print(f"  Macro F1   : {summary['macro_f1']['mean']*100:.2f}% +/- {summary['macro_f1']['std']*100:.2f}%")

    return {"folds": fold_metrics, "summary": summary, "fold_models_and_X": fold_models_and_X}


def run_feature_ablations(emails: list, X: np.ndarray, y: np.ndarray,
                          idx_train: np.ndarray, idx_test: np.ndarray):
    """
    Ablation study separating:
      1. Full 15-feature RF (Structural + Binary + Indicator Counts)
      2. Structural + Binary Flags Only (10 features, no exact rule counts)
      3. Pure TF-IDF (300 terms) + Structural Only (zero regex features at inference)
    """
    results = {}

    # 1. Full 15 features
    m_full = RandomForestRegressor(**RF_PARAMS).fit(X[idx_train], y[idx_train])
    res_full = _eval_split(y[idx_test], m_full.predict(X[idx_test]))
    results["Full (15 features: Struct + Binary + Counts)"] = {
        "MSE": res_full["reg_metrics"]["MSE"],
        "MAE": res_full["reg_metrics"]["MAE"],
        "R2": res_full["reg_metrics"]["R2"],
        "accuracy": res_full["cls_metrics"]["accuracy"],
        "weighted_f1": res_full["cls_metrics"]["weighted_f1"],
        "macro_f1": res_full["cls_metrics"]["macro_f1"],
    }

    # 2. Structural (0:5) + Binary Flags (10:15) — no counts
    X_nc = np.hstack([X[:, :5], X[:, 10:15]])
    m_nc = RandomForestRegressor(**RF_PARAMS).fit(X_nc[idx_train], y[idx_train])
    res_nc = _eval_split(y[idx_test], m_nc.predict(X_nc[idx_test]))
    results["Ablation: Struct + Binary Flags (no raw counts)"] = {
        "MSE": res_nc["reg_metrics"]["MSE"],
        "MAE": res_nc["reg_metrics"]["MAE"],
        "R2": res_nc["reg_metrics"]["R2"],
        "accuracy": res_nc["cls_metrics"]["accuracy"],
        "weighted_f1": res_nc["cls_metrics"]["weighted_f1"],
        "macro_f1": res_nc["cls_metrics"]["macro_f1"],
    }

    # 3. TF-IDF (300) + Structural (0:5) — zero regex indicators at inference
    texts = [str(e.get("subject", "") or "") + " " + str(e.get("body", "") or "") for e in emails]
    vec = TfidfVectorizer(max_features=300, stop_words="english")
    X_tf_tr = hstack([vec.fit_transform([texts[i] for i in idx_train]), csr_matrix(X[idx_train, :5])])
    X_tf_te = hstack([vec.transform([texts[i] for i in idx_test]), csr_matrix(X[idx_test, :5])])
    tf_params = dict(RF_PARAMS)
    tf_params["n_estimators"] = 100
    m_tf = RandomForestRegressor(**tf_params).fit(X_tf_tr, y[idx_train])
    res_tf = _eval_split(y[idx_test], m_tf.predict(X_tf_te))
    results["Ablation: TF-IDF + Struct (zero regex features)"] = {
        "MSE": res_tf["reg_metrics"]["MSE"],
        "MAE": res_tf["reg_metrics"]["MAE"],
        "R2": res_tf["reg_metrics"]["R2"],
        "accuracy": res_tf["cls_metrics"]["accuracy"],
        "weighted_f1": res_tf["cls_metrics"]["weighted_f1"],
        "macro_f1": res_tf["cls_metrics"]["macro_f1"],
    }

    print("\n[Ablations]")
    for name, m in results.items():
        print(f"  {name:52s}  MSE={m['MSE']:6.2f}  R2={m['R2']:.4f}  "
              f"Acc={m['accuracy']*100:5.2f}%  WF1={m['weighted_f1']*100:5.2f}%  "
              f"MF1={m['macro_f1']*100:5.2f}%")
    return results


def save_model(model, path: str = None):
    if path is None:
        path = os.path.join(MODEL_DIR, "sensitivity_model.joblib")
    joblib.dump(model, path)
    print(f"[Model] Saved to {path} ({os.path.getsize(path)/(1024*1024):.2f} MB)")


def load_model(path: str = None):
    if path is None:
        path = os.path.join(MODEL_DIR, "sensitivity_model.joblib")
    return joblib.load(path)
