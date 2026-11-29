"""Strict evaluation metrics across Regression, Binary, Multi-class, and Multi-label tasks.

Aligned with official benchmark protocols:
- BEACON (R², Spearman, MultiRM 12-class per-label & mean AUROC/MCC)
- mRNABench (Pearson r, AUPRC)
- RNA-Scope / Allocator / RNALoc-LM (Macro F1, Micro F1, ACC, AUROC, AUPRC)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# Default primary selection metrics per task_type when not overridden by task config
DEFAULT_PRIMARY_METRIC: Dict[str, str] = {
    "reg": "pearson",
    "bin_cls": "auroc",
    "cls": "auroc",
    "multi_cls": "macro_f1",
    "multi_label": "mean_auroc",
}

LOWER_IS_BETTER_METRICS = {"mae", "rmse", "mse", "mcrmse", "loss"}

BEACON_12_MODIFICATION_NAMES = [
    "hAm",
    "hCm",
    "hGm",
    "hUm",
    "hm1A",
    "hm5C",
    "hm5U",
    "hm6A",
    "hm6Am",
    "hm7G",
    "hPsi",
    "Atol",
]


def is_higher_better(metric_name: str) -> bool:
    return metric_name.lower() not in LOWER_IS_BETTER_METRICS


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    calc_method: str = "feature_wise",
) -> Dict[str, float]:
    """Compute Pearson, Spearman, R², MAE, and RMSE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    axis = 0 if calc_method == "feature_wise" else 1
    if calc_method == "sample_wise" and y_true.shape[1] <= 1:
        raise ValueError(
            f"sample_wise regression metric requires >1 target columns, got {y_true.shape[1]}"
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        x_mean = np.mean(y_true, axis=axis, keepdims=True)
        y_mean = np.mean(y_pred, axis=axis, keepdims=True)
        x_diff = y_true - x_mean
        y_diff = y_pred - y_mean
        cov = np.sum(x_diff * y_diff, axis=axis)
        std_x = np.sqrt(np.sum(x_diff**2, axis=axis))
        std_y = np.sqrt(np.sum(y_diff**2, axis=axis))

        valid = (std_x > 0) & (std_y > 0)
        pearson = np.zeros_like(cov)
        pearson[valid] = cov[valid] / (std_x[valid] * std_y[valid])

        x_rank = rankdata(y_true, axis=axis)
        y_rank = rankdata(y_pred, axis=axis)
        xr_diff = x_rank - np.mean(x_rank, axis=axis, keepdims=True)
        yr_diff = y_rank - np.mean(y_rank, axis=axis, keepdims=True)
        cov_r = np.sum(xr_diff * yr_diff, axis=axis)
        std_xr = np.sqrt(np.sum(xr_diff**2, axis=axis))
        std_yr = np.sqrt(np.sum(yr_diff**2, axis=axis))

        valid_r = (std_xr > 0) & (std_yr > 0)
        spearman = np.zeros_like(cov_r)
        spearman[valid_r] = cov_r[valid_r] / (std_xr[valid_r] * std_yr[valid_r])

        if calc_method == "feature_wise":
            r2 = float(r2_score(y_true, y_pred, multioutput="uniform_average"))
        else:
            ss_res = np.sum((y_true - y_pred) ** 2, axis=axis)
            ss_tot = np.sum(x_diff**2, axis=axis)
            valid_r2 = ss_tot > 0
            r2_scores = np.zeros_like(ss_res)
            r2_scores[valid_r2] = 1.0 - ss_res[valid_r2] / ss_tot[valid_r2]
            r2 = float(np.mean(r2_scores))

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    res = {
        "pearson": float(np.mean(pearson)),
        "spearman": float(np.mean(spearman)),
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
    }
    return {k: round(v, 5) for k, v in res.items()}


def compute_binary_cls_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, MCC, Macro-F1, Binary-F1, ACC, Precision, Recall."""
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob[:, 0]
    y_prob = y_prob.reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    res: Dict[str, float] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
    }
    if len(np.unique(y_true)) > 1:
        res["auroc"] = float(roc_auc_score(y_true, y_prob))
        res["auprc"] = float(average_precision_score(y_true, y_prob))
    else:
        res["auroc"] = 0.5
        res["auprc"] = 0.0

    return {k: round(v, 5) for k, v in res.items()}


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Compute multi-class Macro-F1, ACC, Precision, Recall, OvR AUROC, and Macro AUPRC."""
    y_true = np.asarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] > 1:
        y_true = np.argmax(y_true, axis=1)
    y_true = y_true.reshape(-1).astype(int)

    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)
    num_classes = y_prob.shape[1]

    res: Dict[str, float] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        res["auroc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
        y_true_oh = np.eye(num_classes)[y_true]
        res["auprc"] = float(average_precision_score(y_true_oh, y_prob, average="macro"))
    except ValueError:
        pass
    return {k: round(v, 5) for k, v in res.items()}


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: Optional[List[str]] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute multi-label per-class and macro AUROC, AUPRC, MCC, Macro-F1, and Micro-F1."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError(
            f"Multi-label metrics expect 2D arrays [N, C], got {y_true.shape} and {y_prob.shape}"
        )

    num_labels = y_true.shape[1]
    if label_names is None and num_labels == 12:
        label_names = BEACON_12_MODIFICATION_NAMES

    y_pred = (y_prob >= threshold).astype(np.int32)

    aurocs: List[float] = []
    auprcs: List[float] = []
    mccs: List[float] = []
    per_label: Dict[str, float] = {}

    for c in range(num_labels):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        yd = y_pred[:, c]
        name = label_names[c] if label_names and c < len(label_names) else f"label_{c}"

        if len(np.unique(yt)) > 1:
            auc_c = float(roc_auc_score(yt, yp))
            ap_c = float(average_precision_score(yt, yp))
            mcc_c = float(matthews_corrcoef(yt, yd))
            aurocs.append(auc_c)
            auprcs.append(ap_c)
            mccs.append(mcc_c)
        else:
            auc_c = 0.5
        per_label[f"{name}_auroc"] = auc_c

    res: Dict[str, float] = {
        "mean_auroc": float(np.mean(aurocs)) if aurocs else 0.5,
        "mean_auprc": float(np.mean(auprcs)) if auprcs else 0.0,
        "mean_mcc": float(np.mean(mccs)) if mccs else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }
    res.update(per_label)
    return {k: round(v, 5) for k, v in res.items()}


def evaluate_predictions(
    task_type: str,
    y_true: np.ndarray,
    y_pred_or_logits: np.ndarray,
    reg_calc_method: str = "feature_wise",
    label_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, float], np.ndarray, Optional[np.ndarray]]:
    """Dispatch metric computation from raw model outputs (predictions or logits).

    Returns:
        metrics: dictionary of rounded scalar metrics
        preds: numpy array of point predictions (continuous for reg, class/0-1 for cls)
        probs: numpy array of probabilities for classification tasks, else None
    """
    logits = np.asarray(y_pred_or_logits, dtype=np.float64)
    targets = np.asarray(y_true)

    if task_type == "reg":
        metrics = compute_regression_metrics(targets, logits, calc_method=reg_calc_method)
        preds = logits.flatten() if (logits.ndim == 2 and logits.shape[1] == 1) else logits
        return metrics, preds, None

    if task_type == "bin_cls" or (
        task_type == "cls" and (logits.ndim == 1 or logits.shape[1] == 1)
    ):
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        probs_flat = probs.reshape(-1)
        preds = (probs_flat >= 0.5).astype(int)
        metrics = compute_binary_cls_metrics(targets, probs_flat)
        return metrics, preds, probs_flat

    if task_type in ("multi_cls", "cls"):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        metrics = compute_multiclass_metrics(targets, probs)
        return metrics, preds, probs

    if task_type == "multi_label":
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        preds = (probs >= 0.5).astype(int)
        metrics = compute_multilabel_metrics(targets, probs, label_names=label_names)
        return metrics, preds, probs

    raise ValueError(f"Unsupported task_type: {task_type}")
