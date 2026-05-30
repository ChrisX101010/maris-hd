"""Honest evaluation: accuracy (primary), F1, AUROC, vs a majority baseline."""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate(y_true, y_pred, y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # AUROC needs both classes present and probabilities.
    if y_proba is not None and len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, y_proba))
    else:
        out["auroc"] = float("nan")
    return out


def majority_baseline(y_train, y_eval) -> Dict[str, float]:
    """Always predict the training-majority class. The number any real probe
    must beat."""
    y_train = np.asarray(y_train).astype(int)
    maj = int(np.bincount(y_train).argmax())
    y_pred = np.full(len(y_eval), maj)
    return evaluate(y_eval, y_pred, None)


def summarize_folds(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Mean +/- std across folds for each metric."""
    keys = fold_metrics[0].keys()
    summary = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        summary[f"{k}_mean"] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals))
    return summary
