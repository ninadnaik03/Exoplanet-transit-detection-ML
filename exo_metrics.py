"""Validation-only operating point selection for rare transit candidates."""

import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)


def select_threshold(y, scores, beta=2.0):
    """Maximize F-beta on validation data; prefer a higher threshold on ties."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    denominator = beta**2 * p + r
    values = np.divide(
        (1 + beta**2) * p * r, denominator,
        out=np.zeros_like(p), where=denominator > 0,
    )
    return float(thresholds[np.flatnonzero(values == values.max())[-1]])


def summarize(y, scores, threshold):
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "n": len(y), "positives": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f2": float(fbeta_score(y, predictions, beta=2, zero_division=0)),
        "confusion": dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
    }
