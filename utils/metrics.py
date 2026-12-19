"""Shared classification evaluation metrics for DriveMind."""

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
) -> Dict[str, Any]:
    """Compute accuracy, macro/weighted P/R/F1, per-class metrics, and confusion matrix."""
    num_classes = len(label_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(label_names):
        per_class[name] = {
            "class_id": idx,
            "precision": round(float(prec_cls[idx]), 4),
            "recall": round(float(rec_cls[idx]), 4),
            "f1_score": round(float(f1_cls[idx]), 4),
            "support": int(supp_cls[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
    }
