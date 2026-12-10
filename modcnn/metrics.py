"""Classification metrics without extra dependencies."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_report(y_true, y_pred, labels: list[str]) -> dict:
    """Per-class precision, recall, F1 and support, plus accuracy and
    macro/weighted averages."""
    cm = confusion_matrix(y_true, y_pred, len(labels))
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    actual_pos = cm.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        recall = np.where(actual_pos > 0, tp / actual_pos, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    support = actual_pos
    total = support.sum()
    per_class = {
        label: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
        for i, label in enumerate(labels)
    }
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_avg": {"precision": float(precision.mean()), "recall": float(recall.mean()), "f1": float(f1.mean())},
        "weighted_avg": {
            "precision": float((precision * support).sum() / total) if total else 0.0,
            "recall": float((recall * support).sum() / total) if total else 0.0,
            "f1": float((f1 * support).sum() / total) if total else 0.0,
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def binary_flag_report(y_true, y_pred, flagged: set[int]) -> dict:
    """Collapse multi-class results into flag vs allow, which is what a
    moderation team actually cares about."""
    t = np.isin(np.asarray(y_true), list(flagged))
    p = np.isin(np.asarray(y_pred), list(flagged))
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum()); tn = int((~t & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / max(1, tp + fp + fn + tn)}
