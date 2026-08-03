"""Metric computation and evaluation plots.

All model-quality numbers and their saved figures come from here so the
notebook never recomputes a metric by hand (single source of truth, no drift
between what's plotted and what's reported).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Compute the churn model's headline metrics from actual predictions.

    Args:
        y_true: True binary labels.
        y_pred: Predicted binary labels (at whatever threshold the caller used).
        y_proba: Predicted probability of the positive (churn) class.

    Returns:
        Dict of accuracy, precision, recall, f1, roc_auc, pr_auc.
    """
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def save_json(obj: dict, path: str | Path) -> None:
    """Persist a metrics dict as pretty JSON."""
    Path(path).write_text(json.dumps(obj, indent=2))
    logger.info("Saved %s", path)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, path: str | Path, title: str = "Confusion Matrix"
) -> None:
    """Plot and save a 2x2 confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Pred: No", "Pred: Yes"])
    ax.set_yticks([0, 1], ["True: No", "True: Yes"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", path)


def plot_roc_pr(
    y_true: np.ndarray, y_proba: np.ndarray, path: str | Path, label: str = "model"
) -> None:
    """Plot ROC and Precision-Recall curves side by side and save."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_true, y_proba):.3f})")
    a1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    a1.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC")
    a1.legend(loc="lower right")
    a2.plot(rec, prec, label=f"{label} (AP={average_precision_score(y_true, y_proba):.3f})")
    a2.axhline(y_true.mean(), ls="--", color="k", alpha=0.4, label="baseline (prevalence)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    a2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s", path)
