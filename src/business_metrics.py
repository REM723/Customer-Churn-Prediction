"""Cost-sensitive decision layer: turn churn probabilities into $ decisions.

The whole point of the project. A retention team acts on a *decision* (send the
$40 offer or not), and the right decision depends on the cost of being wrong in
each direction — which is wildly asymmetric here ($600 missed churner vs $40
wasted offer). So we optimize expected profit over the threshold, not accuracy.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

logger = logging.getLogger(__name__)

# Fixed business assumptions (Phase 13) — do not change without flagging.
OFFER_COST: float = 40.0   # cost of extending a retention offer
CLV: float = 600.0         # customer lifetime value saved if a churner is retained


def confusion_profit(
    y_true: np.ndarray, y_pred: np.ndarray,
    offer_cost: float = OFFER_COST, clv: float = CLV, retain_rate: float = 1.0,
) -> float:
    """Total expected profit of a set of act/don't-act decisions.

    Payoff model (per customer we flag as churn -> we send a $offer_cost offer):

    - True positive (would churn, we act): save ``clv`` with prob ``retain_rate``,
      minus the offer cost => ``retain_rate*clv - offer_cost``.
    - False positive (would stay, we act): pure waste => ``-offer_cost``.
    - False negative (would churn, we miss): lose the customer => ``-clv``.
    - True negative (would stay, we don't act): ``0``.

    Args:
        y_true: True binary churn labels.
        y_pred: Binary act/don't-act decisions.
        offer_cost: Cost of one retention offer.
        clv: Lifetime value of a retained customer.
        retain_rate: Fraction of offered churners actually saved. Default 1.0
            keeps the brief's stated $600 FN cost exact; lower it for realism.

    Returns:
        Total profit in dollars across all customers.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp * (retain_rate * clv - offer_cost) + fp * (-offer_cost) + fn * (-clv)


def sweep_thresholds(
    y_true: np.ndarray, y_proba: np.ndarray, step: float = 0.01, **profit_kwargs
) -> pd.DataFrame:
    """Sweep decision thresholds and tabulate profit/precision/recall.

    Args:
        y_true: True labels.
        y_proba: Predicted churn probabilities.
        step: Threshold grid resolution.
        **profit_kwargs: Passed through to :func:`confusion_profit`.

    Returns:
        DataFrame indexed by threshold with columns profit, precision, recall.
    """
    thresholds = np.round(np.arange(0.0, 1.0 + step, step), 4)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "profit": confusion_profit(y_true, pred, **profit_kwargs),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
        })
    return pd.DataFrame(rows).set_index("threshold")


def optimal_threshold(sweep: pd.DataFrame) -> tuple[float, float]:
    """Return (profit-maximizing threshold, its profit) from a sweep frame."""
    best_t = float(sweep["profit"].idxmax())
    return best_t, float(sweep.loc[best_t, "profit"])


def plot_threshold_sweep(sweep: pd.DataFrame, path: str | Path) -> tuple[float, float]:
    """Plot profit/precision/recall vs threshold, mark the optimum, save.

    Returns:
        (optimal_threshold, optimal_profit).
    """
    best_t, best_p = optimal_threshold(sweep)
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(sweep.index, sweep["profit"], color="green", lw=2, label="expected profit ($)")
    ax1.axvline(best_t, color="green", ls="--", alpha=0.6)
    ax1.set(xlabel="Decision threshold", ylabel="Expected profit ($)")
    ax1.annotate(f"optimum t={best_t:.2f}\n${best_p:,.0f}",
                 xy=(best_t, best_p), xytext=(best_t + 0.05, best_p),
                 arrowprops=dict(arrowstyle="->"))
    ax2 = ax1.twinx()
    ax2.plot(sweep.index, sweep["precision"], color="C0", alpha=0.6, label="precision")
    ax2.plot(sweep.index, sweep["recall"], color="C1", alpha=0.6, label="recall")
    ax2.set_ylabel("precision / recall")
    ax1.legend(loc="lower left")
    ax2.legend(loc="lower right")
    ax1.set_title("Threshold vs Profit / Precision / Recall")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved %s (optimal t=%.2f, profit=$%.0f)", path, best_t, best_p)
    return best_t, best_p


if __name__ == "__main__":  # ponytail: self-check the profit math
    yt = np.array([1, 1, 0, 0])
    # act on both churners + one stayer, miss one churner:
    yp = np.array([1, 0, 1, 0])
    # TP=1 (+560), FN=1 (-600), FP=1 (-40), TN=1 (0) => -80
    assert confusion_profit(yt, yp) == 560 - 600 - 40, confusion_profit(yt, yp)
    print("business_metrics OK: profit=", confusion_profit(yt, yp))
