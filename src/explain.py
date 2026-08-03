"""SHAP interpretability for the chosen tree model.

We explain on the *transformed* feature space (post one-hot) because that's what
the model actually sees. TreeExplainer is exact and fast for XGBoost/RandomForest,
which is why the project uses a tree model as the final estimator.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def transform_frame(pipe: Pipeline, x: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted preprocessor and return a named-column dataframe."""
    pre = pipe.named_steps["pre"]
    arr = pre.transform(x)
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    return pd.DataFrame(arr, columns=names, index=x.index)


def tree_explanation(pipe: Pipeline, x: pd.DataFrame) -> tuple[shap.Explanation, pd.DataFrame]:
    """Compute a SHAP Explanation for the fitted tree model in ``pipe``.

    Args:
        pipe: Fitted Pipeline whose final step (``model``) is a tree ensemble.
        x: Raw feature frame to explain.

    Returns:
        (explanation, transformed_frame). For binary classifiers that return
        two-class SHAP output, the positive-class slice is selected.
    """
    x_t = transform_frame(pipe, x)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    expl = explainer(x_t, check_additivity=False)
    if expl.values.ndim == 3:  # (n, features, classes) -> positive class
        expl = expl[:, :, 1]
    logger.info("Computed SHAP for %d rows, %d features", *x_t.shape)
    return expl, x_t


def _save(fig_or_none, path: str | Path) -> None:
    plt.gcf().tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", path)


def save_summary(expl: shap.Explanation, path: str | Path) -> None:
    """Beeswarm SHAP summary plot."""
    shap.plots.beeswarm(expl, show=False, max_display=15)
    _save(None, path)


def save_bar(expl: shap.Explanation, path: str | Path) -> None:
    """Global mean-|SHAP| feature importance bar plot."""
    shap.plots.bar(expl, show=False, max_display=15)
    _save(None, path)


def top_feature(expl: shap.Explanation) -> str:
    """Name of the feature with the largest mean absolute SHAP value."""
    order = np.argsort(np.abs(expl.values).mean(0))[::-1]
    return list(expl.feature_names)[order[0]]


def save_dependence(expl: shap.Explanation, feature: str, path: str | Path) -> None:
    """SHAP dependence (scatter) plot for one feature."""
    shap.plots.scatter(expl[:, feature], show=False)
    _save(None, path)


def save_waterfall(expl: shap.Explanation, idx: int, path: str | Path) -> None:
    """Per-customer waterfall plot for row ``idx`` (positional)."""
    shap.plots.waterfall(expl[idx], show=False, max_display=12)
    _save(None, path)


def save_force(expl: shap.Explanation, idx: int, path: str | Path) -> None:
    """Per-customer force plot (matplotlib) for row ``idx`` (positional)."""
    shap.plots.force(expl[idx], matplotlib=True, show=False)
    _save(None, path)


def top_drivers(expl: shap.Explanation, idx: int, k: int = 3) -> list[tuple[str, float]]:
    """Return the k features pushing row ``idx`` most toward churn.

    Args:
        expl: SHAP Explanation (positive class).
        idx: Positional row index.
        k: How many top positive-contribution features to return.

    Returns:
        List of (feature_name, shap_value) sorted by descending SHAP value.
    """
    vals = expl.values[idx]
    names = expl.feature_names
    order = np.argsort(vals)[::-1][:k]
    return [(names[i], float(vals[i])) for i in order]
