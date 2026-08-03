"""Model factories, cross-validation comparison, and the final fit/persist step.

Trees don't need scaled inputs, LogisticRegression does — so each model is
paired with the right preprocessing (``scale`` flag) via a single Pipeline, and
the *same* StratifiedKFold splitter is reused across every model so the Phase
7-10 comparisons are apples-to-apples.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .preprocessing import build_preprocessing_pipeline

logger = logging.getLogger(__name__)

SEED: int = 42
CV_SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


def get_cv() -> StratifiedKFold:
    """Return the one shared 5-fold stratified splitter (fixed seed)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_pipeline(estimator, x: pd.DataFrame, scale: bool) -> Pipeline:
    """Wrap an estimator behind leakage-safe preprocessing.

    Args:
        estimator: Any sklearn-compatible classifier.
        x: Feature frame (used to infer column types for the preprocessor).
        scale: Standardize numeric features (True for linear models).

    Returns:
        An unfitted ``Pipeline([preprocess, model])``.
    """
    return Pipeline([
        ("pre", build_preprocessing_pipeline(x, scale=scale)),
        ("model", estimator),
    ])


def default_models(x: pd.DataFrame, class_weight: str | None = None) -> dict[str, Pipeline]:
    """Return the three project models as ready-to-fit pipelines.

    Hyperparameters are hand-picked (not grid-searched) and justified:

    - LogisticRegression: scaled inputs, ``max_iter=1000`` for convergence.
      Transparent linear baseline; coefficients are directly interpretable.
    - RandomForest: ``n_estimators=300`` for a stable ensemble, ``max_depth=8``
      to curb overfitting on ~5.6k training rows, ``min_samples_leaf=20`` to
      keep leaves statistically meaningful.
    - XGBoost: shallow trees (``max_depth=4``) + modest ``learning_rate=0.05``
      over 400 rounds with subsampling — the standard bias/variance-friendly
      recipe for tabular data of this size.

    Args:
        x: Feature frame for the preprocessor.
        class_weight: Passed to LR/RF for the Phase 10 balanced variant. XGB
            uses ``scale_pos_weight`` instead when balancing is requested.

    Returns:
        Mapping of model name -> unfitted pipeline.
    """
    spw = None
    if class_weight == "balanced":
        spw = 73.0 / 27.0  # ~neg/pos ratio; mirrors class_weight for XGB
    return {
        "LogisticRegression": make_pipeline(
            LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=SEED),
            x, scale=True,
        ),
        "RandomForest": make_pipeline(
            RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=20,
                class_weight=class_weight, random_state=SEED, n_jobs=-1,
            ),
            x, scale=False,
        ),
        "XGBoost": make_pipeline(
            XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                scale_pos_weight=spw, random_state=SEED, n_jobs=-1,
            ),
            x, scale=False,
        ),
    }


def cv_compare(
    models: dict[str, Pipeline], x: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Cross-validate every model on the shared folds and summarize.

    Args:
        models: name -> pipeline.
        x, y: Training features/target.
        cv: The shared splitter from :func:`get_cv`.

    Returns:
        (summary_df, per_fold_roc_auc) where summary_df has mean test metrics
        per model and per_fold_roc_auc maps model -> array of fold ROC AUCs
        (used for the Phase 9 paired significance test).
    """
    rows, per_fold = [], {}
    for name, pipe in models.items():
        res = cross_validate(pipe, x, y, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        rows.append({
            "model": name,
            "accuracy": res["test_accuracy"].mean(),
            "precision": res["test_precision"].mean(),
            "recall": res["test_recall"].mean(),
            "f1": res["test_f1"].mean(),
            "roc_auc": res["test_roc_auc"].mean(),
            "pr_auc": res["test_average_precision"].mean(),
        })
        per_fold[name] = res["test_roc_auc"]
        logger.info("CV %s: roc_auc=%.4f f1=%.4f", name, rows[-1]["roc_auc"], rows[-1]["f1"])
    return pd.DataFrame(rows).set_index("model").round(4), per_fold


def paired_ttest(fold_a: np.ndarray, fold_b: np.ndarray) -> tuple[float, float]:
    """Paired t-test on per-fold ROC AUC (H0: equal mean AUC).

    Paired (not independent) because both models see the *same* folds, so the
    fold-to-fold noise is shared and should be differenced out.

    Returns:
        (t_statistic, p_value).
    """
    t, p = stats.ttest_rel(fold_a, fold_b)
    return float(t), float(p)


def fit_and_save(pipe: Pipeline, x: pd.DataFrame, y: pd.Series, path: str | Path) -> Pipeline:
    """Fit a pipeline on all provided data and joblib-dump it."""
    pipe.fit(x, y)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    logger.info("Saved fitted pipeline -> %s", path)
    return pipe
