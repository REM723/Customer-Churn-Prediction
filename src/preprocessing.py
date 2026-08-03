"""Data loading and preprocessing for the Telco churn project.

Everything downstream (training, evaluation, explanation, inference) shares the
cleaning and pipeline logic defined here so there is a single source of truth
for how a raw customer record becomes model-ready features.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

TARGET: str = "Churn"
ID_COL: str = "customerID"
# Add-on services used to engineer a "number of add-ons" feature (Phase 4/FE).
ADDON_SERVICES: list[str] = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def load_raw(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw Telco CSV exactly as shipped (no cleaning yet).

    Args:
        csv_path: Path to WA_Fn-UseC_-Telco-Customer-Churn.csv.

    Returns:
        Raw dataframe of shape (7043, 21).
    """
    df = pd.read_csv(csv_path)
    logger.info("Loaded raw data: shape=%s", df.shape)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco data: fix TotalCharges, encode target, drop the ID.

    ``TotalCharges`` ships as an ``object`` column because 11 brand-new
    customers (tenure == 0) have a blank string instead of a number. Those
    blanks are coerced to NaN and filled with 0.0 — the semantically correct
    value (no full billing cycle has elapsed, so nothing has been charged yet).
    Median imputation would be *wrong* here because these are genuinely
    zero-spend new customers, not missing measurements.

    Args:
        df: Raw dataframe from :func:`load_raw`.

    Returns:
        Cleaned dataframe with numeric ``TotalCharges``, binary 0/1 ``Churn``,
        and no identifier column.
    """
    df = df.copy()
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(total.isna().sum())
    # Every blank must correspond to a tenure==0 customer; assert to fail loud
    # if the data ever changes shape underneath us.
    assert (df.loc[total.isna(), "tenure"] == 0).all(), "Unexpected TotalCharges NaN"
    df["TotalCharges"] = total.fillna(0.0)
    logger.info("Coerced TotalCharges; filled %d blank(s) with 0.0", n_blank)

    if df[TARGET].dtype.kind not in "iu":  # not already integer-encoded
        df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)
    df = df.drop(columns=[ID_COL], errors="ignore")
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into features X and target y."""
    y = df[TARGET].astype(int)
    x = df.drop(columns=[TARGET])
    return x, y


def _feature_columns(x: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) inferred from dtypes.

    Numeric = int/float columns (tenure, charges, engineered counts,
    SeniorCitizen which is already 0/1). Categorical = object columns.
    """
    numeric = x.select_dtypes(include=["number"]).columns.tolist()
    categorical = x.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric, categorical


def build_preprocessing_pipeline(x: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    """Build a leakage-safe preprocessing ColumnTransformer.

    Numeric features: median imputation, plus StandardScaler when ``scale`` is
    True. Categorical features: most-frequent imputation + one-hot encoding
    (``handle_unknown='ignore'`` so unseen categories at inference don't crash).

    Scaling is a per-model choice: LogisticRegression needs scaled inputs for a
    well-conditioned, comparable-coefficient fit, whereas tree ensembles
    (RandomForest, XGBoost) are invariant to monotonic feature scaling, so we
    pass ``scale=False`` for them to keep the transform minimal.

    The transformer is returned **unfitted** — the caller fits it inside a
    Pipeline on training folds only, which is what prevents test-set leakage.

    Args:
        x: Feature frame used only to infer column types (not fitted here).
        scale: Whether to standardize numeric columns.

    Returns:
        An unfitted ColumnTransformer.
    """
    numeric, categorical = _feature_columns(x)
    num_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def get_feature_names(preprocessor: ColumnTransformer) -> np.ndarray:
    """Return output feature names of a *fitted* ColumnTransformer."""
    return preprocessor.get_feature_names_out()


if __name__ == "__main__":  # ponytail: one runnable self-check, no test framework
    logging.basicConfig(level=logging.INFO)
    _here = Path(__file__).resolve().parents[1]
    _df = clean(load_raw(_here / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    assert _df["TotalCharges"].dtype.kind == "f", "TotalCharges not numeric"
    assert set(_df[TARGET].unique()) <= {0, 1}, "Churn not binary"
    _x, _y = split_xy(_df)
    _pre = build_preprocessing_pipeline(_x, scale=True).fit(_x)
    _out = _pre.transform(_x)
    print("clean OK:", _df.shape, "| transformed:", _out.shape,
          "| churn rate:", round(_y.mean(), 4))
