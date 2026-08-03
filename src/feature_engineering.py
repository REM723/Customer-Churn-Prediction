"""Lightweight, leakage-safe feature engineering.

Kept deliberately small: two features that encode domain intuition without
inventing signal the business wouldn't have at prediction time. Both are pure
functions of already-known columns, so they add no leakage risk.
"""
from __future__ import annotations

import logging

import pandas as pd

from .preprocessing import ADDON_SERVICES

logger = logging.getLogger(__name__)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``num_addon_services`` and ``tenure_group`` to a cleaned frame.

    - ``num_addon_services``: count of the six add-on services the customer has
      (a "Yes"). Stickiness proxy — more add-ons usually means lower churn.
    - ``tenure_group``: coarse tenure bucket. Churn is highly non-linear in
      tenure (cliff in the first year), so a categorical bucket lets linear
      models capture that without a spline.

    Args:
        df: Cleaned dataframe (post :func:`preprocessing.clean`).

    Returns:
        Copy of ``df`` with the two engineered columns appended.
    """
    df = df.copy()
    df["num_addon_services"] = (df[ADDON_SERVICES] == "Yes").sum(axis=1)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, 1_000],
        labels=["0-12", "12-24", "24-48", "48-60", "60+"],
    ).astype(str)
    logger.info("Added engineered features: num_addon_services, tenure_group")
    return df


if __name__ == "__main__":  # ponytail: self-check
    import logging as _l
    from pathlib import Path

    from .preprocessing import clean, load_raw

    _l.basicConfig(level=_l.INFO)
    _here = Path(__file__).resolve().parents[1]
    _df = add_engineered_features(
        clean(load_raw(_here / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    )
    assert _df["num_addon_services"].between(0, 6).all()
    assert _df["tenure_group"].nunique() == 5
    print("FE OK:", _df[["num_addon_services", "tenure_group"]].head(3).to_dict("records"))
