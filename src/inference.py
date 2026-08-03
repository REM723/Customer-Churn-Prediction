"""Business-ready inference: raw customer dict in, decision out.

Loads the persisted pipeline + tuned threshold once, applies the same feature
engineering used in training, and returns a churn probability plus the
act/don't-act decision. Callers never touch preprocessing.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .feature_engineering import add_engineered_features

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = _ROOT / "models" / "churn_pipeline.joblib"
META_PATH = _ROOT / "models" / "model_meta.json"


@lru_cache(maxsize=1)
def _load() -> tuple[object, float]:
    """Load and cache the fitted pipeline and its tuned decision threshold."""
    pipe = joblib.load(MODEL_PATH)
    threshold = json.loads(META_PATH.read_text())["threshold"]
    return pipe, threshold


def predict(customer: dict) -> dict:
    """Score one raw customer record and return a business decision.

    Args:
        customer: Raw feature dict (the 19 model features; ``customerID`` and
            ``Churn`` are ignored if present). Must include ``tenure`` and the
            six add-on service columns so features can be engineered.

    Returns:
        ``{"probability": float, "decision": "offer_retention"|"no_action",
        "threshold_used": float}``.
    """
    pipe, threshold = _load()
    df = pd.DataFrame([customer]).drop(columns=["customerID", "Churn"], errors="ignore")
    df = add_engineered_features(df)
    proba = float(pipe.predict_proba(df)[0, 1])
    decision = "offer_retention" if proba >= threshold else "no_action"
    return {"probability": round(proba, 4), "decision": decision,
            "threshold_used": threshold}


if __name__ == "__main__":  # ponytail: end-to-end self-check on one raw record
    logging.basicConfig(level=logging.INFO)
    sample = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 94.4, "TotalCharges": 188.8,
    }
    print(predict(sample))
