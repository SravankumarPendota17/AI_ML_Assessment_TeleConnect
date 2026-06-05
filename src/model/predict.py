"""
predict.py
----------
Callable inference wrapper for the TeleConnect churn model.
Accepts a dict of customer features, returns churn probability,
risk tier, and top 3 contributing features.
"""

from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import joblib

# Resolves to project root/models/ regardless of working directory
_BASE = os.path.dirname(__file__)
_MODEL_DIR = os.path.join(_BASE, "../../models")
_DATA_PATH = os.path.join(_BASE, "../../data/customers_clean.csv")

_model = None
_metadata = None
_train_medians: dict | None = None  # median per numeric col from training data


def _load_artifacts():
    global _model, _metadata, _train_medians
    if _model is None:
        _model = joblib.load(os.path.join(_MODEL_DIR, "churn_model_gbm.pkl"))
    if _metadata is None:
        with open(os.path.join(_MODEL_DIR, "model_metadata.json")) as f:
            _metadata = json.load(f)
    if _train_medians is None:
        try:
            df = pd.read_csv(_DATA_PATH)
            _train_medians = df[_metadata["num_cols"]].median().to_dict()
        except Exception:
            _train_medians = {}


def predict_churn(customer_data: dict) -> dict:
    """
    Accepts a dictionary of customer features. Returns:

    {
        "churn_probability": float,   # 0.0 to 1.0
        "risk_tier": str,              # "high", "medium", or "low"
        "top_risk_factors": list       # top 3 features driving this prediction
    }

    Expected keys (all optional — missing values are median-imputed):
        age, tenure_months, monthly_charges, total_charges,
        avg_monthly_gb_used, num_support_tickets, avg_monthly_minutes,
        satisfaction_score, num_additional_services, days_since_interaction,
        gender, contract_type, internet_service, phone_service, payment_method
    """
    _load_artifacts()
    meta = _metadata
    feature_names = meta["feature_names"]
    cat_cols = meta["cat_cols"]
    num_cols = meta["num_cols"]

    # --- Build a single-row DataFrame ---
    row = {}
    for col in num_cols:
        raw = customer_data.get(col, np.nan)
        # Impute missing numerics with training-set median to avoid NaN crashes
        row[col] = raw if not (isinstance(raw, float) and np.isnan(raw)) else _train_medians.get(col, 0)
    for col in cat_cols:
        row[col] = str(customer_data.get(col, "")).lower().strip() or np.nan

    # Derive days_since_interaction from last_interaction_date if the raw date is available
    if "last_interaction_date" in customer_data and "days_since_interaction" not in customer_data:
        try:
            last = pd.to_datetime(customer_data["last_interaction_date"])
            row["days_since_interaction"] = (pd.Timestamp.now() - last).days
        except Exception:
            pass

    df_row = pd.DataFrame([row])

    # Derive engineered features if raw inputs present
    tenure = float(df_row["tenure_months"].iloc[0] or 1)
    total_charges = float(df_row["total_charges"].iloc[0] or 0)
    tickets = float(df_row["num_support_tickets"].iloc[0] or 0)
    df_row["charge_per_tenure"] = min(total_charges / (tenure + 1), 5000)
    df_row["support_intensity"] = min(tickets / (tenure / 12 + 0.1), 100)

    # One-hot encode
    df_enc = pd.get_dummies(df_row, columns=cat_cols, drop_first=False).astype(float)

    # Align to training feature set
    for col in feature_names:
        if col not in df_enc.columns:
            df_enc[col] = 0.0
    df_enc = df_enc[feature_names].fillna(0.0)

    # Predict
    prob = float(_model.predict_proba(df_enc)[0, 1])

    # Risk tier
    if prob >= 0.65:
        tier = "high"
    elif prob >= 0.35:
        tier = "medium"
    else:
        tier = "low"

    # Top risk factors (global importance — fast, no SHAP dependency)
    importances = _model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:3]
    top_factors = [feature_names[i] for i in top_idx]

    return {
        "churn_probability": round(prob, 4),
        "risk_tier": tier,
        "top_risk_factors": top_factors,
    }
