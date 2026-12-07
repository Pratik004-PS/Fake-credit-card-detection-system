"""
src/feature_engineering/features.py
-----------------------------------
Domain-driven Feature Engineering for PaySim Financial Fraud Detection.
Supports both vectorized DataFrame transformations (training/EDA/batch)
and single-record dictionary transformations (real-time inference).
"""

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("features")

FEATURE_RATIONALE: Dict[str, Dict[str, str]] = {
    "log_amount": {
        "category": "Amount Transformation",
        "formula": "log1p(amount)",
        "rationale": "Compresses extreme right skewness (skewness=30.99) so linear models and visualizations separate fraud (~$441K median) from legitimate (~$75K median) cleanly.",
    },
    "isHighValue": {
        "category": "Amount Threshold",
        "formula": "1 if amount > 200,000 else 0",
        "rationale": "Mirrors PaySim's regulatory monitoring threshold while letting ML combine it with balance discrepancies.",
    },
    "is_zero_amount": {
        "category": "Anomaly Indicator",
        "formula": "1 if amount == 0 else 0",
        "rationale": "Captures the empirically observed anomaly where all 16 zero-amount CASH_OUT transactions in PaySim are fraudulent.",
    },
    "hour": {
        "category": "Temporal",
        "formula": "step % 24",
        "rationale": "Extracts hour-of-day; empirically fraud rate spikes from ~0.07% (daytime) to 16.2%-22.3% during 03:00-05:00.",
    },
    "day": {
        "category": "Temporal",
        "formula": "step // 24",
        "rationale": "Captures simulation day index (0-30) to track temporal drift or burst fraud campaigns.",
    },
    "is_weekend": {
        "category": "Temporal",
        "formula": "1 if (step // 24) % 7 >= 5 else 0",
        "rationale": "Flags weekend activity windows where legitimate consumer volume shifts.",
    },
    "hour_sin": {
        "category": "Cyclical Temporal",
        "formula": "sin(2 * pi * hour / 24)",
        "rationale": "Preserves circular midnight wrap-around continuity (hour 23 adjacent to hour 0) for linear and distance models.",
    },
    "hour_cos": {
        "category": "Cyclical Temporal",
        "formula": "cos(2 * pi * hour / 24)",
        "rationale": "Pairs with hour_sin to uniquely encode circular 24-hour time-of-day.",
    },
    "is_high_risk_hour": {
        "category": "Temporal Risk Window",
        "formula": "1 if 2 <= hour <= 7 else 0",
        "rationale": "Targets the early-morning window (02:00-07:00) where transaction volume drops sharply while fraud count stays constant, driving fraud rate >3.6%-22.3%.",
    },
    "errorBalanceOrig": {
        "category": "Balance Reconciliation",
        "formula": "newbalanceOrig + amount - oldbalanceOrg",
        "rationale": "Measures accounting discrepancy on origin account; fraud median error is 0.00 (exact drain) vs ~$69K for legitimate activity.",
    },
    "errorBalanceDest": {
        "category": "Balance Reconciliation",
        "formula": "oldbalanceDest + amount - newbalanceDest",
        "rationale": "Measures recipient balance discrepancy; fraud transfers often leave destination balances un-updated or mismatched (median ~2.2K, mean ~732K).",
    },
    "balance_delta_orig": {
        "category": "Balance Movement",
        "formula": "oldbalanceOrg - newbalanceOrig",
        "rationale": "Captures net funds removed from origin account regardless of transaction direction.",
    },
    "balance_delta_dest": {
        "category": "Balance Movement",
        "formula": "newbalanceDest - oldbalanceDest",
        "rationale": "Captures net funds credited to destination account.",
    },
    "amountOrigRatio": {
        "category": "Interaction Ratio",
        "formula": "amount / (oldbalanceOrg + 1e-5)",
        "rationale": "Measures fraction of origin balance moved in a single transaction (~1.0 when fraud drains the entire account).",
    },
    "amountDestRatio": {
        "category": "Interaction Ratio",
        "formula": "amount / (oldbalanceDest + 1e-5)",
        "rationale": "Measures relative transaction spike compared to recipient's prior balance.",
    },
    "is_account_drained": {
        "category": "Behavioral Fraud Flag",
        "formula": "1 if (oldbalanceOrg > 0 and newbalanceOrig == 0) else 0",
        "rationale": "Empirically observed in 97.55% of fraudulent transactions vs 23.80% of legitimate transactions.",
    },
    "origZeroBalance": {
        "category": "Account State",
        "formula": "1 if oldbalanceOrg == 0 else 0",
        "rationale": "Flags transactions initiated from zero-balance origin accounts.",
    },
    "destZeroBalance": {
        "category": "Account State",
        "formula": "1 if oldbalanceDest == 0 else 0",
        "rationale": "Flags transactions sent to empty/untracked recipient accounts.",
    },
    "isMerchantDest": {
        "category": "Entity Type",
        "formula": "1 if nameDest starts with 'M' else 0",
        "rationale": "Extracts merchant vs customer counterparty signal from raw ID before dropping nameDest; 0% fraud occurs at merchant destinations.",
    },
    "is_fraud_eligible_type": {
        "category": "Channel Risk",
        "formula": "1 if type in {'TRANSFER', 'CASH_OUT'} else 0",
        "rationale": "Empirically 100% of PaySim frauds occur in TRANSFER and CASH_OUT channels.",
    },
}


class FeatureEngineer:
    """
    Engineers domain-grounded features for financial fraud detection.
    Supports both batch DataFrame input and single-record dictionary input.
    """

    def __init__(self):
        pass

    def fit(self, df: pd.DataFrame = None):
        """Stateless deterministic transforms; keeps scikit-learn transformer API."""
        return self

    def transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features on a pandas DataFrame without modifying input in place."""
        logger.info("Engineering features on DataFrame...")
        df = df.copy()

        step = df["step"].astype(np.int32)
        amount = df["amount"].astype(np.float64)
        old_orig = df["oldbalanceOrg"].astype(np.float64)
        new_orig = df["newbalanceOrig"].astype(np.float64)
        old_dest = df["oldbalanceDest"].astype(np.float64)
        new_dest = df["newbalanceDest"].astype(np.float64)
        tx_type = df["type"].astype(str)
        name_dest_str = df["nameDest"].astype(str)

        # 1. Temporal & cyclical features
        hour = (step % 24).astype(np.int8)
        day = (step // 24).astype(np.int16)
        df["hour"] = hour
        df["day"] = day
        df["is_weekend"] = ((day % 7) >= 5).astype(np.int8)
        df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df["is_high_risk_hour"] = ((hour >= 2) & (hour <= 7)).astype(np.int8)

        # 2. Amount transformations & anomaly flags
        df["log_amount"] = np.log1p(np.maximum(amount, 0.0)).astype(np.float32)
        df["isHighValue"] = (amount > 200000).astype(np.int8)
        df["is_zero_amount"] = (amount == 0.0).astype(np.int8)

        # 3. Balance discrepancies & deltas
        df["errorBalanceOrig"] = (new_orig + amount - old_orig).astype(np.float32)
        df["errorBalanceDest"] = (old_dest + amount - new_dest).astype(np.float32)
        df["balance_delta_orig"] = (old_orig - new_orig).astype(np.float32)
        df["balance_delta_dest"] = (new_dest - old_dest).astype(np.float32)

        # 4. Interaction ratios & draining flags
        df["amountOrigRatio"] = (amount / (old_orig + 1e-5)).astype(np.float32)
        df["amountDestRatio"] = (amount / (old_dest + 1e-5)).astype(np.float32)
        df["is_account_drained"] = ((old_orig > 0.0) & (new_orig == 0.0)).astype(np.int8)

        # 5. Account & channel indicators
        df["origZeroBalance"] = (old_orig == 0.0).astype(np.int8)
        df["destZeroBalance"] = (old_dest == 0.0).astype(np.int8)
        df["isMerchantDest"] = name_dest_str.str.startswith("M").astype(np.int8)
        df["is_fraud_eligible_type"] = tx_type.isin(["TRANSFER", "CASH_OUT"]).astype(np.int8)

        # Clean any numeric inf/NaN safely
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

        logger.info(f"Engineered features successfully. Total columns: {len(df.columns)}")
        return df

    def transform_dict(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Engineer identical features for a single transaction dictionary."""
        rec = record.copy()

        step = int(rec.get("step", 1))
        amount = float(rec.get("amount", 0.0))
        old_orig = float(rec.get("oldbalanceOrg", 0.0))
        new_orig = float(rec.get("newbalanceOrig", 0.0))
        old_dest = float(rec.get("oldbalanceDest", 0.0))
        new_dest = float(rec.get("newbalanceDest", 0.0))
        name_dest = str(rec.get("nameDest", ""))
        tx_type = str(rec.get("type", "")).upper()

        hour = int(step % 24)
        day = int(step // 24)

        rec["hour"] = hour
        rec["day"] = day
        rec["is_weekend"] = int((day % 7) >= 5)
        rec["hour_sin"] = float(math.sin(2.0 * math.pi * hour / 24.0))
        rec["hour_cos"] = float(math.cos(2.0 * math.pi * hour / 24.0))
        rec["is_high_risk_hour"] = int(2 <= hour <= 7)

        rec["log_amount"] = float(math.log1p(max(amount, 0.0)))
        rec["isHighValue"] = int(amount > 200000)
        rec["is_zero_amount"] = int(amount == 0.0)

        rec["errorBalanceOrig"] = float(new_orig + amount - old_orig)
        rec["errorBalanceDest"] = float(old_dest + amount - new_dest)
        rec["balance_delta_orig"] = float(old_orig - new_orig)
        rec["balance_delta_dest"] = float(new_dest - old_dest)

        rec["amountOrigRatio"] = float(amount / (old_orig + 1e-5))
        rec["amountDestRatio"] = float(amount / (old_dest + 1e-5))
        rec["is_account_drained"] = int(old_orig > 0.0 and new_orig == 0.0)

        rec["origZeroBalance"] = int(old_orig == 0.0)
        rec["destZeroBalance"] = int(old_dest == 0.0)
        rec["isMerchantDest"] = int(name_dest.startswith("M"))
        rec["is_fraud_eligible_type"] = int(tx_type in {"TRANSFER", "CASH_OUT"})

        return rec
