"""
src/preprocessing/data_understanding.py
---------------------------------------
Comprehensive Data Understanding & Profiling module.
Inspects the actual raw dataset, generates a formal Data Dictionary,
and saves full-dataset statistical & anomaly profiles for downstream
cleaning, EDA, and dashboard visualization.
"""

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from src.preprocessing.data_loader import DataLoader
from src.utils.logger import get_logger

logger = get_logger("data_understanding")


COLUMN_METADATA: Dict[str, Dict[str, str]] = {
    "step": {
        "role": "Predictor (Temporal)",
        "domain_type": "Discrete Time Index",
        "description": "Simulation time unit where 1 step equals 1 hour (range: 1 to 743 hours, ~31 days).",
        "notes": "Used to derive hour-of-day (step % 24), day-of-simulation, weekend flags, and cyclical encodings.",
    },
    "type": {
        "role": "Predictor (Categorical)",
        "domain_type": "Nominal Category",
        "description": "Transaction channel: CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER.",
        "notes": "Empirically, fraud occurs exclusively in TRANSFER and CASH_OUT transactions.",
    },
    "amount": {
        "role": "Predictor (Numeric)",
        "domain_type": "Continuous Ratio",
        "description": "Transaction amount in local simulation currency.",
        "notes": "Highly right-skewed; fraud median is ~5.9x higher than legitimate median. 16 zero-amount rows are all fraud.",
    },
    "nameOrig": {
        "role": "Identifier (Dropped before modeling)",
        "domain_type": "Entity ID",
        "description": "Unique identifier of the customer initiating the transaction (prefixed with 'C').",
        "notes": "High-cardinality ID (~6.35M unique customers); dropped from model features to prevent memorization.",
    },
    "oldbalanceOrg": {
        "role": "Predictor (Numeric)",
        "domain_type": "Continuous Ratio",
        "description": "Origin account balance immediately before the transaction.",
        "notes": "Key input to origin balance reconciliation error and account-draining indicators.",
    },
    "newbalanceOrig": {
        "role": "Predictor (Numeric)",
        "domain_type": "Continuous Ratio",
        "description": "Origin account balance immediately after the transaction.",
        "notes": "Frequently drops to 0.0 in fraudulent transactions (97.55% account-drain rate).",
    },
    "nameDest": {
        "role": "Identifier / Prefix Signal",
        "domain_type": "Entity ID",
        "description": "Recipient account identifier ('C' = Customer, 'M' = Merchant).",
        "notes": "Raw ID is dropped; prefix 'M' is extracted as isMerchantDest (0% fraud for merchants).",
    },
    "oldbalanceDest": {
        "role": "Predictor (Numeric)",
        "domain_type": "Continuous Ratio",
        "description": "Destination account balance before the transaction (0.0 for Merchant 'M' accounts).",
        "notes": "Merchant balances are unrecorded (always 0.0) in PaySim.",
    },
    "newbalanceDest": {
        "role": "Predictor (Numeric)",
        "domain_type": "Continuous Ratio",
        "description": "Destination account balance after the transaction (0.0 for Merchant 'M' accounts).",
        "notes": "Used with oldbalanceDest and amount to compute errorBalanceDest.",
    },
    "isFraud": {
        "role": "Target (Binary)",
        "domain_type": "Binary Target (0 / 1)",
        "description": "Actual ground-truth label: 1 = fraudulent agent behavior, 0 = legitimate transaction.",
        "notes": "Severely imbalanced (~0.1291% positive class).",
    },
    "isFlaggedFraud": {
        "role": "Legacy Rule Flag (Excluded)",
        "domain_type": "Binary Rule Output",
        "description": "Legacy PaySim rule flag triggered by single transfers exceeding 200,000.",
        "notes": "Catches only 16 of 8,213 frauds (0.19% recall); excluded from predictors and retained only for benchmark comparison.",
    },
}


class DataProfiler:
    """Inspects the full raw dataset and produces Data Dictionary + Dataset Profile artifacts."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        self.processed_dir = self.config["data"].get("processed_dir", "data/processed")
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def build_data_dictionary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create a data-backed dictionary from the actual DataFrame columns."""
        rows: List[Dict[str, Any]] = []
        n_rows = len(df)
        for col in df.columns:
            meta = COLUMN_METADATA.get(
                col,
                {
                    "role": "Predictor",
                    "domain_type": str(df[col].dtype),
                    "description": "Observed dataset column.",
                    "notes": "",
                },
            )
            missing_cnt = int(df[col].isnull().sum())
            nunique = int(df[col].nunique())
            if pd.api.types.is_numeric_dtype(df[col]):
                sample_range = f"[{df[col].min():,.4g}, {df[col].max():,.4g}]"
            else:
                top_vals = df[col].astype(str).value_counts().head(3).index.tolist()
                sample_range = ", ".join(top_vals)

            rows.append(
                {
                    "Column": col,
                    "Dtype": str(df[col].dtype),
                    "Role": meta["role"],
                    "Domain_Type": meta["domain_type"],
                    "Missing_Count": missing_cnt,
                    "Missing_Pct": round(missing_cnt / n_rows * 100, 4),
                    "Unique_Values": nunique,
                    "Observed_Range_or_Samples": sample_range,
                    "Description": meta["description"],
                    "Analytical_Notes": meta["notes"],
                }
            )
        return pd.DataFrame(rows)

    def profile_dataset(self, df: pd.DataFrame, memory_stats: Dict[str, float]) -> Dict[str, Any]:
        """Compute full-dataset statistical, imbalance, anomaly, and temporal profiles."""
        logger.info("Computing comprehensive full-dataset profile...")
        n_rows, n_cols = df.shape
        target = self.config["features"]["target"]

        # Class imbalance
        fraud_count = int((df[target] == 1).sum())
        legit_count = int((df[target] == 0).sum())
        fraud_pct = float(fraud_count / n_rows * 100)
        imbalance_ratio = float(legit_count / max(fraud_count, 1))

        # Dollar volume (cast to float64 before sum to avoid float32 precision loss!)
        amount_f64 = df["amount"].astype(np.float64)
        total_amount = float(amount_f64.sum())
        fraud_amount = float(amount_f64[df[target] == 1].sum())
        legit_amount = float(amount_f64[df[target] == 0].sum())

        # Transaction type breakdown
        type_grp = (
            df.groupby("type", observed=True)
            .agg(
                total_count=(target, "count"),
                fraud_count=(target, "sum"),
                total_volume=("amount", lambda s: float(s.astype(np.float64).sum())),
                mean_amount=("amount", lambda s: float(s.astype(np.float64).mean())),
                median_amount=("amount", lambda s: float(s.astype(np.float64).median())),
            )
            .reset_index()
        )
        type_grp["fraud_rate_pct"] = (type_grp["fraud_count"] / type_grp["total_count"]) * 100
        type_breakdown = type_grp.to_dict(orient="records")

        # Numeric statistics, skewness, kurtosis, IQR outliers, Z-score outliers
        num_cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
        numeric_summary: Dict[str, Dict[str, Any]] = {}
        outlier_summary: List[Dict[str, Any]] = []

        for col in num_cols:
            s = df[col].astype(np.float64)
            q1 = float(s.quantile(0.25))
            med = float(s.quantile(0.50))
            q3 = float(s.quantile(0.75))
            p95 = float(s.quantile(0.95))
            p99 = float(s.quantile(0.99))
            iqr = q3 - q1
            upper_fence = q3 + 1.5 * iqr
            lower_fence = q1 - 1.5 * iqr
            iqr_outliers = int(((s < lower_fence) | (s > upper_fence)).sum())
            mean_val = float(s.mean())
            std_val = float(s.std())
            z_outliers = int((((s - mean_val).abs() / (std_val + 1e-9)) > 3.0).sum())

            numeric_summary[col] = {
                "mean": mean_val,
                "std": std_val,
                "min": float(s.min()),
                "q25": q1,
                "median": med,
                "q75": q3,
                "p95": p95,
                "p99": p99,
                "max": float(s.max()),
                "skewness": float(s.skew()),
                "kurtosis": float(s.kurtosis()),
                "negative_count": int((s < 0).sum()),
                "zero_count": int((s == 0).sum()),
            }
            outlier_summary.append(
                {
                    "feature": col,
                    "q1": q1,
                    "q3": q3,
                    "iqr": iqr,
                    "lower_fence": lower_fence,
                    "upper_fence": upper_fence,
                    "iqr_outlier_count": iqr_outliers,
                    "iqr_outlier_pct": round(iqr_outliers / n_rows * 100, 4),
                    "zscore_gt3_count": z_outliers,
                    "zscore_gt3_pct": round(z_outliers / n_rows * 100, 4),
                    "skewness": round(float(s.skew()), 4),
                }
            )

        # Inconsistencies & Domain Anomalies
        zero_amt_mask = df["amount"] == 0
        zero_amt_total = int(zero_amt_mask.sum())
        zero_amt_fraud = int(df.loc[zero_amt_mask, target].sum())

        flagged_mask = df["isFlaggedFraud"] == 1
        flagged_total = int(flagged_mask.sum())
        flagged_true_fraud = int(df.loc[flagged_mask, target].sum())

        merchant_dest_mask = df["nameDest"].astype(str).str.startswith("M")
        merchant_dest_count = int(merchant_dest_mask.sum())
        merchant_fraud_count = int(df.loc[merchant_dest_mask, target].sum())

        drained_mask = (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
        fraud_drained_pct = float(drained_mask[df[target] == 1].mean() * 100)
        legit_drained_pct = float(drained_mask[df[target] == 0].mean() * 100)

        # Hourly & Daily temporal patterns
        hour_series = df["step"].astype(np.int32) % 24
        day_series = df["step"].astype(np.int32) // 24

        hourly_df = (
            pd.DataFrame({"hour": hour_series, target: df[target], "amount": amount_f64})
            .groupby("hour")
            .agg(
                total_tx=(target, "count"),
                fraud_tx=(target, "sum"),
                total_amount=("amount", "sum"),
            )
            .reset_index()
        )
        hourly_df["fraud_rate_pct"] = (hourly_df["fraud_tx"] / hourly_df["total_tx"]) * 100

        daily_df = (
            pd.DataFrame({"day": day_series, target: df[target], "amount": amount_f64})
            .groupby("day")
            .agg(
                total_tx=(target, "count"),
                fraud_tx=(target, "sum"),
                total_amount=("amount", "sum"),
            )
            .reset_index()
        )
        daily_df["fraud_rate_pct"] = (daily_df["fraud_tx"] / daily_df["total_tx"]) * 100

        # Fraud vs Legit summary comparison
        fraud_vs_legit = []
        for col in num_cols:
            f_vals = df.loc[df[target] == 1, col].astype(np.float64)
            l_vals = df.loc[df[target] == 0, col].astype(np.float64)
            fraud_vs_legit.append(
                {
                    "feature": col,
                    "legit_mean": float(l_vals.mean()),
                    "legit_median": float(l_vals.median()),
                    "legit_std": float(l_vals.std()),
                    "fraud_mean": float(f_vals.mean()),
                    "fraud_median": float(f_vals.median()),
                    "fraud_std": float(f_vals.std()),
                }
            )

        profile: Dict[str, Any] = {
            "overview": {
                "total_rows": int(n_rows),
                "total_columns": int(n_cols),
                "fraud_count": fraud_count,
                "legit_count": legit_count,
                "fraud_percentage": round(fraud_pct, 4),
                "imbalance_ratio": round(imbalance_ratio, 2),
                "total_amount": total_amount,
                "fraud_amount": fraud_amount,
                "legit_amount": legit_amount,
                "fraud_amount_pct": round(fraud_amount / total_amount * 100, 4),
                "duplicate_rows": int(df.duplicated().sum()),
                "total_missing_values": int(df.isnull().sum().sum()),
                "unique_orig_accounts": int(df["nameOrig"].nunique()),
                "unique_dest_accounts": int(df["nameDest"].nunique()),
                "step_min": int(df["step"].min()),
                "step_max": int(df["step"].max()),
                "memory_optimization": memory_stats,
            },
            "missing_by_column": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
            "dtypes": {k: str(v) for k, v in df.dtypes.to_dict().items()},
            "type_breakdown": type_breakdown,
            "numeric_summary": numeric_summary,
            "outlier_summary": outlier_summary,
            "fraud_vs_legit": fraud_vs_legit,
            "anomalies": {
                "zero_amount_total": zero_amt_total,
                "zero_amount_fraud": zero_amt_fraud,
                "negative_value_columns": {
                    col: numeric_summary[col]["negative_count"] for col in num_cols
                },
                "legacy_isFlaggedFraud_count": flagged_total,
                "legacy_isFlaggedFraud_true_positives": flagged_true_fraud,
                "legacy_isFlaggedFraud_recall_pct": round(flagged_true_fraud / max(fraud_count, 1) * 100, 4),
                "merchant_dest_count": merchant_dest_count,
                "merchant_fraud_count": merchant_fraud_count,
                "fraud_account_drained_pct": round(fraud_drained_pct, 2),
                "legit_account_drained_pct": round(legit_drained_pct, 2),
            },
            "hourly_pattern": hourly_df.to_dict(orient="records"),
            "daily_pattern": daily_df.to_dict(orient="records"),
        }
        return profile

    def run(self) -> Dict[str, Any]:
        """Run full data understanding workflow and persist profile + EDA sample."""
        loader = DataLoader()
        full_df, eda_df = loader.load_full_and_sample()

        # 1. Data Dictionary
        dd_df = self.build_data_dictionary(full_df)
        dd_csv = os.path.join(self.reports_dir, "data_dictionary.csv")
        dd_json = os.path.join(self.reports_dir, "data_dictionary.json")
        dd_df.to_csv(dd_csv, index=False)
        dd_df.to_json(dd_json, orient="records", indent=2)
        logger.info(f"Saved data dictionary to {dd_csv}")

        # 2. Full Dataset Profile
        profile = self.profile_dataset(full_df, loader.last_memory_stats)
        profile_path = os.path.join(self.reports_dir, "dataset_profile.json")
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2)
        logger.info(f"Saved full dataset profile to {profile_path}")

        # 3. Stratified EDA sample + Fraud-vs-Legit stats table
        eda_sample_path = os.path.join(self.processed_dir, "eda_sample.csv")
        eda_df.to_csv(eda_sample_path, index=False)
        logger.info(f"Saved stratified EDA sample ({len(eda_df):,} rows) to {eda_sample_path}")

        fvl_path = os.path.join(self.reports_dir, "fraud_vs_legit_stats.csv")
        pd.DataFrame(profile["fraud_vs_legit"]).to_csv(fvl_path, index=False)
        logger.info(f"Saved fraud vs legit statistics to {fvl_path}")

        return profile


if __name__ == "__main__":
    profiler = DataProfiler()
    prof = profiler.run()
    print("Data Understanding complete. Total rows:", prof["overview"]["total_rows"])
