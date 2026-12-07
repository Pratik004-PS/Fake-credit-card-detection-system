"""
src/explainability/explain.py
-----------------------------
Explainable AI (SHAP) module for Global Feature Importance, Local Waterfall
Explanations, and Human-Readable Risk Narratives.
"""

import os
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from src.utils.logger import get_logger

logger = get_logger("explain")


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class FraudExplainer:
    """Computes global and local SHAP explanations for tree-based fraud models."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.artifact_dir = self.config["models"]["artifact_dir"]
        self.evaluation_dir = self.config["models"]["evaluation_dir"]
        self.saved_model_path = os.path.join(
            self.artifact_dir, self.config["models"]["saved_model"]
        )
        self.model: Any = None
        self.estimator: Any = None
        self.explainer: Any = None
        os.makedirs(self.evaluation_dir, exist_ok=True)

    @staticmethod
    def _unwrap_estimator(model: Any) -> Any:
        """Extract underlying classifier if wrapped inside an imblearn/sklearn Pipeline."""
        if hasattr(model, "named_steps") and "clf" in model.named_steps:
            return model.named_steps["clf"]
        return model

    def load_resources(self) -> None:
        """Load saved model and initialize SHAP TreeExplainer."""
        if self.model is None:
            if not os.path.exists(self.saved_model_path):
                raise FileNotFoundError(f"Saved model not found at {self.saved_model_path}")
            self.model = joblib.load(self.saved_model_path)
            self.estimator = self._unwrap_estimator(self.model)
            logger.info(f"Initializing SHAP TreeExplainer for {type(self.estimator).__name__}...")
            self.explainer = shap.TreeExplainer(self.estimator)

    @staticmethod
    def _extract_class1_shap(shap_vals: Any) -> np.ndarray:
        if isinstance(shap_vals, list):
            return np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    def get_shap_values(self, X_transformed: np.ndarray) -> np.ndarray:
        self.load_resources()
        raw_vals = self.explainer.shap_values(X_transformed)
        return self._extract_class1_shap(raw_vals)

    def save_global_importance_plots(
        self, X_transformed: np.ndarray, feature_names: List[str]
    ) -> pd.DataFrame:
        """Generate SHAP bar plot, beeswarm plot, and ranked CSV table."""
        self.load_resources()
        logger.info("Generating global SHAP summary plots and feature importance ranking...")
        shap_vals_c1 = self.get_shap_values(X_transformed)

        # Save numeric global importance table
        mean_abs = np.abs(shap_vals_c1).mean(axis=0)
        mean_signed = shap_vals_c1.mean(axis=0)
        imp_df = (
            pd.DataFrame(
                {
                    "Feature": feature_names,
                    "Mean_Abs_SHAP": mean_abs,
                    "Mean_Signed_SHAP": mean_signed,
                }
            )
            .sort_values("Mean_Abs_SHAP", ascending=False)
            .reset_index(drop=True)
        )
        imp_df["Contribution_Share_Pct"] = (
            imp_df["Mean_Abs_SHAP"] / max(float(imp_df["Mean_Abs_SHAP"].sum()), 1e-12) * 100
        )
        imp_csv = os.path.join(self.evaluation_dir, "shap_global_importance.csv")
        imp_df.to_csv(imp_csv, index=False)

        # 1. Bar plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_vals_c1, X_transformed, feature_names=feature_names, plot_type="bar", show=False
        )
        plt.title("Global SHAP Feature Importance (Mean |SHAP Value|)")
        plt.savefig(
            os.path.join(self.evaluation_dir, "shap_summary_bar.png"),
            dpi=220,
            bbox_inches="tight",
        )
        plt.close()

        # 2. Beeswarm plot
        plt.figure(figsize=(10, 6.5))
        shap.summary_plot(shap_vals_c1, X_transformed, feature_names=feature_names, show=False)
        plt.title("SHAP Summary Beeswarm (Feature Value Impact on Fraud Risk)")
        plt.savefig(
            os.path.join(self.evaluation_dir, "shap_summary_beeswarm.png"),
            dpi=220,
            bbox_inches="tight",
        )
        plt.close()

        logger.info(f"Global SHAP plots & ranking saved to {self.evaluation_dir}")
        return imp_df

    def get_local_explanation(
        self, x_transformed: np.ndarray, feature_names: List[str]
    ) -> Dict[str, Any]:
        """Compute SHAP impacts for a single transformed transaction row."""
        self.load_resources()
        if x_transformed.ndim == 1:
            x_transformed = x_transformed.reshape(1, -1)

        shap_c1 = self.get_shap_values(x_transformed)[0]
        impacts = [
            {
                "feature": name,
                "shap_value": float(val),
                "transformed_value": float(raw_val),
            }
            for name, val, raw_val in zip(feature_names, shap_c1, x_transformed[0])
        ]
        impacts.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        exp_val = self.explainer.expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_value = float(exp_val[1] if len(exp_val) > 1 else exp_val[0])
        else:
            base_value = float(exp_val)

        return {"base_value": base_value, "impacts": impacts}

    def save_local_waterfall_plot(
        self,
        x_transformed: np.ndarray,
        feature_names: List[str],
        filename: str = "shap_waterfall.png",
        title: str = "SHAP Local Explanation (Waterfall)",
    ) -> str:
        """Generate and save a local SHAP waterfall plot for a single transaction."""
        self.load_resources()
        if x_transformed.ndim == 1:
            x_transformed = x_transformed.reshape(1, -1)

        shap_c1 = self.get_shap_values(x_transformed)[0]
        exp_val = self.explainer.expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_value = float(exp_val[1] if len(exp_val) > 1 else exp_val[0])
        else:
            base_value = float(exp_val)

        exp = shap.Explanation(
            values=shap_c1,
            base_values=base_value,
            data=x_transformed[0],
            feature_names=feature_names,
        )

        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(exp, max_display=12, show=False)
        plt.title(title, pad=18)
        path = os.path.join(self.evaluation_dir, filename)
        plt.savefig(path, dpi=220, bbox_inches="tight")
        plt.close()
        logger.info(f"Local SHAP waterfall saved to {path}")
        return path

    @staticmethod
    def generate_human_explanation(
        impacts: List[Dict[str, Any]],
        probability: float,
        threshold: float,
        raw_record: Dict[str, Any],
    ) -> List[str]:
        """Translate top SHAP contributors & transaction context into plain-English insights."""
        verdict = "HIGH FRAUD RISK" if probability >= threshold else "LOW FRAUD RISK (LEGITIMATE)"
        lines = [
            f"**Decision**: {verdict} — predicted probability **{probability * 100:.2f}%** vs. threshold **{threshold * 100:.2f}%**."
        ]

        # Domain context cues
        amount = float(raw_record.get("amount", 0.0))
        old_org = float(raw_record.get("oldbalanceOrg", 0.0))
        new_org = float(raw_record.get("newbalanceOrig", 0.0))
        step = int(raw_record.get("step", 1))
        hour = step % 24
        tx_type = str(raw_record.get("type", ""))

        if old_org > 0 and new_org == 0:
            lines.append(
                f"**Origin Account Drained**: Account balance dropped from ${old_org:,.2f} to $0.00 (observed in 97.55% of PaySim frauds)."
            )
        if tx_type in {"TRANSFER", "CASH_OUT"}:
            lines.append(f"**High-Risk Channel**: Transaction uses `{tx_type}`, one of the only two PaySim channels with historical fraud.")
        if 2 <= hour <= 7:
            lines.append(f"**High-Risk Time Window**: Occurred at hour `{hour:02d}:00`, inside the 02:00–07:00 peak fraud-rate window.")
        if amount == 0:
            lines.append("**Zero-Amount Anomaly**: `amount == $0.00` matches the 100%-fraudulent zero-amount CASH_OUT anomaly.")

        top_pos = [x for x in impacts if x["shap_value"] > 0][:3]
        top_neg = [x for x in impacts if x["shap_value"] < 0][:2]
        if top_pos:
            pos_str = ", ".join(f"`{x['feature']}` (+{x['shap_value']:.3f})" for x in top_pos)
            lines.append(f"**Top Risk-Increasing SHAP Drivers**: {pos_str}.")
        if top_neg:
            neg_str = ", ".join(f"`{x['feature']}` ({x['shap_value']:.3f})" for x in top_neg)
            lines.append(f"**Top Risk-Reducing SHAP Drivers**: {neg_str}.")

        return lines
