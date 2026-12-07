import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger("data_loader")


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DataLoader:
    """Locates, loads, memory-optimizes, and stratified-samples the PaySim dataset."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.raw_dir = self.config["data"]["raw_dir"]
        self.processed_dir = self.config["data"].get("processed_dir", "data/processed")
        self.dataset_name = self.config["data"]["dataset_name"]
        self.target_col = self.config["features"]["target"]
        self.last_memory_stats: Dict[str, float] = {}

    def find_and_setup_dataset(self) -> str:
        """
        Locate the transaction CSV file in data/raw/ or workspace root.
        Supports both configured dataset_name (e.g., paysim.csv) and Kaggle's
        default PaySim filename (PS_*.csv).
        """
        target_path = os.path.join(self.raw_dir, self.dataset_name)
        if os.path.exists(target_path):
            logger.info(f"Dataset found at target location: {target_path}")
            return target_path

        # Check data/raw for Kaggle's default PS_*.csv or any large CSV
        if os.path.isdir(self.raw_dir):
            for fname in sorted(os.listdir(self.raw_dir)):
                if fname.endswith(".csv"):
                    candidate = os.path.join(self.raw_dir, fname)
                    if fname.startswith("PS_") or os.path.getsize(candidate) > 50 * 1024 * 1024:
                        logger.info(f"Dataset located in {self.raw_dir}: {candidate}")
                        return candidate

        # Search at workspace root
        if os.path.exists(self.dataset_name):
            os.makedirs(self.raw_dir, exist_ok=True)
            shutil.move(self.dataset_name, target_path)
            logger.info(f"Dataset found at root and moved to: {target_path}")
            return target_path

        # Fallback recursive search for large CSV (> 100 MB)
        logger.warning(f"Dataset {self.dataset_name} not found directly. Searching workspace for CSV files...")
        for root, _, files in os.walk("."):
            if ".git" in root or "artifacts" in root:
                continue
            for file in files:
                if file.endswith(".csv"):
                    file_path = os.path.join(root, file)
                    if os.path.getsize(file_path) > 100 * 1024 * 1024:
                        os.makedirs(self.raw_dir, exist_ok=True)
                        dest = os.path.join(self.raw_dir, file)
                        if os.path.abspath(file_path) != os.path.abspath(dest):
                            shutil.move(file_path, dest)
                        logger.info(f"Found large CSV {file} in {root}; using {dest}")
                        return dest

        raise FileNotFoundError(
            "Transaction dataset (CSV) could not be located in data/raw/ or workspace."
        )

    def optimize_memory(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Downcast numeric columns and convert low-cardinality strings to category
        to reduce RAM footprint significantly (~65-75% on PaySim).
        """
        start_mem = float(df.memory_usage(deep=False).sum() / 1024**2)
        logger.info(f"Memory usage before optimization: {start_mem:.2f} MB")

        for col in df.columns:
            col_type = df[col].dtype
            if pd.api.types.is_integer_dtype(col_type):
                c_min, c_max = df[col].min(), df[col].max()
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            elif pd.api.types.is_float_dtype(col_type):
                c_min, c_max = df[col].min(), df[col].max()
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
            elif col_type == object and df[col].nunique() < 50:
                df[col] = df[col].astype("category")

        end_mem = float(df.memory_usage(deep=False).sum() / 1024**2)
        reduction = ((start_mem - end_mem) / start_mem) * 100 if start_mem > 0 else 0.0
        self.last_memory_stats = {
            "before_mb": round(start_mem, 2),
            "after_mb": round(end_mem, 2),
            "reduction_pct": round(reduction, 2),
        }
        logger.info(
            f"Memory usage after optimization: {end_mem:.2f} MB ({reduction:.1f}% reduction)"
        )
        return df

    def get_summary_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate a concise structural summary report for a DataFrame."""
        missing_vals = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
        dtypes = {k: str(v) for k, v in df.dtypes.to_dict().items()}

        report: Dict[str, Any] = {
            "dimensions": [int(df.shape[0]), int(df.shape[1])],
            "columns": list(df.columns),
            "missing_values": missing_vals,
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_usage_mb": round(float(df.memory_usage(deep=False).sum() / 1024**2), 2),
            "data_types": dtypes,
        }

        if self.target_col in df.columns:
            class_counts = df[self.target_col].value_counts().to_dict()
            class_ratios = df[self.target_col].value_counts(normalize=True).to_dict()
            report["target_distribution"] = {
                "counts": {str(int(k)): int(v) for k, v in class_counts.items()},
                "ratios": {str(int(k)): float(v) for k, v in class_ratios.items()},
            }

        logger.info(f"Dataset Dimensions: {df.shape[0]:,} rows, {df.shape[1]} columns")
        return report

    def stratified_downsample(self, df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
        """Return an exact stratified subsample preserving target class proportions."""
        if sample_size >= len(df):
            return df
        sampled_df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df[self.target_col],
            random_state=self.config["data"]["random_state"],
        )
        return sampled_df.reset_index(drop=True)

    def load_data(
        self, use_full: Optional[bool] = None, sample_size: Optional[int] = None
    ) -> pd.DataFrame:
        """Load dataset, optimize types, validate schema, and optionally stratified-sample."""
        file_path = self.find_and_setup_dataset()
        logger.info(f"Loading data from {file_path}...")

        df = pd.read_csv(file_path)
        df = self.optimize_memory(df)

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataset.")

        self.get_summary_report(df)

        should_use_full = (
            use_full if use_full is not None else self.config["data"]["use_full_dataset"]
        )
        target_sample_size = (
            sample_size if sample_size is not None else self.config["data"]["sample_size"]
        )

        if not should_use_full and target_sample_size < len(df):
            logger.info(f"Performing stratified sampling to obtain {target_sample_size:,} rows...")
            df = self.stratified_downsample(df, target_sample_size)
            self.get_summary_report(df)

        return df

    def load_full_and_sample(
        self, eda_sample_size: Optional[int] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load the full dataset once and return (full_df, stratified_eda_sample)."""
        full_df = self.load_data(use_full=True)
        n_eda = eda_sample_size or self.config["data"].get("eda_sample_size", 150000)
        eda_df = self.stratified_downsample(full_df, n_eda)
        return full_df, eda_df


if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_data()
    print(data.head())
