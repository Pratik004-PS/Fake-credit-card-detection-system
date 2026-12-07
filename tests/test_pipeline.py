import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.features import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.preprocessor import DataPreprocessor


@pytest.fixture
def mock_transaction_df():
    return pd.DataFrame(
        {
            "step": [4, 15],
            "type": ["TRANSFER", "CASH_OUT"],
            "amount": [181.0, 0.0],
            "nameOrig": ["C130548614", "C214589632"],
            "oldbalanceOrg": [181.0, 0.0],
            "newbalanceOrig": [0.0, 0.0],
            "nameDest": ["C553264065", "M852146932"],
            "oldbalanceDest": [0.0, 0.0],
            "newbalanceDest": [0.0, 0.0],
            "isFraud": [1, 1],
        }
    )


def test_data_cleaner_audit(mock_transaction_df):
    cleaner = DataCleaner()
    cleaned, report = cleaner.audit_and_clean(mock_transaction_df, save_report=False)
    assert len(cleaned) == 2
    assert report["zero_amount_transactions"] == 1
    assert report["zero_amount_fraud_count"] == 1
    assert report["duplicates_found"] == 0


def test_feature_engineer_df(mock_transaction_df):
    fe = FeatureEngineer()
    df_transformed = fe.transform_df(mock_transaction_df)

    expected_cols = [
        "hour", "day", "is_weekend", "hour_sin", "hour_cos",
        "is_high_risk_hour", "log_amount", "isHighValue", "is_zero_amount",
        "errorBalanceOrig", "errorBalanceDest", "balance_delta_orig",
        "balance_delta_dest", "amountOrigRatio", "amountDestRatio",
        "is_account_drained", "origZeroBalance", "destZeroBalance",
        "isMerchantDest", "is_fraud_eligible_type",
    ]
    for col in expected_cols:
        assert col in df_transformed.columns

    assert df_transformed.loc[0, "hour"] == 4
    assert df_transformed.loc[0, "is_high_risk_hour"] == 1
    assert df_transformed.loc[0, "is_account_drained"] == 1
    assert df_transformed.loc[0, "isMerchantDest"] == 0
    assert df_transformed.loc[0, "errorBalanceOrig"] == pytest.approx(0.0)
    assert df_transformed.loc[1, "isMerchantDest"] == 1
    assert df_transformed.loc[1, "is_zero_amount"] == 1


def test_feature_engineer_dict_matches_df(mock_transaction_df):
    fe = FeatureEngineer()
    df_t = fe.transform_df(mock_transaction_df)
    rec = mock_transaction_df.iloc[0].to_dict()
    rec_t = fe.transform_dict(rec)

    assert rec_t["hour"] == int(df_t.loc[0, "hour"])
    assert rec_t["is_account_drained"] == int(df_t.loc[0, "is_account_drained"])
    assert rec_t["log_amount"] == pytest.approx(float(df_t.loc[0, "log_amount"]), rel=1e-5)
    assert rec_t["errorBalanceOrig"] == pytest.approx(float(df_t.loc[0, "errorBalanceOrig"]), rel=1e-5)


def test_preprocessor_pipeline_no_leakage():
    mock_large_df = pd.DataFrame(
        {
            "step": [1, 4, 10, 14, 20, 28, 30, 5, 12, 18],
            "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"] * 2,
            "amount": [100.0, 200.0, 300.0, 400.0, 500.0] * 2,
            "nameOrig": [f"C_orig_{i}" for i in range(10)],
            "oldbalanceOrg": [1000.0] * 10,
            "newbalanceOrig": [900.0, 0.0, 700.0, 1400.0, 500.0] * 2,
            "nameDest": [f"C_dest_{i}" for i in range(10)],
            "oldbalanceDest": [100.0] * 10,
            "newbalanceDest": [200.0] * 10,
            "isFraud": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        }
    )

    fe = FeatureEngineer()
    df_engineered = fe.transform_df(mock_large_df)

    prep = DataPreprocessor()
    X_train, X_test, y_train, y_test = prep.split_data(df_engineered)

    X_train_trans = prep.fit_transform(X_train)
    X_test_trans = prep.transform(X_test)

    assert X_train_trans.shape == (8, len(prep.feature_names_out_))
    assert X_test_trans.shape == (2, len(prep.feature_names_out_))
    assert "amount" in prep.feature_names_out_
    assert "log_amount" in prep.feature_names_out_


def test_class_weights_calculation():
    y = np.array([0] * 90 + [1] * 10)
    w = ModelTrainer.get_class_weights(y)
    assert w[1] > w[0]
    assert w[1] == pytest.approx(5.0)
