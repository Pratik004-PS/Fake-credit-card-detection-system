# AI-Powered Credit Card Fraud Detection & Predictive Risk Analytics

An industry-standard **End-to-End Data Science, Machine Learning & Explainable AI (XAI)** project built on the **6.36-million-row PaySim Financial Transaction Dataset**. Prioritizes rigorous statistical profiling, anomaly auditing, domain-driven feature engineering, leakage-free validation, threshold optimization, business impact quantification, SHAP interpretability, and a 9-page dark-themed enterprise analytics dashboard.

---

## Executive Highlights (Empirically Verified)

* **Dataset Scale & Quality**: Audited **6,362,620** transactions across **11** features (`0` missing values, `0` duplicates, `0` negative amounts). Numeric downcasting reduced memory footprint by **53.4%** (`533.97 MB → 248.78 MB`).
* **Extreme Class Imbalance & Financial Exposure**: Only **8,213** transactions (**0.1291%**, `773.7:1` imbalance) are fraudulent, yet they represent **$12.06B** (**1.0535%**) of **$1.14T** total transaction volume because fraud median value (`$441,423`) is **~5.9×** higher than legitimate median (`$74,685`).
* **Critical Empirical Discoveries**:
  * **Channel Concentration**: **100%** of fraud occurs in `TRANSFER` (`4,097` frauds; `0.7688%` rate) and `CASH_OUT` (`4,116` frauds; `0.1840%` rate); `PAYMENT`, `CASH_IN`, `DEBIT`, and Merchant (`M*`) accounts have **0** frauds.
  * **Overnight Risk Spike**: Fraud rate surges from **<0.09%** during daytime (`10:00–20:00`) to **22.30%** at `05:00` (`step % 24 == 5`) as legitimate volume drops overnight while fraud volume remains steady.
  * **Account Draining Signature**: **97.55%** of fraudulent transactions completely empty the origin account (`newbalanceOrig == 0`) vs. **23.80%** of legitimate transactions.
  * **Zero-Amount Fraud Anomaly**: All **16** zero-amount transactions (`amount == $0.00`) are confirmed fraudulent `CASH_OUT` cases—explicitly retained and encoded via `is_zero_amount` instead of blindly dropped.
  * **Legacy Rule Failure**: PaySim's built-in `isFlaggedFraud` rule caught only **16 / 8,213** frauds (**0.19%** recall) on the full dataset and **0 / 77** on the held-out test split.
* **Leakage-Free Champion Model**: **XGBoost** (`class_weights` selected via CV ablation over `SMOTE` and `original`, tuned via Optuna 5-Fold Stratified CV `PR-AUC = 0.99963`, Out-of-Fold threshold = `0.9833`) achieved **Precision = 1.0000, Recall = 1.0000, F1 = 1.0000, PR-AUC = 1.0000, MCC = 1.0000** on the 60,000-row held-out test set (`TP=77, FP=0, FN=0, TN=59,923`), preventing **$121.29M** (`100%`) of test fraud exposure.

---

## Project Architecture

```text
Fake-credit-card-detection-system/
├── config/config.yaml                   # Pipeline, feature, imbalance & model configs
├── data/
│   ├── raw/                             # PaySim CSV (excluded from git)
│   └── processed/                       # Stratified EDA sample (excluded from git)
├── src/
│   ├── preprocessing/
│   │   ├── data_loader.py               # Memory downcasting & exact stratified sampling
│   │   ├── data_understanding.py        # Full-dataset profiler & Data Dictionary generator
│   │   ├── cleaner.py                   # Missing/duplicate/outlier/zero-amount audit & train-only imputer
│   │   └── preprocessor.py              # Leakage-free ColumnTransformer (RobustScaler + StandardScaler + OHE)
│   ├── eda/
│   │   └── eda_analyzer.py              # Publication-grade EDA plots & statistical insights JSON
│   ├── feature_engineering/
│   │   ├── features.py                  # 20 domain-engineered features (batch DF + single dict)
│   │   └── feature_selector.py          # Training-only VIF multicollinearity & Mutual Information ranking
│   ├── models/
│   │   ├── trainer.py                   # Imbalance ablation & 6-model Stratified 5-Fold CV benchmark
│   │   └── tune.py                      # Optuna TPE tuning (CV PR-AUC) + Out-of-Fold threshold tuning
│   ├── evaluation/
│   │   └── evaluator.py                 # ROC/PR curves, Confusion Matrices, threshold sweep & business impact
│   ├── explainability/
│   │   └── explain.py                   # Global SHAP (bar/beeswarm) + local waterfalls & plain-English narratives
│   └── utils/                           # Logging & standalone evaluation runner
├── dashboard/
│   ├── app.py                           # 9-page dark-themed Enterprise Streamlit & Plotly UI
│   ├── pages_eda.py                     # Pages 1-4: Overview, Exploration, Cleaning, Feature Analysis
│   ├── pages_ml.py                      # Pages 5-9: Detection, Batch, Evaluation, XAI, Analytics Report
│   └── helpers.py                       # Standalone artifact caching, scoring & dark Plotly styling
├── notebooks/
│   └── 01_end_to_end_fraud_analytics.ipynb
├── api/                                 # Optional lightweight FastAPI inference layer
├── tests/                               # Unit & integration tests (pytest)
├── artifacts/
│   ├── eda/                             # 7 static EDA charts
│   ├── evaluation/                      # Metrics JSON, CV/comparison CSVs, ROC/PR/CM/SHAP plots
│   ├── models/                          # Saved preprocessor.joblib & best_model.joblib
│   └── reports/                         # Data dictionary, dataset profile, VIF, MI, cleaning & ablation reports
└── run_pipeline.py                      # Single-command End-to-End pipeline orchestrator
```

---

## Model Benchmark & Selection Rationale

All 6 classifiers were evaluated using **Stratified 5-Fold Cross-Validation** on the 240,000-row training split (`310` frauds) and tested on the untouched 60,000-row held-out test split (`77` frauds). *(Kernel RBF SVM was intentionally excluded because $O(n^2)$–$O(n^3)$ scaling is computationally prohibitive on 300k–6.36M rows and lacks native TreeSHAP support.)*

| Model | CV F1 (Mean) | CV PR-AUC (Mean) | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Train+CV Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** *(Selected)* | **0.9968** | 0.9974 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 13.50s |
| **LightGBM** | 0.9967 | 0.9969 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12.46s |
| **CatBoost** | 0.9952 | 0.9992 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 43.26s |
| **Random Forest** | 0.9901 | **0.9999** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 43.28s |
| **Decision Tree** | 0.9463 | 0.9791 | 0.9277 | 1.0000 | 0.9625 | 0.9998 | 1.0000 | 24.81s |
| **Logistic Regression** | 0.1041 | 0.6999 | 0.0527 | 1.0000 | 0.1001 | 0.6991 | 0.9986 | 93.82s |

*Why `class_weights` over `SMOTE`?* When tested inside `imblearn.pipeline.Pipeline` (zero CV leakage), `class_weights` achieved higher Stratified CV F1 (`0.99677`) than both `original` (`0.99510`) and `SMOTE` (`0.99360`), avoiding synthetic boundary noise while out-of-fold threshold tuning (`0.9833`) corrected probability calibration shift.

---

## Explainable AI (Top SHAP Fraud Drivers)

| Rank | Feature | Share of Total \|SHAP\| | Domain Meaning |
| :---: | :--- | :---: | :--- |
| 1 | `errorBalanceOrig` | **41.90%** | Origin balance reconciliation discrepancy (`newbalanceOrig + amount - oldbalanceOrg`) |
| 2 | `is_account_drained` | **28.29%** | Origin account emptied to `$0.00` (`97.55%` of fraud vs. `23.80%` of legitimate) |
| 3 | `balance_delta_orig` | **13.34%** | Net balance removed from origin account (`oldbalanceOrg - newbalanceOrig`) |
| 4 | `amountOrigRatio` | **4.70%** | Fraction of origin balance moved (`~1.0` during account takeover drains) |
| 5 | `amount` | **3.26%** | Transaction ticket size |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Data Science Pipeline
Place the PaySim CSV in `data/raw/` (either `paysim.csv` or Kaggle's `PS_20174392719_1491204439457_log.csv`) and run:
```bash
python -m src.preprocessing.data_understanding
python run_pipeline.py
```

### 3. Launch the 9-Page Enterprise Streamlit Analytics Dashboard
```bash
streamlit run dashboard/app.py
```
Pages included: **1. Overview** · **2. Data Exploration** · **3. Data Cleaning** · **4. Feature Analysis** · **5. Fraud Detection** · **6. Batch Prediction** · **7. Model Evaluation** · **8. Explainable AI** · **9. Analytics Report**

### 4. Run Automated Tests
```bash
python -m pytest tests/ -v
```
