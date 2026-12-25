# BFSI — Credit Risk Scoring & Fraud Detection

**Programme:** Professional Program in Data Science, ML, AI & GenAI  
**Week:** 3 of 6 — Credit Risk Modeling, Calibration, Policy & Explainability

---

## Project Overview

This repository contains the Week 1, Week 2, and Week 3 deliverables for the BFSI applied data science internship.

- **Week 1** covered problem framing, data auditing, SQL queries and EDA.
- **Week 2** built stateless feature engineering, a no-leakage preprocessing pipeline, reproducible train/validation/test splits, and a formal validation design note.
- **Week 3** completes the Credit Risk Modeling track: training and comparing Logistic Regression, a Weight-of-Evidence (WoE) scorecard, Random Forest, and XGBoost; calibrating probabilities; simulating an expected-loss approval cutoff; generating SHAP reason codes; auditing fairness by age band; and evaluating the frozen bundle once on the held-out test set.

Both tracks are developed in parallel and kept fully independent — the credit and fraud datasets are never joined.

---

## Datasets

| Track | File | Rows | Target |
|---|---|---|---|
| Fraud Detection | `Banking_Finance_dataset.csv` (PaySim) | 6,362,620 | `isFraud` |
| Credit Risk | `cs-training.csv` (Give Me Some Credit) | 150,000 | `SeriousDlqin2yrs` |



---

## Repository Structure

```
bfsi-week1/
├── data/
│   ├── raw/                              # local only — do not commit raw data
│   └── processed/                        # SQLite database (auto-generated)
├── models/
│   ├── credit_model.joblib               # frozen Week 3 XGBoost + Platt calibrator
│   ├── credit_preprocessor.joblib        # fitted credit pipeline (Week 2)
│   └── fraud_preprocessor.joblib         # fitted fraud pipeline (Week 2)
├── notebooks/
│   ├── 02_fraud_data_audit_eda.ipynb     # Week 1 — Fraud EDA
│   ├── 02_fraud_data_audit_eda_executed.ipynb
│   ├── 03_credit_features_validation.ipynb  # Week 2 — Credit feature validation
│   ├── 04_fraud_features_validation.ipynb   # Week 2 — Fraud feature validation
│   └── 05_credit_modeling.ipynb             # Week 3 — Credit modeling, calibration & SHAP
├── reports/
│   ├── week3/
│   │   └── week3_credit_modeling_report.md  # Week 3 — evaluation, policy, SHAP & fairness
│   ├── Week3_Progress_Report_Arpit_Badlas.docx
│   ├── data_quality_report.pdf
│   ├── data_dictionary.md
│   ├── feature_dictionary.csv            # Week 2 — full feature catalogue
│   ├── leakage_risk_log.csv              # Week 2 — per-column leakage decisions
│   ├── validation_design_note.md         # Week 2 — split design & limitations
│   ├── week1_problem_statement.md
│   └── week1_problem_statement.pdf
├── sql/
│   ├── credit_eda_queries.sql
│   └── fraud_eda_queries.sql
├── src/
│   ├── __init__.py
│   ├── config.py                         # Week 2 — central constants & seeds
│   ├── credit_scoring.py                 # Week 3 — WoE, scorecard points, policy & fairness
│   ├── features.py                       # Week 2 — stateless feature functions
│   ├── pipeline.py                       # Week 2 — sklearn preprocessing pipelines
│   ├── splits.py                         # Week 2 — train/val/test split helpers
│   └── data_checks.py                    # Week 1 — data audit script
├── tests/
│   ├── __init__.py
│   ├── test_credit_scoring.py            # Week 3 — WoE, points & model bundle tests
│   └── test_no_future_peeking.py         # Week 2 — leakage regression test
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Week 2 Deliverables

| # | Deliverable | File |
|---|---|---|
| 1 | Credit feature engineering | `src/features.py` → `credit_features()` |
| 2 | Fraud transaction features | `src/features.py` → `transaction_features()` |
| 3 | Fraud history features (no-future-peeking) | `src/features.py` → `history_features()` |
| 4 | Preprocessing pipelines | `src/pipeline.py` → `build_credit_pipeline()`, `build_fraud_pipeline()` |
| 5 | Train / val / test split helpers | `src/splits.py` → `credit_split()`, `fraud_split()`, `forward_folds()` |
| 6 | Central config & reproducibility seed | `src/config.py` |
| 7 | Feature dictionary (all 30+ features) | `reports/feature_dictionary.csv` |
| 8 | Leakage risk log (all columns reviewed) | `reports/leakage_risk_log.csv` |
| 9 | Validation design note | `reports/validation_design_note.md` |
| 10 | Credit feature validation notebook | `notebooks/03_credit_features_validation.ipynb` |
| 11 | Fraud feature validation notebook | `notebooks/04_fraud_features_validation.ipynb` |
| 12 | No-future-peeking regression test | `tests/test_no_future_peeking.py` |

---

## Feature Engineering Summary

### Credit Risk (`src/features.py` → `credit_features()`)

| Feature | Source | Notes |
|---|---|---|
| `income_missing` | `MonthlyIncome` | Binary flag; created before imputation |
| `dependents_missing` | `NumberOfDependents` | Binary flag |
| `log_income` | `MonthlyIncome` | `log1p` to compress right skew |
| `income_per_person` | `MonthlyIncome`, `NumberOfDependents` | Income / (dependents + 1) |
| `utilization` | `RevolvingUtilizationOfUnsecuredLines` | Capped in pipeline at 99th pct |
| `util_over_1` | `RevolvingUtilizationOfUnsecuredLines` | 1 when over-limit |
| `debt_ratio` | `DebtRatio` | Capped in pipeline |
| `debt_amount_est` | `DebtRatio × MonthlyIncome` | NaN when income missing (intentional) |
| `past_due_code_flag` | Past-due columns | 1 if any value ≥ 90 (special code) |
| `total_past_due` | Past-due columns | Sum after zeroing special codes |
| `any_90_late` | `NumberOfTimes90DaysLate` | Binary severe delinquency flag |
| `open_lines` | `NumberOfOpenCreditLinesAndLoans` | Raw count |
| `real_estate_share` | Real estate / open lines | Secured-credit proportion |

> `age` is **intentionally excluded** — held back for a Week 3 fairness audit.

### Fraud Detection (`src/features.py` → `transaction_features()` + `history_features()`)

**Transaction features** (fields known before authorisation):

| Feature | Logic |
|---|---|
| `log_amount` | `log1p(amount)` |
| `drains_account` | 1 if `amount >= oldbalanceOrg > 0` |
| `amount_to_balance` | `amount / oldbalanceOrg` (NaN when balance = 0) |
| `dest_balance_zero` | 1 if `oldbalanceDest == 0` |
| `dest_is_merchant` | 1 if `nameDest` starts with `'M'` |

**History features** (computed with *strictly earlier steps* only — no future peeking):

| Prefix | Features generated | Key |
|---|---|---|
| `orig_` | `prev_count`, `prev_amount_mean`, `steps_since_prev`, `recent_count`, `recent_amount` | `nameOrig` |
| `dest_` | same 5 features | `nameDest` |

**Excluded fields with reason:**

| Field | Reason |
|---|---|
| `newbalanceOrig`, `newbalanceDest` | Post-transaction — not available before authorisation |
| `isFlaggedFraud` | Encodes a near-direct signal; excluded from baseline |
| `step` (raw) | Simulation index — using it as a predictor allows period memorisation |
| `nameOrig`, `nameDest` | High-cardinality identifiers — used as grouping keys only |

---

## Validation Design

### Credit Risk — Stratified 60 / 20 / 20 Split

```
Train  60 %  ≈ 90,000 rows   stratify=y  random_state=42
Val    20 %  ≈ 30,000 rows   stratify=y
Test   20 %  ≈ 30,000 rows   stratify=y  (sealed until Week 5/6)
```

Stratification preserves the ~6.68 % positive rate in every part.  
⚠ **Limitation:** `cs-training.csv` has no event date — this split cannot measure time stability or concept drift.

### Fraud Detection — Time-Ordered Split with Gap

```
Train   step ≤ c1              ≈ 60 % of transactions
 GAP    c1 < step ≤ c1 + 24   excluded (simulates label delay)
Val     c1+24 < step ≤ c2     ≈ 18 %
 GAP    c2 < step ≤ c2 + 24   excluded
Test    step > c2 + 24         ≈ 18 %  (sealed until Week 5/6)
```

Cut-points `c1` and `c2` are the 60th and 80th percentiles of the `step` distribution.  
Gap of **24 steps** simulates chargeback label delay.  
⚠ **Limitation:** `step` is a simulation index, not a real clock; gap size is an assumption.

Full design rationale and limitations: [`reports/validation_design_note.md`](reports/validation_design_note.md)

---

## Preprocessing Pipelines (`src/pipeline.py`)

### Fit Rule — the Golden Rule
Every transformer that learns a statistic (quantile, median, category list) is **fitted on training rows only**.  
`.fit_transform(X_train)` once → `.transform(X_val)` → `.transform(X_test)`.  
The test set is never inspected until Week 5/6.

### Credit Pipeline (`build_credit_pipeline()`)

| Step | Transformer | Detail |
|---|---|---|
| 1 | `Capper` | Clips each column at its 99th-percentile training quantile |
| 2 | `SimpleImputer` | Fills remaining NaNs with training median |
| 3 | `StandardScaler` | Optional (disable for tree-based models) |

### Fraud Pipeline (`build_fraud_pipeline()`)

| Branch | Transformer | Detail |
|---|---|---|
| Numeric | `SimpleImputer(add_indicator=True)` | NaN in history features → explicit "no history" indicator |
| Categorical (`type`) | `OneHotEncoder(handle_unknown='ignore')` | Unknown types at scoring time do not crash the pipeline |

---

## No-Future-Peeking Test (`tests/test_no_future_peeking.py`)

Verifies that `history_features()` never reads from future steps.

**How it works:** amounts on rows where `step > cut` are multiplied by 1000. For rows in the *safe zone* (`step ≤ cut − W`), the entire history window falls strictly before the altered zone, so their computed features must be bit-for-bit identical before and after the alteration.

```bash
pytest tests/test_no_future_peeking.py -v
```

This test must pass before any model is fitted.

---

## Setup

### Windows (PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Notebooks

```bash
jupyter lab
```

| Notebook | Description | Prerequisite |
|---|---|---|
| `notebooks/03_credit_features_validation.ipynb` | Credit features, pipeline, split validation | `cs-training.csv` in `data/raw/` |
| `notebooks/04_fraud_features_validation.ipynb` | Fraud features, history validation, split stats | `Banking_Finance_dataset.csv` in `data/raw/` |
| `notebooks/05_credit_modeling.ipynb` | Week 3 credit modeling, calibration, policy, SHAP & fairness | `cs-training.csv` in `data/raw/` |

---

## Week 3 — Credit Risk Modeling Summary

| Deliverable | File |
|---|---|
| Reusable WoE, scorecard points, policy & fairness helpers | `src/credit_scoring.py` |
| End-to-end credit modeling notebook (executed) | `notebooks/05_credit_modeling.ipynb` |
| Frozen XGBoost + Platt sigmoid calibrator bundle | `models/credit_model.joblib` |
| Full evaluation, policy, SHAP, fairness & exercises report | `reports/week3/week3_credit_modeling_report.md` |
| Weekly progress report | `reports/Week3_Progress_Report_Arpit_Badlas.docx` |
| Unit & model-bundle tests | `tests/test_credit_scoring.py` |

- **Models compared on `X_sel` (10,000 rows):** Dummy (`0.5000` AUC), Logistic Regression (`0.8540` AUC), WoE Scorecard (`0.8283` AUC), Random Forest (`0.8651` AUC), **XGBoost (`0.8655` AUC — selected champion)**
- **Calibration (`X_cal` → `X_pol`):** Platt sigmoid (`0.04911` Brier) selected over raw (`0.04912`) and isotonic (`0.04915`)
- **Policy (`X_pol`, `EAD=100,000`, `LGD=0.45`, max 5% event rate):** `threshold = 0.40` (`96.63%` approval, `4.97%` approved event rate)
- **Frozen `X_test` (30,000 rows, evaluated once):** ROC-AUC `0.8635`, Gini `0.7270`, KS `0.5759`, PR-AUC `0.3881`, AP `0.3884`, Brier `0.0494`

```bash
pytest tests/ -v
```

---

## Data Handling Policy

- Raw dataset files are listed in `.gitignore` and must **never** be committed.
- The SQLite database (`data/processed/bfsi_analysis.db`) is also gitignored.
- No real customer data is used. The PaySim dataset is synthetic.
- No credentials or API keys are stored in notebooks or source files.
- The two datasets (credit and fraud) are analysed independently and are never joined.
- For Credit Risk, `X_test` was kept locked during development and evaluated once after freezing the model, calibrator, and cutoff; for Fraud Detection, the test set remains sealed until Week 5/6.
