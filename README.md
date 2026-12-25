# BFSI — Credit Risk Modeling (Week 3)

**Programme:** Professional Program in Data Science, ML, AI & GenAI  
**Week:** 3 of 6 — Credit Risk Modeling, Scorecards, Calibration & Explainability

---

## Project Overview

This repository contains the **Week 3 Credit Risk Modeling** deliverables on the **Give Me Some Credit** dataset (`cs-training.csv`, 150,000 borrowers, 6.68% serious delinquency rate).

Building on the train-only preprocessing pipeline and stratified split, Week 3 covers:
- Training and tuning **Dummy (`prior`)**, **Logistic Regression**, **Weight-of-Evidence (WoE) Scorecard**, **Random Forest**, and **XGBoost**.
- Comparing models on a disjoint selection split (`X_sel`) using ROC-AUC, Gini, KS, PR-AUC, Average Precision, Brier score, and log loss.
- Fitting and comparing **Platt sigmoid** and **isotonic** calibration (`X_cal` → `X_pol`).
- Simulating an approval cutoff (`PD < 0.40`) under hypothetical `EAD = 100,000` and `LGD = 0.45` (with LGD sensitivity at `0.30` and `0.60`) and stratifying risk bands.
- Generating **permutation SHAP** explanations, plain-language reason codes, and an **age-band fairness audit** (`age` excluded from training).
- Freezing all choices and evaluating once on the locked 30,000-row `X_test` partition.

---

## Week 3 Deliverables

| # | Deliverable | File |
|---|---|---|
| 1 | Reusable WoE, scorecard points, policy & fairness module | `src/credit_scoring.py` |
| 2 | Executed Week 3 credit modeling notebook | `notebooks/05_credit_modeling.ipynb` |
| 3 | Frozen XGBoost + Platt sigmoid model bundle | `models/credit_model.joblib` |
| 4 | Evaluation, policy, SHAP, fairness & exercises report | `reports/week3/week3_credit_modeling_report.md` |
| 5 | Weekly progress report | `reports/Week3_Progress_Report_Arpit_Badlas.docx` |
| 6 | Unit & model-bundle tests | `tests/test_credit_scoring.py` |

---

## Repository Structure

```
bfsi-week1/
├── data/
│   ├── raw/                                 # local only — not committed
│   └── processed/
├── models/
│   └── credit_model.joblib                  # frozen Week 3 model + calibrator + cutoff
├── notebooks/
│   └── 05_credit_modeling.ipynb             # Week 3 end-to-end credit modeling notebook
├── reports/
│   ├── week3/
│   │   └── week3_credit_modeling_report.md  # full Week 3 report & exercises
│   └── Week3_Progress_Report_Arpit_Badlas.docx
├── src/
│   ├── config.py                            # SEED = 42 & paths
│   ├── credit_scoring.py                    # WOE, to_points, metrics, policy & fairness
│   ├── features.py                          # 13 decision-time credit features
│   ├── pipeline.py                          # Capper(0.99) -> median imputer -> scaler
│   └── splits.py                            # stratified split helper
├── tests/
│   ├── test_credit_scoring.py               # Week 3 unit & bundle tests
│   └── test_no_future_peeking.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Validation Design

| Partition | Rows | Events (`y=1`) | Rate | Purpose |
|---|---:|---:|---:|---|
| `train` | 90,000 | 6,016 | 6.68% | Model training & CV hyperparameter tuning |
| `sel` | 10,000 | 668 | 6.68% | Model comparison & champion selection |
| `cal` | 10,000 | 669 | 6.69% | Fit Platt sigmoid & isotonic calibrators |
| `pol` | 10,000 | 668 | 6.68% | Select calibrator, cutoff, SHAP & fairness audit |
| `test` (locked) | 30,000 | 2,005 | 6.68% | Single frozen hold-out evaluation |

> **Limitations:** `cs-training.csv` has no event timestamps, customer ID, loan amount, recovery/LGD data, or rejected applications; therefore time stability, concept drift, and real lending profitability cannot be measured.

---

## Model Comparison & Hold-Out Results

### Selection (`X_sel`, 10,000 rows)

| Model | ROC-AUC | Gini | KS | PR-AUC | AP | Brier | Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`prior`) | 0.5000 | 0.0000 | 0.0000 | 0.5334 | 0.0668 | 0.0623 | 0.2453 |
| Logistic Regression (`C=0.01`) | 0.8540 | 0.7079 | 0.5560 | 0.3777 | 0.3786 | 0.0505 | 0.1847 |
| WoE Scorecard | 0.8283 | 0.6565 | 0.5455 | 0.3040 | 0.3049 | 0.0526 | 0.1927 |
| Random Forest (`depth=12, leaf=30`) | 0.8651 | 0.7302 | 0.5796 | 0.3864 | 0.3873 | 0.0496 | 0.1791 |
| **XGBoost (`lr=0.03, depth=5, n=150`)** | **0.8655** | **0.7311** | **0.5777** | **0.3943** | **0.3950** | **0.0495** | **0.1787** |

### Calibration, Policy & Locked `X_test` Summary

- **Calibration (`X_cal` → `X_pol`):** Platt sigmoid (`0.04911` Brier) selected over raw (`0.04912`) and isotonic (`0.04915`).
- **Policy (`X_pol`, `EAD=100,000`, `LGD=0.45`, max 5% event rate):** `threshold = 0.40` (`96.63%` approval, `4.97%` approved event rate).
- **Locked `X_test` (30,000 rows, evaluated once):** ROC-AUC `0.8635`, Gini `0.7270`, KS `0.5759`, PR-AUC `0.3881`, AP `0.3884`, Brier `0.0494`, Log Loss `0.1788`, approval `96.60%` (`5.03%` approved event rate).

---

## Setup & Verification

```powershell
# Run notebook
jupyter lab notebooks/05_credit_modeling.ipynb

# Run tests
pytest tests/ -v
```

---

## Data Handling Policy

- Raw datasets (`data/raw/`) and `.csv` files are excluded via `.gitignore` and never committed.
- No credentials or API keys are stored in notebooks or source files.
- Educational internship simulation only; not approved for real lending or compliance decisions.
