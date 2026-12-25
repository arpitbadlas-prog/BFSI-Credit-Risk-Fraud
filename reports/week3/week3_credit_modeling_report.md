# Week 3 Credit Risk Modeling Report
**Project:** BFSI — Real-Time Credit Risk Scoring & Fraud Detection System  
**Candidate:** Arpit Badlas  
**Week:** 3 of 6 — Credit Risk Modeling, Calibration, Policy & Explainability  
**Dataset:** Give Me Some Credit (`cs-training.csv`, 150,000 rows, 6.68% positive rate)

> **Disclaimer:** Educational internship simulation only. Not approved for real lending, underwriting, or compliance decisions. All EAD and LGD figures are hypothetical assumptions.

---

## 1. Target & Decision-Time Definition

`SeriousDlqin2yrs` is a binary indicator equal to 1 if a borrower experienced serious delinquency (90+ days past due or worse) within two years of the snapshot, and 0 otherwise. It serves as a proxy for default rather than a confirmed financial loss or an actual lending decision.

Three key fields are unavailable in `cs-training.csv`:
1. **Event dates / timestamps** — cannot verify temporal ordering of past-due counts or test out-of-time stability / concept drift.
2. **Customer identifier** — cannot guarantee that the same borrower does not appear in multiple rows.
3. **Loan amount, EAD, LGD, interest rate, recovery data, and rejected applications** — cannot compute real lending profitability or reject inference.

`Unnamed: 0` (row-index artefact) and `age` (sensitive demographic attribute) are excluded from the feature matrix `X`. `age` is retained in `raw` strictly for post-hoc fairness auditing.

---

## 2. Validation Split & Data Hygiene

Reproducing the Week 2 `SEED = 42` stratified split:

| Partition | Rows | Events (`y=1`) | Event Rate | Purpose |
|---|---:|---:|---:|---|
| `train` | 90,000 | 6,016 | 6.68% | Model fitting & CV tuning |
| `sel` | 10,000 | 668 | 6.68% | Candidate comparison & champion selection |
| `cal` | 10,000 | 669 | 6.69% | Fit Platt sigmoid & isotonic calibrators |
| `pol` | 10,000 | 668 | 6.68% | Select calibrator, cutoff, SHAP & fairness |
| `test` (locked) | 30,000 | 2,005 | 6.68% | Single frozen hold-out evaluation |

All `Capper(q=0.99)`, median `SimpleImputer`, `StandardScaler`, and `WOE` bin edges/maps are fitted on `X_train` (or inside each CV training fold) only.

---

## 3. Model Comparison & Champion Selection (`X_sel`)

Predeclared selection rule: highest `roc_auc` among non-dummy models on `X_sel` (tie-break order: `logistic`, `woe`, `forest`, `boosted`).

| Model | ROC-AUC | Gini | KS | PR-AUC | AP | Brier | Log Loss | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dummy (`prior`) | 0.5000 | 0.0000 | 0.0000 | 0.5334 | 0.0668 | 0.0623 | 0.2453 | No ranking skill |
| Logistic Regression (`C=0.01`) | 0.8540 | 0.7079 | 0.5560 | 0.3777 | 0.3786 | 0.0505 | 0.1847 | Scaled linear baseline |
| WoE Scorecard | 0.8283 | 0.6565 | 0.5455 | 0.3040 | 0.3049 | 0.0526 | 0.1927 | Additive quantile-binned points |
| Random Forest (`depth=12, leaf=30`) | 0.8651 | 0.7302 | 0.5796 | 0.3864 | 0.3873 | 0.0496 | 0.1791 | Bagged trees (`max_samples=0.6`) |
| **XGBoost (`lr=0.03, depth=5, n=150`)** | **0.8655** | **0.7311** | **0.5777** | **0.3943** | **0.3950** | **0.0495** | **0.1787** | **Selected champion** |

### Top 3 Logistic Regression Coefficients (by `|coef|`)
1. **`utilization`** (`coef = +0.6599`, OR/SD = `1.9346`): Capped at 99th percentile and standardized; higher unsecured utilization strongly increases predicted risk. Limitation: extreme values > 1.0 are clipped, and utilization may spike near delinquency.
2. **`total_past_due`** (`coef = +0.4779`, OR/SD = `1.6127`): Sum of 30–59, 60–89, and 90+ past-due counts after zeroing special codes (96/98). Limitation: assumes past-due counts precede the 2-year outcome window (unproven without dates).
3. **`income_per_person`** (`coef = -0.1884`, OR/SD = `0.8283`): `MonthlyIncome / (dependents + 1)`, imputed with training median when missing. Limitation: 19.77% of training rows have missing income, so median imputation compresses variance.

### WoE & IV Summary (`utilization`)
`utilization` (IV = `1.0536`) and `total_past_due` (IV = `1.0008`) show very strong univariate separation (> 0.50), driven by sharp risk concentration in the top utilization quantile (`(0.6986, inf]` has 19.85% event rate and WoE `-1.2402` vs 1.94% and `+1.2834` in the lowest bin).

---

## 4. Calibration & Reliability (`X_cal` → `X_pol`)

Fitted on `X_cal` (10,000 rows, 669 events) and compared on `X_pol` (10,000 rows, 668 events):

| Calibration Method | Policy Brier Score | Notes |
|---|---:|---|
| Raw XGBoost | 0.04912 | Already well-calibrated |
| **Sigmoid (Platt)** | **0.04911** | Slope `1.0107`, intercept `0.0361` — **selected** |
| Isotonic | 0.04915 | Slightly worse on `X_pol` (stepwise variance) |

---

## 5. Cut-off Policy, Risk Bands & Expected Loss (`X_pol`)

Assumptions: **EAD = 100,000**, **LGD = 0.45**, **Max Approved Event Rate = 5.0%**, approval rule `PD < threshold`.

- **Selected threshold:** `0.40` (highest approval rate meeting `<= 5.0%` event rate on `X_pol`)
- **Policy outcome (`X_pol`):** 9,663 approved (`96.63%`), approved event rate `4.97%`, `149` good applicants flagged, `480` events approved, hypothetical total EL = `22,140,547` (`2,291.3` per approved).
- **LGD Sensitivity (`X_pol`, `t = 0.40`):**
  - `LGD = 0.30`: Total EL = `14,760,364` (`1,527.5` per approved)
  - `LGD = 0.45`: Total EL = `22,140,547` (`2,291.3` per approved)
  - `LGD = 0.60`: Total EL = `29,520,729` (`3,055.0` per approved)

---

## 6. SHAP Explanations & Reason Codes (`X_pol`)

Permutation SHAP was computed on the top-30 highest-risk applicants in `X_pol` using a 100-row `X_train` background (`atol=1e-5` additivity check passed).

| Applicant | Raw PD | Calibrated PD | Top 3 Positive Drivers (Plain-Language Reason) |
|---|---:|---:|---|
| `#0` (idx `19143`) | 0.7962 | 0.8042 | 1. `total_past_due = 9` (+0.3541): Elevated recorded past-due history increased the model estimate.<br>2. `utilization = 1.1914` (+0.2056): Over-limit revolving utilization contributed to a higher score.<br>3. `any_90_late = 1` (+0.0677): Presence of 90+ days late history increased predicted risk. |
| `#1` (idx `92622`) | 0.7930 | 0.8011 | 1. `total_past_due = 6` (+0.3414): Recorded past-due counts increased the model estimate.<br>2. `utilization = 1.2473` (+0.1787): High over-limit unsecured utilization increased predicted risk.<br>3. `any_90_late = 1` (+0.0989): Recorded 90+ days late flag increased the score. |
| `#2` (idx `37975`) | 0.7773 | 0.7857 | 1. `total_past_due = 7` (+0.3239): Recorded past-due counts increased the model estimate.<br>2. `debt_amount_est = 11,405.58` (+0.0954): Higher estimated monthly debt burden increased risk.<br>3. `utilization = 0.9999` (+0.0873): Near-full revolving utilization increased the score. |

*Scope note:* These SHAP plots reflect the top-30 high-risk `X_pol` sample, not global population importance, and describe model associations rather than causal effects.

---

## 7. Final Hold-Out Evaluation (`X_test`, 30,000 rows, evaluated once)

- **Calibrated XGBoost Metrics:** ROC-AUC `0.8635` | Gini `0.7270` | KS `0.5759` | PR-AUC `0.3881` | AP `0.3884` | Brier `0.0494` | Log Loss `0.1788`
- **Confusion Matrix (`t = 0.40`):** `TN = 27,521`, `FP = 474`, `FN = 1,459`, `TP = 546`
- **Policy (`EAD=100,000, LGD=0.45`):** `28,980` approved (`96.60%`), observed approved event rate `5.03%` (0.03 pp above the 5.0% development target due to finite-sample variance), hypothetical total EL `66,338,322` (`2,289.1` per approved).
- **Risk Bands (`X_test`):**
  - `low` (`<5%`): `20,637` rows | expected `1.82%` | observed `1.63%`
  - `medium` (`5–15%`): `5,818` rows | expected `8.23%` | observed `8.18%`
  - `high` (`>=15%`): `3,545` rows | expected `32.91%` | observed `33.65%`

### Fairness Audit by Age Band (`X_test`)

| Age Band | N | Events | Non-Events | Approval Rate | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| `[-inf, 30.0)` | 1,738 | 227 | 1,511 | 94.19% | 3.24% | 77.09% |
| `[30.0, 45.0)` | 7,820 | 772 | 7,048 | 94.63% | 2.54% | 68.78% |
| `[45.0, 60.0)` | 10,747 | 725 | 10,022 | 96.53% | 1.79% | 73.24% |
| `[60.0, inf)` | 9,695 | 281 | 9,414 | 98.70% | 0.71% | 79.00% |

**Fairness & Limitations Note:** Even with `age` excluded from training, approval rates rise monotonically with age (`94.19%` under 30 vs `98.70%` at 60+), and younger borrowers have higher FPR (`3.24%` vs `0.71%`), reflecting correlated financial features (income, utilization, credit lines). Other protected attributes are unavailable, and the `<30` group has smaller event support (`227` events). These diagnostics do not prove or disprove unlawful discrimination.

---

## 8. Model Card Summary

- **Intended Use:** Educational delinquency ranking and policy simulation only; not for live lending.
- **Dataset & Validation:** `cs-training.csv` (150k rows), proxy target `SeriousDlqin2yrs`, no timestamps, stratified 60/20/20 split with validation subdivided into `sel`/`cal`/`pol` (10k each) and `test` (30k) locked until final evaluation.
- **Artifact:** `models/credit_model.joblib` (frozen XGBoost pipeline + Platt sigmoid calibrator + `threshold=0.40` + 13-feature schema + `SEED=42`).

---

## 9. Practical Exercises & Candidate Reflection

1. **Logistic Score:** For `z = -1.5`, `PD = 1/(1+exp(1.5)) = 18.24%`; for `z = 0`, `PD = 50.00%`; for `z = 1`, `PD = 73.11%`. `exp(0.7) ≈ 2.01` means odds multiply by 2.01, not probability. A 50% probability does not mandate a 0.50 cutoff because false negatives (defaults) are far costlier than false positives, so business cutoffs depend on loss tolerance (here `0.40` for a 5% event-rate cap).
2. **WoE / IV Exercise:** Good shares `0.80 / 0.20`, bad shares `0.40 / 0.60`; `WoE_1 = ln(0.8/0.4) = 0.6931`, `WoE_2 = ln(0.2/0.6) = -1.0986`; `IV = (0.8-0.4)*0.6931 + (0.2-0.6)*(-1.0986) = 0.7167`.
3. **Scorecard Points:** At `PD = 10%`, good:bad odds = `9:1`. With `S0 = 600`, `O0 = 50`, `PDO = 20` (`factor = 28.854`), `score = 600 + 28.854 * ln(9/50) = 550.52`. Doubling good:bad odds adds exactly `PDO = +20` points (`570.52`).
4. **Forest vs Boosting:** Random Forest trains independent trees on bootstrap samples (reducing variance), while XGBoost trains sequential trees on logistic loss gradients/residuals (reducing bias). In our run, Deep RF overfit (`train AUC 0.9427` vs `sel AUC 0.8568`), whereas tuned RF (`0.8651`) and XGBoost (`0.8655`) generalized well.
5. **Metric Audit (Guide p.14 matrix):** `Specificity = 850/920 = 92.39%`, `FNR = 30/80 = 37.50%`, `Accuracy = 900/1000 = 90.00%`. With 6.68% delinquency prevalence, predicting all 0s already gives 93.32% accuracy while catching zero defaults.
6. **Calibration:** If a 0.20 predicted bin has a 0.10 observed rate, the model systematically overpredicts risk in that range and would overstate expected loss without recalibration.
7. **Loss Policy:** On the page 18 example (`sum PD = 0.30`), `EL = 9,000` at `LGD = 30%` and `18,000` at `LGD = 60%`. In our `X_pol` data at `t = 0.40`, `EL = 14.76M` (`LGD=30%`) vs `29.52M` (`LGD=60%`). Risk bands stratify portfolios into tiers, whereas a binary cutoff makes an approve/flag action.
8. **Candidate One-Page Reflection:**
   - **Strongest Evidence:** Frozen XGBoost + Platt sigmoid calibration achieved `0.8635` ROC-AUC and `0.0494` Brier on the untouched 30,000-row `X_test`, closely matching `X_sel` (`0.8655` AUC) and `X_pol` (`0.04911` Brier), with test risk bands aligning tightly (`1.63%`, `8.18%`, `33.65%`).
   - **Largest Limitation:** `cs-training.csv` lacks event timestamps, loan amounts, and recovery/LGD data, so we cannot measure temporal concept drift or true financial profit, and the `5.0%` policy target on `X_pol` (`4.97%`) drifted slightly to `5.03%` on `X_test`.
   - **Next Experiment:** Test monotonic constraints on `total_past_due` and `utilization` in XGBoost on development data, and evaluate reject-inference sensitivity / finer threshold grid around `0.35–0.40` to keep `X_test` approved event rate strictly below `5.0%`.
