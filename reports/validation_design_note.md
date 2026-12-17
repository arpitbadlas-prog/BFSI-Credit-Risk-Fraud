# Validation Design Note — Week 2
**Project:** BFSI 6-Week Internship | Credit Risk Scoring & Fraud Detection  
**Author:** Candidate  
**Week:** 2 — Feature Engineering, Leakage Control & Validation Design  

---

## 1. Purpose

This note records exactly how each dataset is split for training, validation
and testing, why the design was chosen, what guarantees it provides, and—
critically—what it *cannot* show.  A reviewer should be able to reproduce
every split from the information below and trust that no test-row information
reached training.

---

## 2. Dataset A — Give Me Some Credit (Credit Risk)

### 2.1 Split method: stratified random split

| Part       | Size (%) | Approximate rows | Positives (target = 1) |
|------------|----------|-----------------|------------------------|
| Train      | 60       | 90 000          | ~6.0 k                 |
| Validation | 20       | 30 000          | ~2.0 k                 |
| Test       | 20       | 30 000          | ~2.0 k                 |

**How it is done:**  
Two `sklearn.model_selection.train_test_split` calls with `stratify=y` and
`random_state=SEED` (= 42).  First call holds out the 20 % test set; the
second call splits the remaining 80 % into 60 % train / 20 % validation
(`test_size=0.25` of 80 % = 20 % overall).

**Why stratified?**  
The positive rate is approximately 6.68 %.  An unstratified split could leave
the validation or test set with too few positives to give a stable AUC
estimate.  Stratification preserves the class balance in every part.

**Seed:** `SEED = 42` — set once in `src/config.py` and imported everywhere.

### 2.2 Gap

Not possible.  There are no dates or timestamps in cs-training.csv.

### 2.3 Grouping

No verified customer identifier exists in this file.  It is not possible to
check whether the same customer appears in both train and test.

### 2.4 Positives per part

Values printed at runtime by `credit_split()` in `src/splits.py`.  Confirm
the positive rate matches 6.68 ± 0.5 % in every part.

### 2.5 ⚠ What this design CANNOT show

| Limitation | Reason |
|------------|--------|
| **Time stability** | The file has no event date.  Splitting on row order or on `Unnamed: 0` would *look* time-aware but would measure nothing about time. |
| **Concept drift** | No before/after comparison is possible without a date column. |
| **Individual customer consistency** | No customer identifier means one borrower could appear in both train and test. |
| **Out-of-time performance** | Requires a held-out period.  Not available here. |

**These limitations must be stated whenever a model AUC or Gini is reported.**

### 2.6 How preprocessing is fitted

The `Capper` and `SimpleImputer` in `src/pipeline.py` are fitted on
`X_train` only, then applied with `.transform()` to `X_val` and `X_test`.
`X_test` is set aside and never inspected until the final evaluation in
Week 5/6.

---

## 3. Dataset B — PaySim (Fraud Detection)

### 3.1 Split method: time-ordered split on `step`

| Part       | Step range              | Approximate share | Fraud cases |
|------------|-------------------------|-------------------|-------------|
| Train      | step ≤ c1               | ~60 %             | (see output)|
| (gap)      | c1 < step ≤ c1 + 24     | excluded          | —           |
| Validation | c1+24 < step ≤ c2       | ~18 %             | (see output)|
| (gap)      | c2 < step ≤ c2 + 24     | excluded          | —           |
| Test       | step > c2 + 24          | ~18 %             | (see output)|

Cut-points `c1` and `c2` are the 60th and 80th percentiles of the `step`
distribution, computed on the full sorted dataset.  Actual step values and
fraud counts are printed by `fraud_split()` and must be reported here after
running the notebook.

### 3.2 Why time-ordered, not random?

PaySim records are labelled with a simulation step that acts as a time
index.  A randomly shuffled split would let the model see later transactions
during training — this is temporal data leakage.  The model must be evaluated
only on events that come after its training window.

### 3.3 Gap design and justification

**Gap size: G = 24 steps** (configurable via `FRAUD_GAP` in `src/config.py`).

**Rationale:** In live fraud systems, chargeback labels typically arrive
hours to days after the transaction.  A 24-step gap simulates this delay
so that training rows near the cut-point do not carry labels that a live
system would not yet have received.  This is an assumption — 24 is a
design choice, not a measured value.  It is stated here and in the code so
that it can be revisited if the mentor supplies real label-delay data.

### 3.4 Grouping — repeated origin accounts

`nameOrig` account codes may appear in multiple steps.  The `fraud_split()`
function reports the number of origin accounts seen more than once.  If a
large share of accounts spans the train/test boundary:
- History features built from `nameOrig` will carry cross-boundary
  information through the account's accumulated statistics.
- This is acceptable because history features are built using **strictly
  earlier steps only** (see Section 4 below).  The window does not cross
  into validation or test when computing training-row features.

Forward-chaining folds (`forward_folds()` in `src/splits.py`) are used for
hyper-parameter tuning **inside the training partition only**.  Standard
k-fold shuffled cross-validation is not used on this data.

### 3.5 Positives per part

Report fraud count and fraud rate for every part after running
`04_fraud_features_validation.ipynb`.  If any part has fewer than ~200
fraud cases, precision-recall results will be unstable and should be
reported with confidence intervals or described as indicative only.

### 3.6 ⚠ What this design CANNOT show

| Limitation | Reason |
|------------|--------|
| **Real-world timing** | `step` is a simulation index, not a clock.  Results cannot be mapped to hours, days or seasons. |
| **True label delay** | The gap of 24 steps is assumed, not measured from real chargeback data. |
| **Account persistence** | The same `nameOrig` can appear in both train and test.  History features handle this correctly (earlier steps only), but the account itself is not strictly out-of-sample. |
| **Distribution shift** | PaySim is synthetic.  Fraud patterns in the simulation may not match real payment data. |

---

## 4. History features and no-future-peeking guarantee

History features (`orig_prev_count`, `orig_steps_since_prev`, etc.) are
built by `history_features()` in `src/features.py` using **steps strictly
before the current row's step**.  Rows within the same step have no
guaranteed order, so they are excluded.

A formal test (`test_no_future_peeking.py`) verifies this guarantee:  
it alters amounts on future rows only and checks that the features for
earlier rows are unchanged.  This test must pass before any model is fitted.

---

## 5. Preprocessing fit rule

| Transformer | Fitted on | Applied to |
|-------------|-----------|------------|
| `Capper` (99th-percentile cap) | `X_train` only | `X_train`, `X_val`, `X_test` |
| `SimpleImputer` (median) | `X_train` only | `X_train`, `X_val`, `X_test` |
| `StandardScaler` | `X_train` only | `X_train`, `X_val`, `X_test` |
| `OneHotEncoder` (type column) | Training rows only | All rows |

**Rule:** `.fit_transform(X_train)` is called once.  `.transform()` is used
for validation and test.  The test set is not opened until Week 5/6.

---

## 6. What comes next (Week 3)

Week 3 builds models using these features and this pipeline.  No model
tuning should begin before this validation design and the leakage log have
been reviewed by the mentor.
