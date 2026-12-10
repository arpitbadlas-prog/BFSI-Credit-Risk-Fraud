# Data Dictionary — Week 1

## Dataset B: PaySim Mobile-Money Transactions
**File:** Banking & Finance dataset.csv  
**Rows:** 6,362,620  **Columns:** 11  **Target:** `isFraud`

| # | Field Name        | Data Type | Role           | Description                                                                                      | Missing | Notes / Concerns                                                                                   |
|---|-------------------|-----------|----------------|--------------------------------------------------------------------------------------------------|---------|----------------------------------------------------------------------------------------------------|
| 1 | step              | int64     | Feature        | Simulation time-step index (1 to 743). Each unit represents one hour of simulation time.         | 0       | Not a real clock time. Use as a time-index only. Do not describe as hour-of-day.                   |
| 2 | type              | object    | Feature        | Transaction type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER.                                   | 0       | Categorical. Fraud is concentrated only in CASH_OUT and TRANSFER types.                            |
| 3 | amount            | float64   | Feature        | Transaction amount in local currency.                                                            | 0       | Right-skewed; fraudulent transactions have a much higher average (~1.47 M vs ~0.18 M for genuine). |
| 4 | nameOrig          | object    | Identifier     | Originating account identifier (e.g., C1231006815).                                              | 0       | Not a numeric measure. Do not use as a numeric predictor. High cardinality.                        |
| 5 | oldbalanceOrg     | float64   | Feature        | Originating account balance before the transaction.                                              | 0       | Balance fields may expose simulation-specific patterns; document decision-time availability.       |
| 6 | newbalanceOrig    | float64   | Feature        | Originating account balance after the transaction.                                               | 0       | Same caution as above. Zero values may indicate account drain.                                     |
| 7 | nameDest          | object    | Identifier     | Destination account identifier (e.g., M1979787155 or C553264065).                                | 0       | Not a numeric measure. Do not use as a numeric predictor. High cardinality.                        |
| 8 | oldbalanceDest    | float64   | Feature        | Destination account balance before the transaction.                                              | 0       | Zero for merchant accounts (M prefix) by design. Requires careful interpretation.                  |
| 9 | newbalanceDest    | float64   | Feature        | Destination account balance after the transaction.                                               | 0       | Same as above.                                                                                     |
| 10| isFraud           | int64     | **Target**     | 1 = simulated fraudulent transaction; 0 = genuine transaction.                                   | 0       | **Never use as an input feature.** Positive rate: 0.129 % (8,213 of 6,362,620).                   |
| 11| isFlaggedFraud    | int64     | Leakage risk   | Rule-based flag already present in the simulation (1 = flagged; 0 = not flagged).                | 0       | Only 16 records flagged. Encodes an existing detection rule. Exclude from initial baseline model.  |

---

## Dataset A: Give Me Some Credit (Credit Risk)
**File:** cs-training.csv  **Rows:** 150,000  **Columns:** 12  **Target:** `SeriousDlqin2yrs`

| # | Field Name                              | Data Type | Role         | Description                                                                                   | Missing | Notes / Concerns                                                              |
|---|-----------------------------------------|-----------|--------------|-----------------------------------------------------------------------------------------------|---------|-------------------------------------------------------------------------------|
| 1 | Unnamed: 0                              | int64     | Index artifact | Row number carried over from the original file.                                             | 0       | Exclude from model features. Keep only for row traceability.                  |
| 2 | SeriousDlqin2yrs                        | int64     | **Target**   | 1 = serious delinquency within two years; 0 = no delinquency.                                | 0       | **Target label — not an input feature.** ~6.68 % positive rate.               |
| 3 | RevolvingUtilizationOfUnsecuredLines    | float64   | Feature      | Ratio of unsecured revolving balance to credit limit.                                         | 0       | Expected range 0–1. Inspect values > 1 and extreme high values.               |
| 4 | age                                     | int64     | Feature      | Borrower age in years.                                                                        | 0       | Inspect zero, negative or implausibly high values (e.g., > 100).              |
| 5 | NumberOfTime30-59DaysPastDueNotWorse    | int64     | Feature      | Number of times borrower was 30–59 days past due (not worse) in past two years.               | 0       | Inspect very large values (e.g., 96 or 98 seen in some dataset versions).     |
| 6 | DebtRatio                               | float64   | Feature      | Monthly debt payments divided by monthly gross income.                                        | 0       | Very large values exist. Confirm dataset definition and inspect outliers.      |
| 7 | MonthlyIncome                           | float64   | Feature      | Self-reported monthly income in dollars.                                                      | 29,731  | 19.82 % missing. Requires explicit treatment plan (median imputation, flag).  |
| 8 | NumberOfOpenCreditLinesAndLoans         | int64     | Feature      | Number of open loans and lines of credit.                                                     | 0       | Integer; check range.                                                         |
| 9 | NumberOfTimes90DaysLate                 | int64     | Feature      | Number of times borrower was 90+ days late.                                                   | 0       | Inspect extreme values (may mirror 30-59 day column anomalies).               |
| 10| NumberRealEstateLoansOrLines            | int64     | Feature      | Number of mortgage and real estate loans.                                                     | 0       | Integer; check range.                                                         |
| 11| NumberOfTime60-89DaysPastDueNotWorse    | int64     | Feature      | Number of times borrower was 60–89 days past due (not worse).                                 | 0       | Inspect extreme values.                                                       |
| 12| NumberOfDependents                      | float64   | Feature      | Number of dependents in family (excluding borrower).                                          | 3,924   | 2.62 % missing. Requires treatment plan.                                      |

---

## Leakage Register

| Field             | Dataset | Risk Level | Reason                                                      | Week 1 Action                        |
|-------------------|---------|------------|-------------------------------------------------------------|--------------------------------------|
| isFraud           | Fraud   | Definite   | Outcome label — reveals the answer directly                 | Use only as target, never as input   |
| isFlaggedFraud    | Fraud   | High       | Existing rule flag encoding near-direct fraud signal        | Exclude from initial baseline        |
| SeriousDlqin2yrs  | Credit  | Definite   | Outcome label                                               | Use only as target, never as input   |
| Unnamed: 0        | Credit  | Low        | Row index artifact — not a borrower attribute               | Exclude from model features          |
| nameOrig/nameDest | Fraud   | Medium     | High-cardinality identifiers; encourage memorisation        | Do not use as numeric predictors     |
| Balance fields    | Fraud   | Medium     | May expose simulation-specific account-drain patterns       | Compare models with and without      |
| Delinquency counts| Credit  | Low-Medium | Historical delinquency valid but check temporal alignment   | Keep as candidates; document timing  |
