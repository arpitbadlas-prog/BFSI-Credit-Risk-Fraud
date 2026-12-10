# Week 1 Problem Statement
**Programme:** Professional Program in Data Science, Machine Learning, AI & GenAI  
**Organisation:** E&ICT Academy, IIT Roorkee with The IoT Academy  
**Week:** 1 of 6 — Problem Framing, Data Audit, SQL & EDA

---

## Business Questions

### Track 1 — Credit Risk Scoring
Can historical borrower behaviour help estimate whether a person will experience serious financial
delinquency within the next two years?

- **Dataset:** Give Me Some Credit (cs-training.csv) — 150,000 rows, 12 columns
- **Target:** `SeriousDlqin2yrs` (1 = serious delinquency within two years; 0 = no delinquency)
- **Positive class:** 1 — the borrower did become seriously delinquent
- **Use case:** A lender wants to flag applications that are likely to default so credit decisions
  can be reviewed more carefully.

### Track 2 — Transaction Fraud Detection
Can transaction-level attributes identify transactions that are fraudulent in a mobile-money
simulation?

- **Dataset:** PaySim mobile-money transactions (Banking & Finance dataset.csv) — 6,362,620 rows, 11 columns
- **Target:** `isFraud` (1 = simulated fraudulent transaction; 0 = genuine transaction)
- **Positive class:** 1 — the transaction was flagged as fraud in the simulation
- **Use case:** A payment platform wants to intercept fraudulent transfers and cash-outs before
  funds leave the system.

---

## Why These Questions Matter

Credit delinquency and transaction fraud have different detection challenges:

| Aspect              | Credit Risk                              | Fraud Detection                               |
|---------------------|------------------------------------------|-----------------------------------------------|
| Event rarity        | ~6.68 % positive rate                   | ~0.13 % positive rate — far rarer             |
| Decision window     | Assessed at application time             | Real-time, per transaction                    |
| Cost of FN          | Lending money to someone who defaults    | Fraudulent funds are lost or stolen           |
| Cost of FP          | Rejecting a creditworthy applicant       | Blocking a genuine customer transaction       |

---

## Metrics Shortlist

| Metric        | Credit Risk | Fraud Detection | Reason                                         |
|---------------|-------------|-----------------|------------------------------------------------|
| ROC-AUC       | Yes         | Yes             | Measures ranking quality across all thresholds |
| PR-AUC        | Yes         | Yes (primary)   | Informative under heavy class imbalance        |
| Recall        | High weight | High weight     | Missing defaults or fraud is expensive         |
| Precision     | Monitor     | Monitor         | False alerts disrupt customers / underwriters  |
| F1-score      | Reference   | Reference       | Harmonic balance summary                       |

> **Accuracy is not used as a primary metric** for either track. A model predicting every
> borrower as non-delinquent would reach ~93.3 % accuracy on the credit data, and a model
> predicting every transaction as genuine would exceed 99.8 % accuracy on the fraud data —
> neither would be useful.

---

## Initial Cost Assumptions

- **Credit:** A false negative (missed default) is assumed more costly than a false positive
  (rejected good borrower). The exact cost ratio will be refined using business input in Week 2.
- **Fraud:** A false negative (missed fraud) is assumed significantly more costly than a false
  positive (blocked genuine transaction). Precision–recall trade-off will be calibrated against
  an acceptable false-positive rate for customer experience.

---

## Important Data Constraint

The two datasets do not share a verified customer or account identifier. They must be analysed
independently. No row-level join between credit records and PaySim transactions will be made.

> *Final metric thresholds and model selection will not be decided in Week 1.*
