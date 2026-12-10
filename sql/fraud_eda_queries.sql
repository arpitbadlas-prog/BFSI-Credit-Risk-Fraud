-- =============================================================================
-- File   : fraud_eda_queries.sql
-- Dataset: PaySim mobile-money transactions  (paysim_transactions table)
-- Purpose: Week 1 SQL exploratory analysis — fraud detection track
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Count fraud vs non-fraud transactions
-- ---------------------------------------------------------------------------
SELECT
    isFraud,
    COUNT(*) AS transactions
FROM paysim_transactions
GROUP BY isFraud;

-- ---------------------------------------------------------------------------
-- 2. Overall fraud rate
-- ---------------------------------------------------------------------------
SELECT
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM paysim_transactions;

-- ---------------------------------------------------------------------------
-- 3. Fraud rate by transaction type (key business question)
-- ---------------------------------------------------------------------------
SELECT
    type,
    COUNT(*)                                        AS total_transactions,
    SUM(isFraud)                                    AS fraud_transactions,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)      AS fraud_rate_pct
FROM paysim_transactions
GROUP BY type
ORDER BY fraud_rate_pct DESC;

-- ---------------------------------------------------------------------------
-- 4. Amount summary by fraud label
-- ---------------------------------------------------------------------------
SELECT
    isFraud,
    COUNT(*)                   AS n,
    ROUND(AVG(amount), 2)      AS avg_amount,
    MAX(amount)                AS max_amount,
    MIN(amount)                AS min_amount
FROM paysim_transactions
GROUP BY isFraud;

-- ---------------------------------------------------------------------------
-- 5. Step (time-index) range and distribution overview
-- ---------------------------------------------------------------------------
SELECT
    MIN(step)              AS min_step,
    MAX(step)              AS max_step,
    COUNT(DISTINCT step)   AS distinct_steps
FROM paysim_transactions;

-- ---------------------------------------------------------------------------
-- 6. Transaction volume and fraud count per 100-step bucket
-- ---------------------------------------------------------------------------
SELECT
    (step / 100) * 100         AS step_bucket_start,
    COUNT(*)                   AS total_transactions,
    SUM(isFraud)               AS fraud_transactions,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM paysim_transactions
GROUP BY (step / 100)
ORDER BY step_bucket_start;

-- ---------------------------------------------------------------------------
-- 7. isFlaggedFraud check — overlap with actual fraud
-- ---------------------------------------------------------------------------
SELECT
    isFlaggedFraud,
    isFraud,
    COUNT(*) AS records
FROM paysim_transactions
GROUP BY isFlaggedFraud, isFraud
ORDER BY isFlaggedFraud DESC, isFraud DESC;

-- ---------------------------------------------------------------------------
-- 8. Top originating accounts by fraud count
-- ---------------------------------------------------------------------------
SELECT
    nameOrig,
    COUNT(*) AS fraud_transactions
FROM paysim_transactions
WHERE isFraud = 1
GROUP BY nameOrig
ORDER BY fraud_transactions DESC
LIMIT 10;

-- ---------------------------------------------------------------------------
-- 9. Destination account type (C vs M prefix) in fraud transactions
-- ---------------------------------------------------------------------------
SELECT
    CASE WHEN nameDest LIKE 'C%' THEN 'Customer' ELSE 'Merchant' END AS dest_type,
    COUNT(*) AS fraud_transactions
FROM paysim_transactions
WHERE isFraud = 1
GROUP BY dest_type;

-- ---------------------------------------------------------------------------
-- 10. Zero-balance drain pattern — accounts with oldbalanceOrg > 0 and
--     newbalanceOrig = 0 in fraud transactions
-- ---------------------------------------------------------------------------
SELECT
    type,
    COUNT(*) AS drain_fraud_cases
FROM paysim_transactions
WHERE isFraud = 1
  AND oldbalanceOrg > 0
  AND newbalanceOrig = 0
GROUP BY type;
