-- =============================================================================
-- File   : credit_eda_queries.sql
-- Dataset: Give Me Some Credit  (credit_train table)
-- Purpose: Week 1 SQL exploratory analysis — credit risk track
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. Count default and non-default borrowers
-- ---------------------------------------------------------------------------
SELECT
    SeriousDlqin2yrs,
    COUNT(*) AS records
FROM credit_train
GROUP BY SeriousDlqin2yrs;

-- ---------------------------------------------------------------------------
-- 2. Overall default rate
-- ---------------------------------------------------------------------------
SELECT
    ROUND(AVG(SeriousDlqin2yrs) * 100.0, 4) AS default_rate_pct
FROM credit_train;

-- ---------------------------------------------------------------------------
-- 3. Average monthly income by target class
-- ---------------------------------------------------------------------------
SELECT
    SeriousDlqin2yrs,
    COUNT(*) AS customers,
    ROUND(AVG(MonthlyIncome), 2) AS avg_monthly_income
FROM credit_train
GROUP BY SeriousDlqin2yrs;

-- ---------------------------------------------------------------------------
-- 4. Missing value counts for key columns
-- ---------------------------------------------------------------------------
SELECT
    SUM(CASE WHEN MonthlyIncome IS NULL THEN 1 ELSE 0 END)   AS missing_MonthlyIncome,
    SUM(CASE WHEN NumberOfDependents IS NULL THEN 1 ELSE 0 END) AS missing_NumberOfDependents
FROM credit_train;

-- ---------------------------------------------------------------------------
-- 5. Age distribution check — flag implausible values
-- ---------------------------------------------------------------------------
SELECT
    MIN(age)   AS min_age,
    MAX(age)   AS max_age,
    SUM(CASE WHEN age = 0 THEN 1 ELSE 0 END) AS age_zero_count,
    SUM(CASE WHEN age < 18 THEN 1 ELSE 0 END) AS age_under_18
FROM credit_train;

-- ---------------------------------------------------------------------------
-- 6. Delinquency count anomaly check
--    Some dataset versions show values of 96 or 98 as sentinel codes.
-- ---------------------------------------------------------------------------
SELECT
    NumberOfTime30-59DaysPastDueNotWorse AS col_val,
    COUNT(*) AS records
FROM credit_train
WHERE "NumberOfTime30-59DaysPastDueNotWorse" > 20
GROUP BY "NumberOfTime30-59DaysPastDueNotWorse"
ORDER BY col_val;

-- ---------------------------------------------------------------------------
-- 7. RevolvingUtilization — values above 1 (over-utilisation)
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*) AS records_above_1
FROM credit_train
WHERE RevolvingUtilizationOfUnsecuredLines > 1;

-- ---------------------------------------------------------------------------
-- 8. Class balance summary (for data quality report)
-- ---------------------------------------------------------------------------
SELECT
    SeriousDlqin2yrs,
    COUNT(*)                                           AS count,
    ROUND(100.0 * COUNT(*) /
          (SELECT COUNT(*) FROM credit_train), 2)      AS pct
FROM credit_train
GROUP BY SeriousDlqin2yrs;
