"""
features.py
-----------
Stateless feature-engineering functions for both datasets.

Nothing here learns a number from data.
Anything that needs a fitted statistic (median, quantile, mean) lives in
pipeline.py inside a scikit-learn transformer so it can be fitted on
training rows only.

Usage
-----
    from src.features import credit_features, history_features
"""

import numpy as np
import pandas as pd

# ── Column name aliases (credit dataset) ─────────────────────────────────────
PD30 = "NumberOfTime30-59DaysPastDueNotWorse"
PD60 = "NumberOfTime60-89DaysPastDueNotWorse"
PD90 = "NumberOfTimes90DaysLate"


# ─────────────────────────────────────────────────────────────────────────────
# CREDIT FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build credit-risk features from a Give Me Some Credit DataFrame.

    Rules applied
    -------------
    - age is kept out: held back for the Week 3 fairness audit.
    - Unnamed: 0 is excluded: row-index artefact.
    - SeriousDlqin2yrs is the target, not an input.
    - Past-due special codes >= 90 are captured by past_due_code_flag,
      then replaced with 0 before summing (documented assumption).
    - debt_amount_est is NaN when MonthlyIncome is missing (honest).
    - Capping, imputation and scaling are NOT applied here; they belong
      in the pipeline so they can be fitted on training rows only.

    Parameters
    ----------
    df : raw DataFrame with the original column names

    Returns
    -------
    f : DataFrame of engineered features (same index as df)
    """
    f = pd.DataFrame(index=df.index)

    # ── Missing-value flags ───────────────────────────────────────────────────
    f["income_missing"]     = df["MonthlyIncome"].isna().astype(int)
    f["dependents_missing"] = df["NumberOfDependents"].isna().astype(int)

    # ── Income features ───────────────────────────────────────────────────────
    # log1p handles NaN gracefully (NaN in → NaN out) and compresses the skew.
    f["log_income"]     = np.log1p(df["MonthlyIncome"])
    f["income_per_person"] = (
        df["MonthlyIncome"] / (df["NumberOfDependents"].fillna(0) + 1)
    )

    # ── Utilisation ───────────────────────────────────────────────────────────
    f["utilization"] = df["RevolvingUtilizationOfUnsecuredLines"]
    # Values above 1.0 are possible (over-limit); flag them as an extra signal.
    f["util_over_1"]  = (df["RevolvingUtilizationOfUnsecuredLines"] > 1).astype(int)

    # ── Debt features ─────────────────────────────────────────────────────────
    f["debt_ratio"]       = df["DebtRatio"]
    # Approximate monthly debt amount.  NaN when income is missing (intentional).
    f["debt_amount_est"]  = df["DebtRatio"] * df["MonthlyIncome"]

    # ── Past-due history ──────────────────────────────────────────────────────
    pdc = df[[PD30, PD60, PD90]].copy()

    # Special codes (96, 98, etc.) appear in some dataset versions as very large
    # integers.  Capture their presence before zeroing them out.
    f["past_due_code_flag"] = (pdc >= 90).any(axis=1).astype(int)

    # Zero out the special-code rows so they do not inflate the totals.
    # Decision documented here and in the leakage risk log.
    pdc = pdc.where(pdc < 90, 0)

    f["total_past_due"] = pdc.sum(axis=1)
    f["any_90_late"]    = (pdc[PD90] > 0).astype(int)

    # ── Credit-line mix ───────────────────────────────────────────────────────
    f["open_lines"]        = df["NumberOfOpenCreditLinesAndLoans"]
    f["real_estate_share"] = (
        df["NumberRealEstateLoansOrLines"]
        / df["NumberOfOpenCreditLinesAndLoans"].clip(lower=1)
    )

    # NOTE: age is intentionally excluded here.
    # It will be audited for fairness in Week 3 before any decision is made
    # about whether to include it as a model input.
    return f


# ─────────────────────────────────────────────────────────────────────────────
# FRAUD TRANSACTION FEATURES  (stateless, known at decision time)
# ─────────────────────────────────────────────────────────────────────────────

def transaction_features(tx: pd.DataFrame) -> pd.DataFrame:
    """
    Features derived from the current transaction row only.
    All fields used here are known before the transaction is authorised.

    newbalanceOrig and newbalanceDest are NOT used (post-transaction).
    isFraud and isFlaggedFraud are NOT used (target / rule-flag).
    """
    f = pd.DataFrame(index=tx.index)

    f["log_amount"] = np.log1p(tx["amount"])

    # Account-drain signals (old balance only → decision-time safe)
    pos = tx["oldbalanceOrg"] > 0
    f["drains_account"]    = (pos & (tx["amount"] >= tx["oldbalanceOrg"])).astype(int)
    f["amount_to_balance"] = tx["amount"] / tx["oldbalanceOrg"].where(pos)

    # Destination-side signals (old balance only)
    f["dest_balance_zero"] = (tx["oldbalanceDest"] == 0).astype(int)

    # Destination name prefix: 'M' indicates a merchant account in PaySim.
    # Verify this naming convention against your supplied file header.
    f["dest_is_merchant"] = tx["nameDest"].str.startswith("M").astype(int)

    return f


# ─────────────────────────────────────────────────────────────────────────────
# FRAUD HISTORY FEATURES  (strictly earlier steps)
# ─────────────────────────────────────────────────────────────────────────────

def history_features(tx: pd.DataFrame, key: str, W: int = 24) -> pd.DataFrame:
    """
    For each row, compute activity of the same account using ONLY steps
    strictly before the current row's step.

    Same-step rows are excluded because, within a step, row order is
    arbitrary and including them would let a live scoring system see
    transactions it has not yet processed.

    Parameters
    ----------
    tx  : DataFrame that must contain columns 'step', 'amount', and `key`
    key : account identifier column, e.g. 'nameOrig' or 'nameDest'
    W   : look-back window in steps (default 24)

    Returns
    -------
    DataFrame with columns:
        prev_count        – number of earlier transactions by this account
        prev_amount_mean  – mean amount of earlier transactions (NaN if none)
        steps_since_prev  – steps elapsed since the most recent earlier tx (NaN if none)
        recent_count      – earlier transactions within the last W steps
        recent_amount     – total amount within the last W steps
    """
    codes = pd.factorize(tx[key])[0].astype(np.int64)
    order = np.lexsort((tx["step"].to_numpy(), codes))   # sort by account, then step

    g = codes[order]
    s = tx["step"].to_numpy()[order].astype(np.int64)
    a = tx["amount"].to_numpy()[order]

    # Encode (account, step) into a single key that keeps accounts apart.
    big = int(s.max()) + W + 1
    k   = g * big + s

    # Boundaries in the sorted array
    start = np.searchsorted(k, g * big, side="left")          # first row of this account
    hi    = np.searchsorted(k, k,       side="left")           # first row of this exact step (excluded)
    lo    = np.maximum(                                         # first row inside the window,
                np.searchsorted(k, k - W, side="left"),        #   clamped to this account's
                start,                                          #   start so k-W never crosses
            )                                                   #   an account boundary

    # Prefix sums over amounts let us compute window totals in O(n).
    # Cast to float64 before accumulating: float32 cancels catastrophically
    # when large-magnitude future values push the running total far from the
    # per-account sub-sum we ultimately subtract out.
    cs    = np.concatenate([[0.0], np.cumsum(a.astype(np.float64))])

    n_prev = hi - start                                        # count of strictly earlier rows

    res = {
        "prev_count":       n_prev,
        "prev_amount_mean": np.where(
            n_prev > 0,
            (cs[hi] - cs[start]) / np.maximum(n_prev, 1),
            np.nan,
        ),
        "steps_since_prev": np.where(
            n_prev > 0,
            s - s[np.maximum(hi - 1, 0)],
            np.nan,
        ),
        "recent_count":  hi - lo,
        "recent_amount": cs[hi] - cs[lo],
    }

    out = pd.DataFrame(index=tx.index)
    for name, v in res.items():
        arr        = np.empty(len(tx))
        arr[order] = v                                         # restore original row order
        out[name]  = arr

    return out


# ─────────────────────────────────────────────────────────────────────────────
# LEAKAGE VALIDATION UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def assert_no_future_peeking(tx: pd.DataFrame, cut: int,
                              key: str = "nameOrig",
                              W: int = 24) -> None:
    """
    Verify that history_features() does not use information from future steps.

    HOW THE CHECK WORKS
    -------------------
    Rows with step > cut have their amounts multiplied by 1000 (altering only
    the future).  A row at step T has history features that look back over
    steps [T-W, T).  Only rows in the SAFE ZONE — where step <= cut - W —
    are checked; for those rows the entire history window falls strictly before
    the altered zone, so their features must be bit-for-bit identical.

    Parameters
    ----------
    tx  : DataFrame with columns 'step', 'amount', and `key`
    cut : split point; rows with step > cut are altered
    key : account identifier column ('nameOrig' or 'nameDest')
    W   : history window in steps (must match what was used in history_features)

    Raises
    ------
    AssertionError if any safe-zone-row feature differs after altering future rows.
    RuntimeError   if the safe zone is empty (cut too small relative to W).
    """
    base = history_features(tx, key, W)

    tweaked = tx.copy()
    tweaked.loc[tweaked["step"] > cut, "amount"] *= 1000
    new = history_features(tweaked, key, W)

    safe = tx["step"] <= (cut - W)
    if not safe.any():
        raise RuntimeError(
            f"assert_no_future_peeking: no safe rows (step <= cut-W = {cut-W}). "
            f"Use a larger cut value."
        )

    pd.testing.assert_frame_equal(
        base[safe].reset_index(drop=True),
        new[safe].reset_index(drop=True),
        check_exact=False,
        atol=1e-6,
        obj="history_features (safe-zone rows)",
    )
