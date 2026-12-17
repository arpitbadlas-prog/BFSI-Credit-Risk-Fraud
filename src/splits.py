"""
splits.py
---------
Validation-split helpers for both datasets.

CREDIT (Give Me Some Credit)
    No event timestamp exists, so we cannot do a genuine time-based split.
    We use a reproducible stratified split (60/20/20) and document what it
    cannot show (time stability, concept drift).

FRAUD (PaySim)
    A step column provides a time-ordering index.  We split on step so the
    model is always tested on later events than it was trained on.
    A gap of G steps is removed between parts to simulate the label-delay
    that occurs in live systems (e.g. a chargeback may arrive days later).

Usage
-----
    from src.splits import credit_split, fraud_split, forward_folds
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    SEED,
    CREDIT_TEST_SIZE,
    CREDIT_VAL_FRAC,
    FRAUD_TRAIN_QUANTILE,
    FRAUD_VALID_QUANTILE,
    FRAUD_GAP,
    HISTORY_WINDOW,
)


# ─────────────────────────────────────────────────────────────────────────────
# CREDIT: stratified split
# ─────────────────────────────────────────────────────────────────────────────

def credit_split(X: pd.DataFrame, y: pd.Series):
    """
    Stratified train / validation / test split for the credit dataset.

    Design decisions
    ----------------
    - stratify=y is used so the ~6.68 % positive rate is preserved in every
      part.  An unstratified split could leave the validation set with too
      few positives to give stable AUC estimates.
    - random_state=SEED makes the split reproducible.
    - Row order in cs-training.csv is NOT time.  Unnamed: 0 is an index
      artefact, not a date.  A split based on row order would look
      time-aware but would measure nothing about time stability.

    Limitation (write this into the validation note)
    ------------------------------------------------
    This split CANNOT measure performance stability over time or detect
    concept drift.  Its results are only valid for the distribution
    represented by this single snapshot of 150,000 records.

    Parameters
    ----------
    X : feature DataFrame (output of credit_features)
    y : target Series (SeriousDlqin2yrs)

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y,
        test_size=CREDIT_TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    # 25 % of the remaining 80 % gives 20 % overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp,
        test_size=CREDIT_VAL_FRAC,
        stratify=y_tmp,
        random_state=SEED,
    )

    # ── sanity print ──────────────────────────────────────────────────────────
    for name, part in [("train", y_train), ("valid", y_val), ("test", y_test)]:
        print(
            f"{name:5s}  n={len(part):7,d}  "
            f"positives={int(part.sum()):5,d}  "
            f"rate={part.mean():.4f}"
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# FRAUD: time-ordered split with gap
# ─────────────────────────────────────────────────────────────────────────────

def fraud_split(tx: pd.DataFrame, gap: int = FRAUD_GAP):
    """
    Time-ordered train / validation / test split for the PaySim dataset.

    Design decisions
    ----------------
    - Sort by step (stable sort preserves ties).
    - Cut points are set at the 60th and 80th quantile of the step
      distribution, giving roughly 60 / 20 / 20 by transaction count.
    - A gap of `gap` steps is removed after each cut to simulate the
      label delay a live system experiences (e.g. chargebacks arrive
      days after the transaction).

    Why we cannot use a shuffled split here
    ----------------------------------------
    PaySim records are time-ordered.  A randomly shuffled split would
    allow the model to 'see' later transactions during training, which is
    pure data leakage.  Row order must equal temporal order.

    Limitation (write into validation note)
    ----------------------------------------
    step is a simulation index, not a real clock.  Results cannot be
    mapped to real-world timing.  The step gap is an assumption: it is
    stated, not proven.

    Parameters
    ----------
    tx  : raw PaySim DataFrame (must contain 'step' and 'isFraud')
    gap : number of steps to remove between parts

    Returns
    -------
    train, valid, test : DataFrames (original columns preserved)
    """
    tx = tx.sort_values("step", kind="stable").reset_index(drop=True)
    c1 = tx["step"].quantile(FRAUD_TRAIN_QUANTILE)
    c2 = tx["step"].quantile(FRAUD_VALID_QUANTILE)

    train = tx[tx["step"] <= c1].copy()
    valid = tx[(tx["step"] > c1 + gap) & (tx["step"] <= c2)].copy()
    test  = tx[tx["step"] > c2 + gap].copy()

    # ── sanity print ──────────────────────────────────────────────────────────
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(
            f"{name:5s}  n={len(part):10,d}  "
            f"steps={part.step.min()}–{part.step.max()}  "
            f"fraud={int(part.isFraud.sum()):6,d}  "
            f"rate={part.isFraud.mean():.5f}"
        )

    # ── account overlap ───────────────────────────────────────────────────────
    orig_counts = tx["nameOrig"].value_counts()
    print(
        f"\nOrigin accounts: {len(orig_counts):,}  "
        f"| seen more than once: {int((orig_counts > 1).sum()):,}"
    )

    return train, valid, test


# ─────────────────────────────────────────────────────────────────────────────
# FRAUD: forward-chaining cross-validation folds (for hyper-parameter tuning)
# ─────────────────────────────────────────────────────────────────────────────

def forward_folds(step, n_folds: int = 3, gap: int = HISTORY_WINDOW, start: float = 0.40):
    """
    Yield (train_idx, valid_idx) pairs for time-aware cross-validation.

    Each fold trains on steps up to a cut-point and validates on the next
    block, with `gap` steps removed in between.

    Why forward-chaining and not k-fold?
    -------------------------------------
    Standard k-fold shuffles rows.  On time-ordered data that leaks future
    events into training.  Forward chaining ensures the validation window
    is always strictly after the training window.

    Parameters
    ----------
    step    : array-like of step values (from the training partition only)
    n_folds : number of folds
    gap     : steps excluded between train end and valid start
    start   : quantile at which the first training window ends

    Yields
    ------
    (train_idx, valid_idx) : integer index arrays for use as cv=list(...)
    """
    step  = np.asarray(step)
    edges = np.quantile(step, np.linspace(start, 1.0, n_folds + 1))

    for i in range(n_folds):
        tr = np.where(step <= edges[i])[0]
        va = np.where(
            (step > edges[i] + gap) & (step <= edges[i + 1])
        )[0]
        yield tr, va
