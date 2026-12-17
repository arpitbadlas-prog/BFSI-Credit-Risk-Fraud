"""
test_no_future_peeking.py
--------------------------
Verifies that history_features() does not use information from future steps.

HOW THE TEST WORKS
------------------
1. Build history features on the original DataFrame.
2. Create a copy where every amount in steps AFTER a chosen cut-point is
   multiplied by 1000 (altering only the future).
3. Rebuild history features on the altered copy.
4. Assert that features for rows at or before the cut-point are identical
   in both results.

If ANY feature for an earlier row changes, the function is using information
from future rows and must be fixed before any model is trained.

Run with:
    python -m pytest tests/test_no_future_peeking.py -v
or:
    python tests/test_no_future_peeking.py
"""

import numpy as np
import pandas as pd

# Allow the test to be run from the repo root (bfsi-week1/)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# pytest is optional — only needed when running via `pytest` on the command line.
# Importing this module from a notebook does not require pytest to be installed.
try:
    import pytest
    _PYTEST_AVAILABLE = True
except ImportError:
    _PYTEST_AVAILABLE = False

from src.features import history_features, assert_no_future_peeking
from src.config  import HISTORY_WINDOW


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_synthetic_transactions(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Create a small synthetic PaySim-like DataFrame for testing.
    Uses 50 distinct accounts and steps 1–100.

    Steps 1–100 give a 75th-percentile cut of ~75 and a safe zone of
    steps <= 51 (75 - 24), which is well-populated.
    """
    rng = np.random.default_rng(seed)
    n_accounts = 50
    accounts   = [f"C{i:010d}" for i in range(n_accounts)]

    return pd.DataFrame({
        "step":      rng.integers(1, 101, size=n),   # steps 1–100
        "nameOrig":  rng.choice(accounts, size=n),
        "nameDest":  rng.choice(accounts, size=n),
        "amount":    rng.exponential(scale=1000.0, size=n).round(2),
    })


# assert_no_future_peeking is defined in src/features.py and imported above.
# That is the single canonical implementation — notebooks and pytest both use it.

# ─────────────────────────────────────────────────────────────────────────────
# pytest test cases
# ─────────────────────────────────────────────────────────────────────────────

# ── pytest test class (skipped silently if pytest is not installed) ──────────

if _PYTEST_AVAILABLE:
    class TestNoFuturePeeking:
        """Suite of leakage tests for history_features()."""

        def test_orig_no_peeking_at_third_quartile(self):
            """Altering future rows must not change origin-history features for safely-early rows."""
            tx  = _make_synthetic_transactions()
            # cut at 75th percentile gives a safe zone of steps <= cut-W
            cut = int(np.percentile(tx["step"], 75))
            assert_no_future_peeking(tx, cut, key="nameOrig")

        def test_dest_no_peeking_at_third_quartile(self):
            """Same guarantee for destination-side history features."""
            tx  = _make_synthetic_transactions()
            cut = int(np.percentile(tx["step"], 75))
            assert_no_future_peeking(tx, cut, key="nameDest")

        def test_orig_no_peeking_at_80th(self):
            """Test at the 80th percentile cut used in the actual fraud split."""
            tx  = _make_synthetic_transactions()
            cut = int(np.percentile(tx["step"], 80))
            assert_no_future_peeking(tx, cut, key="nameOrig")

        def test_dest_no_peeking_at_80th(self):
            """Test destination side at the 80th percentile cut."""
            tx  = _make_synthetic_transactions()
            cut = int(np.percentile(tx["step"], 80))
            assert_no_future_peeking(tx, cut, key="nameDest")

        def test_unsorted_input_no_peeking(self):
            """
            history_features() must still be leakage-free if the input DataFrame
            is NOT sorted by step (the function should sort internally).
            """
            tx  = _make_synthetic_transactions()
            tx  = tx.sample(frac=1, random_state=99).reset_index(drop=True)  # shuffle
            cut = int(np.percentile(tx["step"], 75))
            assert_no_future_peeking(tx, cut, key="nameOrig")

        def test_single_account_no_peeking(self):
            """Edge case: all rows belong to one account, cut well above W."""
            rng = np.random.default_rng(7)
            tx = pd.DataFrame({
                "step":     np.arange(1, 61),          # 60 steps
                "nameOrig": ["C0000000001"] * 60,
                "nameDest": ["C0000000002"] * 60,
                "amount":   rng.exponential(500, 60).round(2),
            })
            # cut=50 gives safe zone steps<=26 (50-24=26), plenty of rows
            assert_no_future_peeking(tx, cut=50, key="nameOrig")


# ─────────────────────────────────────────────────────────────────────────────
# stand-alone execution
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tx  = _make_synthetic_transactions(n=1000)
    # Use 75th-percentile cut so the safe zone (step <= cut-W) is non-empty
    cut = int(np.percentile(tx["step"], 75))

    print("Running future-peeking test on synthetic data ...")
    safe_count = (tx["step"] <= cut - HISTORY_WINDOW).sum()
    print(f"  Cut-point step = {cut},  safe rows (step <= {cut - HISTORY_WINDOW}) = {safe_count}")

    assert_no_future_peeking(tx, cut, key="nameOrig")
    assert_no_future_peeking(tx, cut, key="nameDest")

    print("PASSED — history_features() does not use future information.")
