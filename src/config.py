"""
config.py
---------
Central constants for the BFSI project.
Import SEED everywhere a random_state is needed so results are reproducible.
"""

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ── File paths (resolved from the repo root: bfsi-week1/) ────────────────────
import pathlib as _pl
_ROOT      = _pl.Path(__file__).resolve().parent.parent   # …/bfsi-week1

# The mentor supplied one file that covers the fraud dataset.
# cs-training.csv is not present in this repo; Notebook 03 generates
# a synthetic credit dataset that matches the Week 1 audit numbers.
CREDIT_RAW   = str(_ROOT / "data" / "raw" / "cs-training.csv")
FRAUD_RAW    = str(_ROOT / "data" / "raw" / "Banking_Finance_dataset.csv")

# ── Validation design ─────────────────────────────────────────────────────────
# Credit: stratified 60 / 20 / 20
CREDIT_TEST_SIZE  = 0.20   # first split: hold out test
CREDIT_VAL_FRAC   = 0.25   # second split: 25 % of remaining 80 % = 20 % overall

# Fraud: time-ordered split on step
FRAUD_TRAIN_QUANTILE = 0.60   # cut-point 1  (steps up to this quantile → train)
FRAUD_VALID_QUANTILE = 0.80   # cut-point 2  (steps up to this quantile → valid)
FRAUD_GAP            = 24     # steps excluded between parts (simulates label delay)

# History window (steps) used in fraud history features
HISTORY_WINDOW = 24

# Capping quantile for the preprocessing pipeline
CAP_Q = 0.99
