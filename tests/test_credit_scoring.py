"""
test_credit_scoring.py
----------------------
Unit tests for Week 3 credit risk scoring utilities (src/credit_scoring.py)
and saved model bundle verification.

Run with:
    python -m pytest tests/test_credit_scoring.py -v
"""

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.credit_scoring import (
    WOE,
    policy_eval,
    ranking_metrics,
    risk_bands,
    to_points,
)
from src.features import credit_features


def test_woe_fit_transform_handles_missing():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "a": np.r_[rng.normal(0, 1, 190), [np.nan] * 10],
        "b": rng.integers(0, 5, 200).astype(float),
    })
    y = rng.integers(0, 2, 200)

    woe = WOE(n_bins=5, smooth=0.5).fit(X, y)
    Xt = woe.transform(X)

    assert list(Xt.columns) == ["a", "b"]
    assert Xt.shape == X.shape
    assert np.isfinite(Xt.to_numpy()).all()
    iv = woe.iv_table()
    assert set(iv.index) == {"a", "b"}


def test_to_points_odds_doubling():
    # Base odds 50:1 -> PD = 1/51 should map to 600 points
    assert np.isclose(to_points(1.0 / 51.0), 600.0, atol=1e-6)
    # Doubling odds to 100:1 -> PD = 1/101 should add PDO = 20 points
    assert np.isclose(to_points(1.0 / 101.0), 620.0, atol=1e-6)
    # PD = 10% -> odds 9:1 -> ~550.52
    assert np.isclose(to_points(0.10), 550.52, atol=0.02)


def test_ranking_bands_and_policy():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.02, 0.04, 0.08, 0.12, 0.20, 0.30])

    m = ranking_metrics(y, p)
    assert np.isclose(m["roc_auc"], 1.0)
    assert np.isclose(m["gini"], 1.0)
    assert np.isclose(m["ks"], 1.0)

    b = risk_bands(y, p)
    assert list(b.index) == ["low", "medium", "high"]
    assert int(b["count"].sum()) == len(y)

    pol = policy_eval(y, p, t=0.15, ead=100_000, lgd=0.45)
    assert pol["approved"] == 4
    assert np.isclose(pol["approved_event_rate"], 0.0)


def test_saved_credit_bundle_if_present():
    bundle_path = Path(__file__).resolve().parent.parent / "models" / "credit_model.joblib"
    if not bundle_path.exists():
        return
    bundle = joblib.load(bundle_path)
    assert "model" in bundle and "threshold" in bundle and "features" in bundle

    sample = pd.DataFrame({
        "SeriousDlqin2yrs": [0, 1],
        "RevolvingUtilizationOfUnsecuredLines": [0.15, 0.95],
        "age": [45, 29],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 2],
        "DebtRatio": [0.25, 0.85],
        "MonthlyIncome": [6500.0, 2800.0],
        "NumberOfOpenCreditLinesAndLoans": [6, 11],
        "NumberOfTimes90DaysLate": [0, 1],
        "NumberRealEstateLoansOrLines": [1, 0],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 1],
        "NumberOfDependents": [1.0, 2.0],
    })
    X_s = credit_features(sample)[bundle["features"]].replace([np.inf, -np.inf], np.nan)
    probs = bundle["model"].predict_proba(X_s)[:, 1]
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
