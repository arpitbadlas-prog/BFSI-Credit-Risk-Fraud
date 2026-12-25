"""
credit_scoring.py
-----------------
Reusable Weight-of-Evidence (WoE) transformer, scorecard point scaling,
ranking/calibration metrics, policy simulation, and fairness audit helpers
for Week 3 credit risk modeling.

Keeping WOE in a dedicated module allows joblib-saved pipelines to be loaded
outside the training notebook without pickling errors.

Usage
-----
    from src.credit_scoring import (
        WOE,
        to_points,
        ranking_metrics,
        risk_bands,
        policy_eval,
        fairness_by_age,
    )
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# ─────────────────────────────────────────────────────────────────────────────
# WEIGHT OF EVIDENCE TRANSFORMER
# ─────────────────────────────────────────────────────────────────────────────

class WOE(BaseEstimator, TransformerMixin):
    """
    Quantile-based Weight of Evidence (WoE) encoder.

    Fits bin edges and smoothed WoE mappings on training data only.
    Missing values are assigned to bin -1; unseen bins at transform time
    receive a neutral WoE of 0.0.

    Parameters
    ----------
    n_bins : int, default 5
        Number of quantile bins to attempt per feature.
    smooth : float, default 0.5
        Laplace smoothing constant added to each bin's good/bad counts.
    """

    def __init__(self, n_bins: int = 5, smooth: float = 0.5):
        self.n_bins = n_bins
        self.smooth = smooth

    def fit(self, X: pd.DataFrame, y):
        self.specs_ = {}
        target = np.asarray(y, dtype=int)

        for name in X.columns:
            x = X[name]
            q = x.dropna().quantile(np.linspace(0, 1, self.n_bins + 1))
            inner = np.unique(q.to_numpy())[1:-1]
            edges = np.r_[-np.inf, inner, np.inf]

            b = pd.cut(x, edges, include_lowest=True).cat.codes
            ids = np.arange(-1, len(edges) - 1)
            t = (
                pd.crosstab(b.to_numpy(), target)
                .reindex(index=ids, columns=[0, 1], fill_value=0)
                + self.smooth
            )
            g = t[0] / t[0].sum()
            d = t[1] / t[1].sum()
            w = np.log(g / d)
            iv = float(((g - d) * w).sum())
            self.specs_[name] = (edges, w, iv)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for name, (edges, w, _) in self.specs_.items():
            b = pd.cut(X[name], edges, include_lowest=True).cat.codes
            out[name] = b.map(w).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=X.index)

    def iv_table(self) -> pd.Series:
        """Return Information Value per feature sorted descending."""
        return pd.Series(
            {k: v[2] for k, v in self.specs_.items()}
        ).sort_values(ascending=False)

    def bin_summary(self, name: str, X: pd.DataFrame, y) -> pd.DataFrame:
        """Return bin edges, good/bad counts, event rate, and WoE for one feature."""
        edges, w, _ = self.specs_[name]
        b = pd.cut(X[name], edges, include_lowest=True).cat.codes
        raw_ct = pd.crosstab(b.to_numpy(), np.asarray(y, dtype=int)).reindex(
            index=np.arange(-1, len(edges) - 1), columns=[0, 1], fill_value=0
        )
        labels = ["missing"] + [
            f"({edges[i]:.4g}, {edges[i+1]:.4g}]" for i in range(len(edges) - 1)
        ]
        df = pd.DataFrame(
            {
                "bin_id": raw_ct.index,
                "interval": labels,
                "good_count": raw_ct[0].to_numpy(),
                "bad_count": raw_ct[1].to_numpy(),
            }
        )
        total = df["good_count"] + df["bad_count"]
        df["total"] = total
        df["event_rate"] = np.where(total > 0, df["bad_count"] / total, np.nan)
        df["woe"] = [float(w.get(bid, 0.0)) for bid in df["bin_id"]]
        return df


# ─────────────────────────────────────────────────────────────────────────────
# SCORECARD POINTS
# ─────────────────────────────────────────────────────────────────────────────

PDO = 20
BASE_SCORE = 600
BASE_ODDS = 50
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def to_points(p, base_score: float = BASE_SCORE, base_odds: float = BASE_ODDS, pdo: float = PDO):
    """Convert predicted default probability PD into illustrative scorecard points."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    p_arr = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return offset + factor * np.log((1.0 - p_arr) / p_arr)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION, BANDS, POLICY & FAIRNESS
# ─────────────────────────────────────────────────────────────────────────────

def ranking_metrics(y, p) -> dict:
    """Compute ranking and probability calibration metrics for binary credit risk."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    fpr, tpr, _ = roc_curve(y_arr, p_arr)
    precision, recall, _ = precision_recall_curve(y_arr, p_arr)
    a = float(roc_auc_score(y_arr, p_arr))
    return {
        "roc_auc": a,
        "gini": 2.0 * a - 1.0,
        "ks": float(np.max(tpr - fpr)),
        "pr_auc": float(auc(recall, precision)),
        "ap": float(average_precision_score(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr)),
    }


def risk_bands(y, p) -> pd.DataFrame:
    """Group predictions into illustrative Low (<5%), Medium (5-15%), High (>=15%) bands."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=int), "pd": np.asarray(p, dtype=float)})
    d["band"] = pd.cut(
        d["pd"],
        [-np.inf, 0.05, 0.15, np.inf],
        labels=["low", "medium", "high"],
        right=False,
    )
    return d.groupby("band", observed=False).agg(
        count=("y", "size"),
        expected_rate=("pd", "mean"),
        observed_rate=("y", "mean"),
    )


def policy_eval(y, p, t: float, ead: float = 100_000, lgd: float = 0.45) -> dict:
    """Simulate an approval cutoff (approve if PD < t) and compute hypothetical expected loss."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    ok = p_arr < t
    n = int(ok.sum())
    return {
        "threshold": float(t),
        "approved": n,
        "approval_rate": float(ok.mean()),
        "approved_event_rate": float(y_arr[ok].mean()) if n else np.nan,
        "expected_loss": float((p_arr[ok] * ead * lgd).sum()),
        "loss_per_approved": float((p_arr[ok] * ead * lgd).mean()) if n else np.nan,
        "good_flagged": int(((~ok) & (y_arr == 0)).sum()),
        "events_approved": int((ok & (y_arr == 1)).sum()),
    }


def fairness_by_age(raw_df: pd.DataFrame, X: pd.DataFrame, y, p, t: float) -> pd.DataFrame:
    """Audit approval rate, FPR, and FNR across age bands (age is never used in training)."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=int), "pd": np.asarray(p, dtype=float)}, index=X.index)
    age = raw_df.loc[X.index, "age"].where(raw_df.loc[X.index, "age"] > 0)
    d["group"] = pd.cut(age, [-np.inf, 30, 45, 60, np.inf], right=False).astype(str)
    d["flag"] = d["pd"] >= t

    rows = []
    for g, grp in d.groupby("group"):
        good = grp[grp["y"] == 0]
        bad = grp[grp["y"] == 1]
        rows.append(
            {
                "group": g,
                "n": int(len(grp)),
                "events": int(len(bad)),
                "non_events": int(len(good)),
                "approval": float(1.0 - grp["flag"].mean()),
                "fpr": float(good["flag"].mean()) if len(good) else np.nan,
                "fnr": float(1.0 - bad["flag"].mean()) if len(bad) else np.nan,
            }
        )
    return pd.DataFrame(rows)
