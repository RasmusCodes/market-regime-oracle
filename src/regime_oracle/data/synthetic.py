"""Synthetic market panel with KNOWN regimes, for tests, offline demos and method checks.

Three regimes (calm expansion / normal / crisis) drive SPY, VIX, 10-year yield and credit-spread changes with
regime-specific means, volatilities and correlations; the panel has the same column names as the real one, so every
pipeline step runs without network access or vendor data. The true state path is returned so detection delay and
classification accuracy can be measured exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["synthetic_panel", "SYNTHETIC_TRUTH"]

SYNTHETIC_TRUTH = {
    "transmat": [[0.985, 0.013, 0.002], [0.02, 0.97, 0.01], [0.01, 0.04, 0.95]],
    "labels": ["calm expansion", "normal", "crisis"],
    # SPY %, VIX dlog %, 10y bp, Baa spread bp
    "means": [[0.07, -0.4, 0.2, -0.1], [0.02, 0.2, -0.1, 0.1], [-0.20, 1.5, -1.0, 1.0]],
    "vols": [[0.6, 4.5, 4.5, 1.5], [1.1, 7.0, 6.5, 2.5], [2.8, 12.0, 9.0, 5.0]],
    "corr": [[[1, -0.7, 0.3, -0.2], [-0.7, 1, -0.2, 0.2], [0.3, -0.2, 1, -0.3], [-0.2, 0.2, -0.3, 1]],
             [[1, -0.75, 0.25, -0.3], [-0.75, 1, -0.2, 0.3], [0.25, -0.2, 1, -0.3], [-0.3, 0.3, -0.3, 1]],
             [[1, -0.8, 0.45, -0.5], [-0.8, 1, -0.4, 0.45], [0.45, -0.4, 1, -0.4], [-0.5, 0.45, -0.4, 1]]],
}


def synthetic_panel(n_days: int = 6000, seed: int = 7, start: str = "2000-01-03") -> tuple[pd.DataFrame, np.ndarray]:
    from ..markov import simulate
    rng = np.random.default_rng(seed)
    A = np.asarray(SYNTHETIC_TRUTH["transmat"])
    states = simulate(A, n_days, pi0=[1.0, 0.0, 0.0], rng=rng)
    X = np.empty((n_days, 4))
    for k in range(3):
        idx = np.flatnonzero(states == k)
        sd = np.asarray(SYNTHETIC_TRUTH["vols"][k])
        C = np.asarray(SYNTHETIC_TRUTH["corr"][k]) * np.outer(sd, sd)
        X[idx] = rng.multivariate_normal(SYNTHETIC_TRUTH["means"][k], C, size=len(idx))
    dates = pd.bdate_range(start, periods=n_days)
    P = pd.DataFrame(X, index=dates, columns=["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"])
    P.index.name = "date"
    P["SPY"] = 100.0 * np.exp(np.cumsum(P["SPY_ret"]) / 100.0)
    P["VIX"] = 18.0 * np.exp(np.cumsum(P["VIX_dlog"] - P["VIX_dlog"].mean()) / 100.0)
    P["UST10Y"] = 4.0 + np.cumsum(P["UST10Y_bp"]) / 100.0
    P["BAA10Y"] = 2.0 + np.cumsum(P["BAA10Y_bp"] - P["BAA10Y_bp"].mean()) / 100.0
    # a bond and cash leg for portfolio tests: duration-7 bond return from yield changes
    P["IEF_ret"] = 4.0 / 252.0 - 7.0 * P["UST10Y_bp"] / 100.0 + rng.normal(0, 0.05, n_days)
    P["cash_ret"] = 2.0 / 252.0
    P["rv21"] = np.sqrt(252.0 / 21.0 * (P["SPY_ret"] ** 2).rolling(21, min_periods=21).sum())
    return P, states
