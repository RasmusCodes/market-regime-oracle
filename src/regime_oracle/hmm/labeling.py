"""Describe and name the regimes a model found - after estimation, from their measured characteristics.

The model never sees labels such as "bull" or "crisis": it finds K statistical states. We then profile each state
with probability-weighted statistics of descriptive series (equity returns, volatility, yields, credit spreads,
dollar, oil, ...) and apply a transparent rule table to name it. The rule that fired and the numbers behind it are
returned with every label so a reader can disagree with the name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["profile_regimes", "label_regimes", "LABEL_RULES"]

ANN = 252.0

LABEL_RULES = [
    ("Liquidity crisis", "equity vol >= 30% and mean < 0 and credit spreads widening > 100 bp/yr"),
    ("Crash / risk-off", "equity vol >= 30% and mean < 0"),
    ("Volatile recovery", "equity vol >= 30% and mean >= 0"),
    ("Credit stress", "equity vol 20-30%, mean < 0, credit spreads widening"),
    ("Risk-off", "equity vol 20-30%, mean < 0"),
    ("Recovery", "equity vol 20-30%, mean >= 0, credit spreads tightening"),
    ("High-volatility expansion", "equity vol 20-30%, mean >= 0"),
    ("Inflation / rates shock", "equity vol 13-20%, 10y yield rising > 50 bp/yr, stocks fall when yields rise"),
    ("Momentum-driven rally", "equity vol 13-20%, mean > 15%/yr"),
    ("Normal / transitional", "equity vol 13-20%"),
    ("Low-volatility expansion", "equity vol < 13% and mean >= 0"),
    ("Quiet drift lower", "equity vol < 13% and mean < 0"),
]


def _wstats(x, w):
    ok = ~np.isnan(x)
    x, w = x[ok], w[ok]
    sw = w.sum()
    if sw <= 0:
        return np.nan, np.nan
    m = (w * x).sum() / sw
    v = (w * (x - m) ** 2).sum() / sw
    return m, np.sqrt(v)


def _wcorr(x, y, w):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, w = x[ok], y[ok], w[ok]
    sw = w.sum()
    if sw <= 0:
        return np.nan
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    cov = (w * (x - mx) * (y - my)).sum() / sw
    vx, vy = (w * (x - mx) ** 2).sum() / sw, (w * (y - my) ** 2).sum() / sw
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


def profile_regimes(prob, descriptors: pd.DataFrame, transmat=None, units: dict | None = None,
                    corr_pairs=(("equity", "y10"), ("equity", "credit"), ("equity", "usd"))) -> list[dict]:
    """Per-state weighted statistics. ``prob``: (T, K) state probabilities (or an int path) aligned with
    ``descriptors`` rows. ``units`` maps a column to "return_pct" (annualised mean and vol in %) or
    "change" (annualised drift in the column's units per year and annualised sd)."""
    D = descriptors
    P = np.asarray(prob)
    if P.ndim == 1:
        P = np.eye(int(P.max()) + 1)[P]
    K = P.shape[1]
    units = units or {}
    out = []
    for k in range(K):
        w = P[:, k]
        row = {"state": k, "weight": float(w.mean()), "days": float(w.sum())}
        if transmat is not None:
            pkk = float(np.asarray(transmat)[k, k])
            row["persistence"] = pkk
            row["expected_duration_days"] = 1.0 / (1.0 - pkk) if pkk < 1 else np.inf
        for col in D.columns:
            m, s = _wstats(D[col].to_numpy(float), w)
            row[f"{col}_mean_ann"] = m * ANN
            row[f"{col}_vol_ann"] = s * np.sqrt(ANN)
        if "equity" in D.columns:
            mu, vol = row["equity_mean_ann"], row["equity_vol_ann"]
            row["equity_sharpe_like"] = mu / vol if vol > 0 else np.nan
        for a, b in corr_pairs:
            if a in D.columns and b in D.columns:
                row[f"corr_{a}_{b}"] = _wcorr(D[a].to_numpy(float), D[b].to_numpy(float), w)
        out.append(row)
    return out


def label_regimes(profiles: list[dict]) -> list[dict]:
    """Apply :data:`LABEL_RULES` (first match wins) and de-duplicate names with ordinal suffixes."""
    names = []
    for p in profiles:
        vol = p.get("equity_vol_ann", np.nan)
        mu = p.get("equity_mean_ann", np.nan)
        cred = p.get("credit_mean_ann", 0.0)
        y10 = p.get("y10_mean_ann", 0.0)
        c_eq_y = p.get("corr_equity_y10", np.nan)
        cred = 0.0 if not np.isfinite(cred) else cred
        y10 = 0.0 if not np.isfinite(y10) else y10
        if vol >= 30:
            name = ("Liquidity crisis" if (mu < 0 and cred > 100) else "Crash / risk-off") if mu < 0 else "Volatile recovery"
        elif vol >= 20:
            if mu < 0:
                name = "Credit stress" if cred > 0 else "Risk-off"
            else:
                name = "Recovery" if cred < 0 else "High-volatility expansion"
        elif vol >= 13:
            if y10 > 50 and np.isfinite(c_eq_y) and c_eq_y < 0:
                name = "Inflation / rates shock"
            elif mu > 15:
                name = "Momentum-driven rally"
            else:
                name = "Normal / transitional"
        else:
            name = "Low-volatility expansion" if mu >= 0 else "Quiet drift lower"
        names.append(name)
    counts: dict = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    seen: dict = {}
    out = []
    rules = dict(LABEL_RULES)
    for p, n in zip(profiles, names):
        label = n
        if counts[n] > 1:
            seen[n] = seen.get(n, 0) + 1
            label = f"{n} ({seen[n]})"
        out.append({"state": p["state"], "label": label, "base_label": n, "rule": rules.get(n, "")})
    return out
