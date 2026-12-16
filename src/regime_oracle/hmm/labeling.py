"""Describe and name the regimes a model found - after estimation, from their measured characteristics.

The model never sees labels such as "bull" or "crisis": it finds K statistical states. Each state is then profiled
with probability-weighted statistics of descriptive series (equity returns, volatility, yields, credit spreads,
dollar, oil, ...) and apply a transparent rule table to name it. The rule that fired and the numbers behind it are
returned with every label so a reader can disagree with the name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["profile_regimes", "label_regimes", "LABEL_RULES", "VOL_BANDS"]

ANN = 252.0

# Volatility tiers (annualised equity volatility, %). The stress tiers start at the pre-registered stress threshold
# (research.specs.STRESS_VOL_ANN = 25%), so a name that sounds like stress always belongs to a state that counts in
# the stress probability. (Revised 2026-12-07: the first table used 20% and 30% cut-offs, so a 23%-volatility state
# could be called "Credit stress" while contributing nothing to the stress probability.)
VOL_BANDS = {"calm": 13.0, "elevated": 21.0, "stress": 25.0, "crisis": 40.0}
SHORT_SPELL_DAYS = 3.0      # expected stay below this: the name says "(N-day spells)"

LABEL_RULES = [
    ("Liquidity crisis", "equity vol >= 40%, mean < 0, credit spreads widening > 100 bp/yr"),
    ("Crash / risk-off", "equity vol >= 40%, mean < 0"),
    ("Volatile rebound", "equity vol >= 40%, mean >= 0"),
    ("Credit stress", "equity vol 25-40%, mean < 0, credit spreads widening"),
    ("Risk-off", "equity vol 25-40%, mean < 0"),
    ("Volatile recovery", "equity vol 25-40%, mean >= 0"),
    ("Recovery", "equity vol 21-25%, mean >= 0, credit spreads tightening"),
    ("Choppy advance", "equity vol 21-25%, mean >= 0"),
    ("Choppy, credit widening", "equity vol 21-25%, mean < 0, credit spreads widening"),
    ("Choppy decline", "equity vol 21-25%, mean < 0"),
    ("Inflation / rates shock", "equity vol 13-21%, 10y yield rising > 50 bp/yr, stocks fall when yields rise"),
    ("Momentum-driven rally", "equity vol 13-21%, mean > 15%/yr"),
    ("Normal / transitional", "equity vol 13-21%"),
    ("Low-volatility expansion", "equity vol < 13%, mean >= 0"),
    ("Quiet drift lower", "equity vol < 13%, mean < 0"),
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


def _base_name(p: dict) -> str:
    vol = p.get("equity_vol_ann", np.nan)
    mu = p.get("equity_mean_ann", np.nan)
    cred = p.get("credit_mean_ann", 0.0)
    y10 = p.get("y10_mean_ann", 0.0)
    c_eq_y = p.get("corr_equity_y10", np.nan)
    cred = 0.0 if not np.isfinite(cred) else cred
    y10 = 0.0 if not np.isfinite(y10) else y10
    b = VOL_BANDS
    if vol >= b["crisis"]:
        return ("Liquidity crisis" if cred > 100 else "Crash / risk-off") if mu < 0 else "Volatile rebound"
    if vol >= b["stress"]:
        return ("Credit stress" if cred > 0 else "Risk-off") if mu < 0 else "Volatile recovery"
    if vol >= b["elevated"]:
        if mu >= 0:
            return "Recovery" if cred < 0 else "Choppy advance"
        return "Choppy, credit widening" if cred > 0 else "Choppy decline"
    if vol >= b["calm"]:
        if y10 > 50 and np.isfinite(c_eq_y) and c_eq_y < 0:
            return "Inflation / rates shock"
        return "Momentum-driven rally" if mu > 15 else "Normal / transitional"
    return "Low-volatility expansion" if mu >= 0 else "Quiet drift lower"


def label_regimes(profiles: list[dict]) -> list[dict]:
    """Apply :data:`LABEL_RULES` (first match wins). When two states get the same name, each name carries its
    state's annualised equity volatility, e.g. "Normal / transitional (18% vol)" and "(19% vol)"; one decimal is
    used if the rounded values tie, the state number as a last resort. States with an expected stay under
    :data:`SHORT_SPELL_DAYS` days are marked "(N-day spells)"."""
    names = [_base_name(p) for p in profiles]
    vols = [p.get("equity_vol_ann", np.nan) for p in profiles]
    labels = list(names)
    for fmt in ("{:.0f}", "{:.1f}"):
        dup = {n for n in names if names.count(n) > 1}
        for i, n in enumerate(names):
            if n in dup and np.isfinite(vols[i]):
                labels[i] = f"{n} ({fmt.format(vols[i])}% vol)"
        if len(set(labels)) == len(labels):
            break
    if len(set(labels)) < len(labels):
        labels = [f"{l} [S{p['state']}]" if labels.count(l) > 1 else l for l, p in zip(labels, profiles)]
    # states the chain leaves almost at once are mixture components for unusual days, not lasting regimes
    for i, p in enumerate(profiles):
        dur = p.get("expected_duration_days", np.inf)
        if dur is not None and np.isfinite(dur) and dur < SHORT_SPELL_DAYS:
            tag = f"{max(1, int(round(dur)))}-day spells"
            labels[i] = labels[i][:-1] + f", {tag})" if labels[i].endswith(")") else f"{labels[i]} ({tag})"
    rules = dict(LABEL_RULES)
    return [{"state": p["state"], "label": l, "base_label": n, "rule": rules.get(n, "")}
            for p, l, n in zip(profiles, labels, names)]
