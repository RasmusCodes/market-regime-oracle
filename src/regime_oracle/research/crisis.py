"""Does the model see crises coming, or only recognise them?

Episodes are defined mechanically from the total-return index: a drawdown episode starts at a running peak, is
counted when the drawdown reaches ``threshold`` (default -15%), and ends when the index regains the peak (or the
sample ends). For each episode and each signal, the first day is recorded the signal fires in a window from
``lookback`` trading days before the peak to the trough, in trading days relative to (a) the peak and (b) the day
the drawdown first reached -10% (when a crisis is usually obvious). Negative = before.

Predictive check: label each day 1 if the index falls at least 10% below its current level within the next 63 trading
days; compare signals by ROC AUC with a moving-block bootstrap interval (overlapping labels).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import roc_auc

__all__ = ["drawdown_episodes", "signal_timing", "forward_drawdown_label", "auc_block_bootstrap",
           "auc_diff_block_bootstrap", "anticipation_count"]


def anticipation_count(timing_rows: list[dict], signal: str) -> dict:
    """Pre-registered criterion: a signal 'anticipates' an episode if it switches on after the start of the look-back
    window (it was off there) and no later than the peak. Returns counts over episodes."""
    rows = [r for r in timing_rows if r["signal"] == signal and r["covered"]]
    early = [r for r in rows if r["days_vs_peak"] is not None and r["days_vs_peak"] <= 0
             and not r["already_on_at_window_start"]]
    on_at_start = [r for r in rows if r["already_on_at_window_start"]]
    lags = [r["days_vs_peak"] for r in rows if r["days_vs_peak"] is not None and not r["already_on_at_window_start"]]
    lags10 = [r["days_vs_breach10"] for r in rows if r["days_vs_breach10"] is not None
              and not r["already_on_at_window_start"]]
    return {"signal": signal, "episodes": len(rows), "anticipated": len(early), "already_on": len(on_at_start),
            "never_on": sum(r["days_vs_peak"] is None for r in rows),
            "median_days_vs_peak": float(np.median(lags)) if lags else None,
            "median_days_vs_breach10": float(np.median(lags10)) if lags10 else None}


def drawdown_episodes(index: pd.Series, threshold: float = -0.15, recognise: float = -0.10) -> list[dict]:
    v = index.dropna()
    vals = v.to_numpy(float)
    dates = v.index
    eps = []
    i = 0
    n = len(vals)
    peak_i = 0
    while i < n:
        if vals[i] >= vals[peak_i]:
            peak_i = i
            i += 1
            continue
        dd = vals[i] / vals[peak_i] - 1.0
        if dd <= threshold:
            # episode: find recovery (first index after i with value >= peak) and trough before it
            rec = i
            while rec < n and vals[rec] < vals[peak_i]:
                rec += 1
            seg = slice(peak_i, rec if rec < n else n)
            trough_i = peak_i + int(np.argmin(vals[seg]))
            path = vals[peak_i:trough_i + 1] / vals[peak_i] - 1.0
            b10 = peak_i + int(np.argmax(path <= recognise))
            bthr = peak_i + int(np.argmax(path <= threshold))
            eps.append({"peak": dates[peak_i], "breach_10": dates[b10], "breach_thr": dates[bthr],
                        "trough": dates[trough_i], "recovery": dates[rec] if rec < n else None,
                        "depth": float(vals[trough_i] / vals[peak_i] - 1.0), "peak_pos": peak_i, "b10_pos": b10,
                        "trough_pos": trough_i, "recovered": rec < n})
            if rec >= n:
                break
            peak_i = rec
            i = rec + 1
            continue
        i += 1
    return eps


def signal_timing(episodes: list[dict], signals: dict, index_dates: pd.DatetimeIndex, lookback: int = 126) -> list[dict]:
    """signals: name -> boolean Series (True when the signal is on). Lead/lag in trading days (index_dates)."""
    pos = pd.Series(np.arange(len(index_dates)), index=index_dates)
    rows = []
    for e in episodes:
        lo = max(0, e["peak_pos"] - lookback)
        hi = e["trough_pos"]
        for name, s in signals.items():
            s = s.reindex(index_dates)
            window = s.iloc[lo:hi + 1]
            if window.isna().all():
                first = None
            else:
                on = window.fillna(False).to_numpy(bool)
                first = int(lo + np.argmax(on)) if on.any() else None
            rows.append({"peak": str(e["peak"].date()), "trough": str(e["trough"].date()),
                         "breach_10": str(e["breach_10"].date()), "depth": e["depth"], "signal": name,
                         "first_on": None if first is None else str(index_dates[first].date()),
                         "days_vs_peak": None if first is None else int(first - e["peak_pos"]),
                         "days_vs_breach10": None if first is None else int(first - e["b10_pos"]),
                         "already_on_at_window_start": bool(first == lo) if first is not None else False,
                         "covered": not window.isna().all()})
    return rows


def forward_drawdown_label(index: pd.Series, horizon: int = 63, threshold: float = -0.10) -> pd.Series:
    v = index.to_numpy(float)
    n = len(v)
    y = np.full(n, np.nan)
    for t in range(n - horizon):
        y[t] = float(np.nanmin(v[t + 1:t + horizon + 1]) / v[t] - 1.0 <= threshold)
    return pd.Series(y, index=index.index, name="fwd_dd")


def auc_diff_block_bootstrap(score_a: pd.Series, score_b: pd.Series, label: pd.Series, block: int = 63,
                             n_boot: int = 1000, rng=None) -> dict:
    """AUC(a) - AUC(b) on the same days, with a moving-block bootstrap: one-sided p-value for AUC(a) <= AUC(b)
    (share of centred bootstrap differences at least as large as the observed one) and a 90% interval."""
    rng = np.random.default_rng(rng)
    df = pd.concat([score_a, score_b, label], axis=1).dropna()
    a, b, y = (df.iloc[:, i].to_numpy(float) for i in range(3))
    n = len(y)
    d_obs = roc_auc(a, y) - roc_auc(b, y)
    nb = int(np.ceil(n / block))
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        d = roc_auc(a[idx], y[idx]) - roc_auc(b[idx], y[idx])
        if np.isfinite(d):
            boots.append(d)
    boots = np.asarray(boots)
    p = float((1 + np.sum(boots - d_obs >= d_obs)) / (1 + len(boots)))
    lo, hi = np.quantile(boots, [0.05, 0.95])
    return {"auc_diff": float(d_obs), "p_one_sided": p, "ci90": [float(lo), float(hi)], "n": int(n)}


def auc_block_bootstrap(score: pd.Series, label: pd.Series, block: int = 63, n_boot: int = 1000, rng=None) -> dict:
    """AUC and a 90% moving-block bootstrap interval (blocks of ``block`` consecutive days)."""
    rng = np.random.default_rng(rng)
    df = pd.concat([score, label], axis=1).dropna()
    s, y = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    n = len(s)
    auc = roc_auc(s, y)
    nb = int(np.ceil(n / block))
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        a = roc_auc(s[idx], y[idx])
        if np.isfinite(a):
            boots.append(a)
    lo, hi = np.quantile(boots, [0.05, 0.95]) if boots else (np.nan, np.nan)
    return {"auc": auc, "ci90": [float(lo), float(hi)], "n": int(n), "base_rate": float(y.mean())}
