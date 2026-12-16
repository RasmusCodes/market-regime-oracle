"""How stable are regimes across estimation windows?

For rolling windows (e.g. 10 years, moving one year at a time) K = 1..Kmax is fitted, the BIC choice is recorded, and the
parameters of a fixed-K model (in canonical, ascending-volatility order) and its Viterbi path are stored. Stability is then
measured by (a) the spread of state volatilities, means and persistence across windows, (b) the adjusted Rand
index between the paths two overlapping windows assign to their common days, and (c) the BIC-selected K.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .specs import ModelSpec, get_spec
from .stats import adjusted_rand_index

__all__ = ["window_fits", "overlap_ari"]


def window_fits(X: pd.DataFrame, features: str, window_years: int, step_years: int = 1, Ks=range(1, 7),
                main_K: int = 2, start=None, end=None, n_init: int = 3, seed: int = 0) -> list[dict]:
    X = X.dropna()
    first = pd.Timestamp(start) if start else X.index[0]
    last = pd.Timestamp(end) if end else X.index[-1]
    out = []
    y0 = first.year
    while True:
        w0 = pd.Timestamp(year=y0, month=1, day=1) if y0 > first.year else first
        w1 = pd.Timestamp(year=y0 + window_years, month=1, day=1) - pd.Timedelta(days=1)
        if w1 > last:
            break
        Xw = X.loc[w0:w1]
        if len(Xw) < 250 * window_years * 0.8:
            y0 += step_years
            continue
        row = {"start": str(Xw.index[0].date()), "end": str(Xw.index[-1].date()), "n": int(len(Xw)), "bic": {}}
        main = None
        for K in Ks:
            spec = get_spec(f"{features}-G{K}")
            m = spec.make(n_init=n_init, seed=seed).fit(Xw.to_numpy(float))
            ic = m.information_criteria(Xw.to_numpy(float))
            row["bic"][K] = ic["bic"]
            if K == main_K:
                main = (spec, m)
        row["k_bic"] = int(min(row["bic"], key=row["bic"].get))
        spec, m = main
        mu, sd = spec.equity_moments(m)
        row["eq_vol_ann"] = (sd * np.sqrt(252)).tolist()
        row["eq_mean_ann"] = (mu * 252).tolist()
        row["persistence"] = np.diag(m.transmat_).tolist()
        path, _ = m.decode(Xw.to_numpy(float))
        row["path"] = pd.Series(path, index=Xw.index)
        out.append(row)
        y0 += step_years
    return out


def overlap_ari(windows: list[dict], reference: pd.Series | None = None) -> list[dict]:
    rows = []
    for a, b in zip(windows[:-1], windows[1:]):
        common = a["path"].index.intersection(b["path"].index)
        if len(common) < 100:
            continue
        rows.append({"a": f"{a['start']}..{a['end']}", "b": f"{b['start']}..{b['end']}", "n": int(len(common)),
                     "ari": adjusted_rand_index(a["path"].loc[common], b["path"].loc[common]),
                     "agree_highvol": float(np.mean((a["path"].loc[common] == a["path"].max()) ==
                                                    (b["path"].loc[common] == b["path"].max())))})
    if reference is not None:
        for w in windows:
            common = w["path"].index.intersection(reference.index)
            rows.append({"a": f"{w['start']}..{w['end']}", "b": "full-sample", "n": int(len(common)),
                         "ari": adjusted_rand_index(w["path"].loc[common], reference.loc[common])})
    return rows
