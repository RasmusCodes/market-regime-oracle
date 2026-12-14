"""Build the point-in-time daily panel and the model feature sets.

Panel columns (trading days = SPY sessions from 1993; values as known at each close):
  <ID>              as-of price or level
  <ID>_ret          100 x log return of a price series (total return for adjusted ETFs)
  <ID>_dlog         100 x change in log level (VIX, dollar index, oil)
  <ID>_bp           change in a yield or spread, basis points
  <ID>_d            change in an index level (stress indices)
  <ID>_stale        calendar days since the observation in use was dated
  cash_ret          daily T-bill return (%), earned over (t-1, t] at the yield known at t-1
  rv21              21-day realized volatility of SPY (annualised %)
  sector_corr63     average pairwise 63-day correlation of the nine original sector SPDRs
  breadth200        share of those sectors trading above their 200-day moving average
  stock_bond_corr63 63-day correlation of SPY returns and 10-year yield changes
Derived columns use only rows up to t (rolling windows end at t).

Feature sets for the HMMs are in FEATURE_SETS: fixed scale factors (chosen before looking at any test data) put
every input on a unit-ish scale; nothing is standardised with sample moments, which would leak future information.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .pit import asof_align, availability_dates
from .store import DataStore, load_config

__all__ = ["build_daily_panel", "build_french_panel", "FEATURE_SETS", "feature_matrix", "column_licenses",
           "SECTORS9"]

SECTORS9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

FEATURE_SETS = {
    "EQ1": {"panel": "daily", "columns": ["SPY_ret"], "scale": [1.0],
            "description": "SPY daily log return (%)"},
    "CORE4": {"panel": "daily", "columns": ["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"],
              "scale": [1.0, 0.2, 0.2, 0.5],
              "description": "SPY return (%), VIX log change (%/5), 10-year yield change (bp/5), "
                             "Baa-Treasury spread change (bp/2, known next day)"},
    "MACRO7": {"panel": "daily", "columns": ["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp", "DXY_dlog", "USO_ret",
                                             "GLD_ret"],
               "scale": [1.0, 0.2, 0.2, 0.5, 2.0, 0.5, 1.0],
               "description": "CORE4 plus dollar index (%x2), oil ETF (%/2) and gold ETF (%) returns; from 2006"},
    # exploratory, added after the registered test (scales from pre-2013 standard deviations: 0.36 and 0.56)
    "BREADTH6": {"panel": "daily", "columns": ["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp", "EW_SPREAD",
                                               "SECTOR_LOGDISP"],
                 "scale": [1.0, 0.2, 0.2, 0.5, 3.0, 2.0],
                 "description": "CORE4 plus equal- minus cap-weighted S&P 500 return (RSP - SPY, %x3) and the log "
                                "cross-sectional sd of the nine sector SPDR returns (x2); from 2003-05"},
    "FF1": {"panel": "french", "columns": ["FF_MKT"], "scale": [1.0],
            "description": "US total stock market daily return (%), Fama-French, 1926 onwards"},
}

DESCRIPTOR_MAP = {"equity": "SPY_ret", "vix": "VIX_dlog", "y10": "UST10Y_bp", "credit": "BAA10Y_bp",
                  "usd": "DXY_dlog", "oil": "USO_ret", "gold": "GLD_ret"}


def _obs_series(store: DataStore, sid: str, spec: dict) -> pd.Series:
    df = store.load_raw(sid, spec["source"])
    if spec["source"] == "yahoo":
        s = pd.Series(df[spec.get("field", "adjclose")].to_numpy(float), index=pd.DatetimeIndex(df["date"]))
    elif spec["source"] == "fred":
        s = pd.Series(df["value"].to_numpy(float), index=pd.DatetimeIndex(df["date"]))
    elif spec["source"] == "french":
        v = df[spec["column"]].to_numpy(float)
        if spec.get("add_rf"):
            v = v + df["RF"].to_numpy(float)
        s = pd.Series(v, index=pd.DatetimeIndex(df["date"]))
    else:
        raise ValueError(spec["source"])
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def column_licenses(config: dict | None = None) -> dict:
    """license class of every panel column (derived columns inherit the strictest input)."""
    cfg = config or load_config()
    out = {}
    for sid, spec in cfg["series"].items():
        for suffix in ("", "_ret", "_dlog", "_bp", "_d", "_stale"):
            out[sid + suffix] = spec["license"]
    out.update({"cash_ret": "open", "rv21": "vendor", "sector_corr63": "vendor", "breadth200": "vendor",
                "stock_bond_corr63": "vendor", "SLOPE_10Y3M": "open", "SLOPE_10Y3M_bp": "open"})
    return out


def build_daily_panel(store: DataStore | None = None, config: dict | None = None, start: str = "1993-01-29") -> pd.DataFrame:
    store = store or DataStore()
    cfg = config or load_config()
    series = cfg["series"]
    cal_id = cfg.get("calendar_series", "SPY")
    cal = _obs_series(store, cal_id, series[cal_id]).index
    cal = pd.DatetimeIndex(cal[cal >= pd.Timestamp(start)])
    man = store.manifest()
    cols = {}
    for sid, spec in series.items():
        if sid not in man:
            continue
        obs = _obs_series(store, sid, spec)
        kind = spec["kind"]
        if kind == "return_pct":                      # returns are never carried forward
            cols[sid] = obs.reindex(cal)
            continue
        rule = spec.get("lag", "same_day")
        al = asof_align(obs, rule, cal, max_stale_days=10)
        v = al["value"]
        cols[sid] = v
        cols[f"{sid}_stale"] = al["stale_days"]
        if kind == "price":
            chg, name = 100.0 * np.log(v / v.shift(1)), f"{sid}_ret"
        elif kind == "level_log":
            chg, name = 100.0 * np.log(v / v.shift(1)), f"{sid}_dlog"
        elif spec.get("group") in ("rates", "credit"):
            chg, name = 100.0 * v.diff(), f"{sid}_bp"
        else:
            chg, name = v.diff(), f"{sid}_d"
        # after the last published observation became available, changes are UNKNOWN (publication lag at the end
        # of the sample), not zero; inside the history a missing observation (market holiday) is a zero change
        cutoff = availability_dates(obs.index[-1:], rule, cal)[0]
        if pd.notna(cutoff):
            chg = chg.where(chg.index <= cutoff)
        cols[name] = chg
    P = pd.DataFrame(cols, index=cal)
    P.index.name = "date"
    # cash: T-bill yield known at t-1 accrues over (t-1, t]
    if "TBILL3M" in P:
        y = P["TBILL3M"].shift(1)
        days = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0).clip(lower=1.0)
        P["cash_ret"] = 100.0 * ((1.0 + y / 100.0) ** (days / 365.0) - 1.0)
    if "UST10Y" in P and "UST3M" in P:
        P["SLOPE_10Y3M"] = P["UST10Y"] - P["UST3M"]
        P["SLOPE_10Y3M_bp"] = 100.0 * P["SLOPE_10Y3M"].diff()
    if "SPY_ret" in P:
        P["rv21"] = np.sqrt(252.0 / 21.0 * (P["SPY_ret"] ** 2).rolling(21, min_periods=21).sum())
    sec = [f"{s}_ret" for s in SECTORS9 if f"{s}_ret" in P]
    if len(sec) == 9:
        R = P[sec]
        corr = []
        for i in range(9):
            for j in range(i + 1, 9):
                corr.append(R.iloc[:, i].rolling(63, min_periods=63).corr(R.iloc[:, j]))
        P["sector_corr63"] = pd.concat(corr, axis=1).mean(axis=1, skipna=False)
        prices = P[SECTORS9]
        ma = prices.rolling(200, min_periods=200).mean()
        above = (prices > ma).astype(float).where(ma.notna())
        P["breadth200"] = above.mean(axis=1, skipna=False)
    if "SPY_ret" in P and "UST10Y_bp" in P:
        P["stock_bond_corr63"] = P["SPY_ret"].rolling(63, min_periods=63).corr(P["UST10Y_bp"])
    return P


def build_french_panel(store: DataStore | None = None, config: dict | None = None) -> pd.DataFrame:
    store = store or DataStore()
    cfg = config or load_config()
    spec = cfg["series"]["FF_MKT"]
    mkt = _obs_series(store, "FF_MKT", spec)
    rf = _obs_series(store, "FF_RF", cfg["series"]["FF_RF"])
    P = pd.DataFrame({"FF_MKT": mkt, "FF_RF": rf.reindex(mkt.index)})
    P.index.name = "date"
    P["FF_MKT_logret"] = 100.0 * np.log1p(P["FF_MKT"] / 100.0)
    P["rv21"] = np.sqrt(252.0 / 21.0 * (P["FF_MKT_logret"] ** 2).rolling(21, min_periods=21).sum())
    return P


def feature_matrix(panel: pd.DataFrame, name: str, start=None, end=None) -> pd.DataFrame:
    """Scaled model inputs for feature set ``name``; rows with any missing input are dropped (reported by caller)."""
    fs = FEATURE_SETS[name]
    cols = fs["columns"]
    if name == "BREADTH6":                       # derived from same-day closes, so as point-in-time as SPY itself
        sec = panel[[f"{s}_ret" for s in SECTORS9]]
        panel = panel.assign(EW_SPREAD=panel["RSP_ret"] - panel["SPY_ret"],
                             SECTOR_LOGDISP=np.log(sec.std(axis=1, ddof=1, skipna=False).clip(lower=1e-3)))
    X = panel[cols].copy()
    if name == "FF1":
        X["FF_MKT"] = panel["FF_MKT_logret"]
    X = X * np.asarray(fs["scale"], float)
    if start is not None:
        X = X[X.index >= pd.Timestamp(start)]
    if end is not None:
        X = X[X.index <= pd.Timestamp(end)]
    first = X.dropna().index.min()
    X = X[X.index >= first]
    return X


def describe_panel(panel: pd.DataFrame) -> str:
    rows = []
    for c in panel.columns:
        s = panel[c].dropna()
        if len(s):
            rows.append({"column": c, "first": str(s.index.min().date()), "last": str(s.index.max().date()),
                         "n": int(len(s))})
    return json.dumps(rows, indent=1)
