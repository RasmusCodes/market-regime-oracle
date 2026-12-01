"""Point-in-time alignment: when was each observation first knowable?

A value observed for date d is not necessarily known on d. Each series carries an availability rule:

    same_day    closing values (prices, VIX, Treasury constant-maturity yields posted the same evening)
    next_day    values published the following business day (Moody's spreads via FRED)
    weekly_mon  weekly releases on Monday covering the previous week (Fed H.10 dollar index)
    weekly_wed  weekly releases on Wednesday covering the previous week (EIA spot prices, NFCI, STLFSI)
    none        dated after the fact (NBER recessions): descriptive use only, never a model input

:func:`asof_align` maps every observation to its availability date on the trading calendar and returns, for each
trading day t, the latest value whose availability date is <= t, with the observation date and its staleness.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["availability_dates", "asof_align", "RULES"]

RULES = ("same_day", "next_day", "weekly_mon", "weekly_wed", "none")


def availability_dates(obs_dates, rule: str, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day on which an observation dated ``obs_dates`` is known."""
    obs = pd.DatetimeIndex(pd.to_datetime(obs_dates)).normalize()
    if rule in ("same_day", "none"):
        target = obs
        side = "left"                     # first calendar day >= target
    elif rule == "next_day":
        target = obs
        side = "right"                    # first calendar day > obs date
    elif rule == "weekly_mon":
        target = obs + pd.to_timedelta(7 - obs.weekday, unit="D")           # Monday of the following week
        side = "left"
    elif rule == "weekly_wed":
        target = obs + pd.to_timedelta(7 - obs.weekday + 2, unit="D")       # Wednesday of the following week
        side = "left"
    else:
        raise ValueError(f"unknown availability rule {rule!r}")
    cal = np.asarray(calendar.values, dtype="datetime64[D]")
    tgt = np.asarray(target.values, dtype="datetime64[D]")
    idx = np.searchsorted(cal, tgt, side=side)
    out = np.full(len(tgt), np.datetime64("NaT"), dtype="datetime64[D]")
    ok = idx < len(cal)
    out[ok] = cal[idx[ok]]
    return pd.DatetimeIndex(out)


def asof_align(values: pd.Series, rule: str, calendar: pd.DatetimeIndex, max_stale_days: int | None = None) -> pd.DataFrame:
    """Latest known value on each trading day. Columns: value, obs_date, stale_days (calendar days between the
    trading day and the observation date of the value in use). Values staler than ``max_stale_days`` become NaN."""
    values = values.dropna().sort_index()
    avail = availability_dates(values.index, rule, calendar)
    df = pd.DataFrame({"avail": avail, "obs_date": values.index, "value": values.to_numpy()})
    df = df.dropna(subset=["avail"])
    # several observations can become known on the same day (weekly releases): keep the most recent observation
    df = df.sort_values(["avail", "obs_date"]).groupby("avail", as_index=True).last()
    out = df.reindex(calendar).ffill()
    out["stale_days"] = (calendar - pd.DatetimeIndex(out["obs_date"])).days.astype(float)
    if max_stale_days is not None:
        out.loc[out["stale_days"] > max_stale_days, "value"] = np.nan
    out.index.name = "date"
    return out[["value", "obs_date", "stale_days"]]
