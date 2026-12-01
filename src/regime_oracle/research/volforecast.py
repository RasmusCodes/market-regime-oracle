"""Volatility forecasts made at the close of day t for the sum of squared daily returns over t+1..t+h (%^2).

Baselines (every model re-estimated monthly on data before the re-estimation date):
  EWMA     RiskMetrics, lambda = 0.94
  HAR      log-HAR (Corsi 2009): log RV(t+1..t+h)/h on log daily, weekly, monthly realized variance
  GARCH    GARCH(1,1) with normal innovations (arch package, a trusted reference implementation)
  VIX      calibrated implied variance: log RV(t+1..t+h)/h regressed on log VIX^2 (raw VIX is a risk-neutral
           30-day measure and over-predicts on average)
The HMM forecast is :func:`regime_oracle.research.walkforward.variance_forecast`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = ["realized_forward", "ewma_forecast", "har_forecast", "har_level_forecast", "garch_forecast", "vix_forecast"]


def realized_forward(r: pd.Series, h: int) -> pd.Series:
    """RV_h(t) = sum_{j=1..h} r_{t+j}^2 (NaN when the window is incomplete)."""
    r2 = (r ** 2).to_numpy()
    out = np.full(len(r2), np.nan)
    c = np.r_[0.0, np.cumsum(np.nan_to_num(r2))]
    n_ok = np.r_[0, np.cumsum(~np.isnan(r2))]
    for t in range(len(r2) - h):
        if n_ok[t + h + 1] - n_ok[t + 1] == h:
            out[t] = c[t + h + 1] - c[t + 1]
    return pd.Series(out, index=r.index, name=f"rv_h{h}")


def ewma_forecast(r: pd.Series, h: int, lam: float = 0.94, init: int = 63) -> pd.Series:
    x = np.nan_to_num(r.to_numpy(float))
    s2 = np.empty(len(x))
    v = x[:init].var() if len(x) > init else x.var()
    for t in range(len(x)):
        v = lam * v + (1 - lam) * x[t] ** 2          # sigma^2_{t+1|t}
        s2[t] = v
    return pd.Series(h * s2, index=r.index, name=f"ewma_h{h}")


def _refit_points(index: pd.DatetimeIndex, start) -> list[int]:
    d = pd.Series(np.arange(len(index)), index=index)
    d = d[d.index >= pd.Timestamp(start)]
    return d.groupby(d.index.to_period("M")).first().to_numpy().astype(int).tolist()


def _har_design(r: pd.Series) -> pd.DataFrame:
    r2 = r ** 2
    return pd.DataFrame({"d": np.log(r2 + 1e-4), "w": np.log(r2.rolling(5).mean() + 1e-4),
                         "m": np.log(r2.rolling(22).mean() + 1e-4)}, index=r.index)


def _expanding_log_regression(Xdf: pd.DataFrame, y_log: pd.Series, h: int, start) -> pd.Series:
    """Fit y_log ~ X by OLS on rows whose target window ended before each monthly refit; forecast
    h * exp(fit + s^2/2) (lognormal bias correction)."""
    idx = Xdf.index
    pts = _refit_points(idx, start)
    out = pd.Series(np.nan, index=idx)
    Xv = np.column_stack([np.ones(len(idx)), Xdf.to_numpy(float)])
    yv = y_log.to_numpy(float)
    for i, p in enumerate(pts):
        end = pts[i + 1] if i + 1 < len(pts) else len(idx)
        use = np.arange(0, max(p - h, 0))               # target r_{t+1..t+h} fully observed before p
        ok = use[~np.isnan(yv[use]) & ~np.isnan(Xv[use]).any(axis=1)]
        if len(ok) < 250:
            continue
        beta, *_ = np.linalg.lstsq(Xv[ok], yv[ok], rcond=None)
        resid = yv[ok] - Xv[ok] @ beta
        s2 = resid.var()
        seg = np.arange(p, end)
        out.iloc[seg] = h * np.exp(Xv[seg] @ beta + 0.5 * s2)
    return out


def har_level_forecast(r: pd.Series, h: int, start) -> pd.Series:
    """HAR-RV in levels (Corsi 2009) with squared daily returns as the variance proxy: mean r^2 over t+1..t+h on
    r_t^2, the 5-day and the 22-day mean of r^2; OLS re-fitted monthly on data before each refit; forecasts floored
    at 5% of the training-sample mean (a level regression can go negative)."""
    rv = realized_forward(r, h) / h
    r2 = r ** 2
    X = pd.DataFrame({"d": r2, "w": r2.rolling(5).mean(), "m": r2.rolling(22).mean()}, index=r.index)
    idx = r.index
    pts = _refit_points(idx, start)
    out = pd.Series(np.nan, index=idx)
    Xv = np.column_stack([np.ones(len(idx)), X.to_numpy(float)])
    yv = rv.to_numpy(float)
    for i, p in enumerate(pts):
        end = pts[i + 1] if i + 1 < len(pts) else len(idx)
        use = np.arange(0, max(p - h, 0))
        ok = use[~np.isnan(yv[use]) & ~np.isnan(Xv[use]).any(axis=1)]
        if len(ok) < 250:
            continue
        beta, *_ = np.linalg.lstsq(Xv[ok], yv[ok], rcond=None)
        floor = 0.05 * yv[ok].mean()
        seg = np.arange(p, end)
        out.iloc[seg] = h * np.maximum(Xv[seg] @ beta, floor)
    return out.rename(f"har_h{h}")


def har_forecast(r: pd.Series, h: int, start) -> pd.Series:
    rv = realized_forward(r, h)
    y = np.log(rv / h + 1e-4)
    return _expanding_log_regression(_har_design(r), y, h, start).rename(f"har_h{h}")


def vix_forecast(r: pd.Series, vix: pd.Series, h: int, start) -> pd.Series:
    rv = realized_forward(r, h)
    y = np.log(rv / h + 1e-4)
    X = pd.DataFrame({"lv": np.log((vix / 100.0) ** 2 / 252.0 * 1e4)}, index=r.index)
    return _expanding_log_regression(X, y, h, start).rename(f"vix_h{h}")


def garch_forecast(r: pd.Series, hs=(1, 5, 21), start=None) -> dict:
    """GARCH(1,1) re-estimated at each monthly refit on data before it; within the month the conditional variance
    is filtered with fixed parameters. Returns {h: Series}."""
    from arch import arch_model
    x = r.dropna()
    idx = x.index
    pts = _refit_points(idx, start)
    out = {h: pd.Series(np.nan, index=r.index) for h in hs}
    H = max(hs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, p in enumerate(pts):
            end = pts[i + 1] if i + 1 < len(pts) else len(idx)
            if p < 500:
                continue
            am = arch_model(x.iloc[:p], mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            full = arch_model(x.iloc[:end], mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
            fx = full.fix(res.params)
            fc = fx.forecast(horizon=H, start=p, reindex=False)
            var = fc.variance.to_numpy()                 # rows t = p..end-1, columns t+1..t+H
            mean = float(res.params.get("mu", 0.0))
            for h in hs:
                vals = var[:, :h].sum(axis=1) + h * mean ** 2
                out[h].loc[idx[p:end]] = vals
    return {h: s.rename(f"garch_h{h}") for h, s in out.items()}
