"""Allocation backtests with an implementation lag, a no-trade band, transaction costs and turnover.

Timing: a target decided with information up to the close of day t is traded at the close of day t + lag
(lag = 1 by default) and earns returns from the following day. Costs: ``cost_bps`` per unit of turnover,
turnover = sum_i |w_target,i - w_drifted,i| on trade days. Positions drift with returns between trades; a trade
happens only when the drifted weights are further than ``band`` (sum of absolute deviations) from the target.

Strategies (weights over the risky assets; the remainder is cash):
  BH        100% equity
  STATIC    60% equity / 40% bonds
  VOLTGT    60/40 scaled to 10% annualised volatility with an EWMA (0.94) covariance, no leverage
  MOM       12-month time-series momentum: each sleeve kept if its trailing 252-day return beats cash
  R-RISK    equity 60% - 40% x Pr(stress | F_t); bonds 40%; cash the rest
  R-VOLTGT  60/40 scaled to 10% volatility using the HMM's predictive mixture covariance (21 days ahead)
  R-MV      mean-variance (risk aversion 5, long-only, no leverage) on the HMM's predictive mixture moments
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import annualised, sharpe
from .walkforward import WFRun, horizon_state_weights

__all__ = ["backtest", "baseline_targets", "regime_targets", "mixture_moments", "mv_two_asset", "summarize"]


def backtest(target: pd.DataFrame, rets: pd.DataFrame, cost_bps: float = 5.0, band: float = 0.05,
             lag: int = 1) -> pd.DataFrame:
    """target, rets: same index/columns (columns = assets incl. 'CASH'; rets are simple daily returns). Rows of
    ``target`` with NaN mean "no new decision" (the previous target stays in force)."""
    tgt = target.reindex(rets.index).ffill().to_numpy(float)
    R = np.nan_to_num(rets.to_numpy(float))
    T, n = R.shape
    c = cost_bps / 1e4
    traded = np.array([col != "CASH" for col in rets.columns])   # moving money into or out of cash is free
    w = np.zeros(n)
    have_pos = False
    out = np.zeros((T, 4))                               # gross, cost, turnover, net
    W = np.zeros((T, n))
    for i in range(T):
        g = float(w @ R[i]) if have_pos else 0.0
        if have_pos:
            w = w * (1.0 + R[i]) / (1.0 + g)
        cost = turnover = 0.0
        j = i - lag
        if j >= 0 and not np.isnan(tgt[j]).any():
            dev = np.abs(tgt[j] - w)[traded].sum() if have_pos else np.abs(tgt[j])[traded].sum()
            if not have_pos or dev > band:
                turnover = dev
                cost = turnover * c
                w = tgt[j].copy()
                have_pos = True
        out[i] = (g, cost, turnover, (1.0 + g) * (1.0 - cost) - 1.0)
        W[i] = w
    df = pd.DataFrame(out, index=rets.index, columns=["gross", "cost", "turnover", "net"])
    for k, col in enumerate(rets.columns):
        df[f"w_{col}"] = W[:, k]
    return df


def _ewma_cov(R: np.ndarray, lam: float = 0.94, init: int = 63) -> np.ndarray:
    T, n = R.shape
    S = np.cov(np.nan_to_num(R[:init]).T) if T > init else np.eye(n) * 1e-4
    out = np.empty((T, n, n))
    for t in range(T):
        x = np.nan_to_num(R[t])
        S = lam * S + (1 - lam) * np.outer(x, x)
        out[t] = S
    return out


def baseline_targets(rets: pd.DataFrame, equity: str, bond: str | None, vol_target: float = 0.10,
                     w_eq: float = 0.6) -> dict:
    """Targets for BH, STATIC, VOLTGT and MOM. ``rets`` columns: equity, [bond], CASH."""
    idx = rets.index
    cols = list(rets.columns)
    risky = [equity] + ([bond] if bond else [])
    base = np.zeros(len(cols))
    base[cols.index(equity)] = w_eq
    if bond:
        base[cols.index(bond)] = 1.0 - w_eq
    else:
        base[cols.index("CASH")] = 1.0 - w_eq
    T = len(idx)
    bh = np.zeros((T, len(cols)))
    bh[:, cols.index(equity)] = 1.0
    static = np.tile(base, (T, 1))
    # volatility target on the static mix
    R = rets[risky].to_numpy(float)
    S = _ewma_cov(R)
    wr = np.array([base[cols.index(a)] for a in risky])
    sd = np.sqrt(np.einsum("i,tij,j->t", wr, S, wr)) * np.sqrt(252.0)
    scale = np.minimum(1.0, vol_target / np.maximum(sd, 1e-8))
    vt = np.zeros((T, len(cols)))
    for a, wa in zip(risky, wr):
        vt[:, cols.index(a)] = wa * scale
    vt[:, cols.index("CASH")] = 1.0 - vt.sum(axis=1)
    # momentum, decided on the first trading day of each month
    mom = np.full((T, len(cols)), np.nan)
    growth = (1.0 + rets.fillna(0.0)).cumprod()
    first = pd.Series(np.arange(T), index=idx).groupby(idx.to_period("M")).first().to_numpy()
    for t in first:
        if t < 252:
            continue
        w = np.zeros(len(cols))
        cash_ret = growth["CASH"].iloc[t] / growth["CASH"].iloc[t - 252] - 1.0
        for a in risky:
            a_ret = growth[a].iloc[t] / growth[a].iloc[t - 252] - 1.0
            w[cols.index(a)] = base[cols.index(a)] if a_ret > cash_ret else 0.0
        w[cols.index("CASH")] = 1.0 - w.sum()
        mom[t] = w
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)  # noqa: E731
    return {"BH": mk(bh), "STATIC": mk(static), "VOLTGT": mk(vt), "MOM": mk(mom)}


def mixture_moments(run: WFRun, h: int = 21) -> tuple[np.ndarray, np.ndarray, list]:
    """Predictive daily mean vector and covariance of the regime assets for t+1..t+h on every evaluated row."""
    filt = run.filtered()
    fid = run.fit_of_row()
    names = run.fits[0]["asset_names"]
    n = len(names)
    MU = np.full((len(filt), n), np.nan)
    COV = np.full((len(filt), n, n), np.nan)
    for f in run.fits:
        rows = np.flatnonzero(fid == f["fit_id"])
        if not len(rows):
            continue
        A = np.asarray(f["transmat"])
        m = np.asarray(f["asset_means"])                 # (K, n)
        C = np.asarray(f["asset_covs"])                  # (K, n, n)
        second = C + np.einsum("ki,kj->kij", m, m)
        for t in rows:
            q = horizon_state_weights(filt[t], A, h)
            mu = q @ m
            MU[t] = mu
            COV[t] = np.einsum("k,kij->ij", q, second) - np.outer(mu, mu)
    return MU, COV, names


def mv_two_asset(mu, S, rf: float, gamma: float = 5.0) -> np.ndarray:
    """argmax w'(mu - rf) - gamma/2 w'Sw  s.t. w >= 0, w1 + w2 <= 1 (exact: best feasible KKT candidate)."""
    ex = np.asarray(mu, float) - rf
    S = np.asarray(S, float)
    f = lambda w: w @ ex - 0.5 * gamma * w @ S @ w  # noqa: E731
    cands = [np.zeros(2)]
    try:
        w = np.linalg.solve(gamma * S, ex)
        cands.append(w)
    except np.linalg.LinAlgError:
        pass
    for i in range(2):
        w = np.zeros(2)
        w[i] = np.clip(ex[i] / (gamma * S[i, i]), 0.0, 1.0) if S[i, i] > 0 else 0.0
        cands.append(w)
    # budget binding: w1 = a, w2 = 1 - a
    d = np.array([1.0, -1.0])
    e = np.array([0.0, 1.0])
    denom = gamma * d @ S @ d
    if denom > 0:
        a = np.clip((d @ ex - gamma * d @ S @ e) / denom, 0.0, 1.0)
        cands.append(np.array([a, 1.0 - a]))
    feas = [w for w in cands if np.all(w >= -1e-12) and w.sum() <= 1.0 + 1e-12]
    return max(feas, key=f)


def regime_targets(run: WFRun, rets: pd.DataFrame, equity: str, bond: str | None, w_eq: float = 0.6,
                   cut: float = 0.4, vol_target: float = 0.10, gamma: float = 5.0, h: int = 21) -> dict:
    """R-RISK, R-VOLTGT and R-MV targets on the walk-forward rows (decided at each close with F_t only)."""
    idx = run.frame.index
    cols = list(rets.columns)
    T = len(idx)
    p = run.frame["stress_filt"].to_numpy()
    rr = np.zeros((T, len(cols)))
    rr[:, cols.index(equity)] = w_eq - cut * p
    if bond:
        rr[:, cols.index(bond)] = 1.0 - w_eq
    rr[:, cols.index("CASH")] = 1.0 - rr.sum(axis=1)
    out = {"R-RISK": pd.DataFrame(rr, index=idx, columns=cols)}
    if run.fits and "asset_means" in run.fits[0]:
        MU, COV, names = mixture_moments(run, h)
        risky = [equity] + ([bond] if bond else [])
        ii = [names.index(a) for a in risky]
        wr = np.array([w_eq] + ([1.0 - w_eq] if bond else []))
        vt = np.zeros((T, len(cols)))
        mv = np.zeros((T, len(cols)))
        rf = rets["CASH"].reindex(idx).fillna(0.0).to_numpy()
        for t in range(T):
            S = COV[t][np.ix_(ii, ii)]
            sd = np.sqrt(max(wr @ S @ wr, 1e-16)) * np.sqrt(252.0)
            s = min(1.0, vol_target / sd)
            for a, wa in zip(risky, wr):
                vt[t, cols.index(a)] = wa * s
            if bond:
                w = mv_two_asset(MU[t][ii], S, rf[t], gamma)
                mv[t, cols.index(equity)], mv[t, cols.index(bond)] = w
            else:
                ex = MU[t][ii][0] - rf[t]
                mv[t, cols.index(equity)] = np.clip(ex / (gamma * S[0, 0]), 0.0, 1.0)
        vt[:, cols.index("CASH")] = 1.0 - vt.sum(axis=1)
        mv[:, cols.index("CASH")] = 1.0 - mv.sum(axis=1)
        out["R-VOLTGT"] = pd.DataFrame(vt, index=idx, columns=cols)
        out["R-MV"] = pd.DataFrame(mv, index=idx, columns=cols)
    return out


def summarize(bt: pd.DataFrame, cash: pd.Series, start=None, end=None) -> dict:
    df = bt.loc[start:end] if (start or end) else bt
    cs = cash.reindex(df.index).fillna(0.0).to_numpy()
    net = df["net"].to_numpy()
    out = annualised(net)
    out["sharpe_excess"] = sharpe(net - cs)
    out["gross_sharpe_excess"] = sharpe(df["gross"].to_numpy() - cs)
    out["turnover_ann"] = float(df["turnover"].mean() * 252)
    out["cost_ann"] = float(df["cost"].mean() * 252)
    wcols = [c for c in df.columns if c.startswith("w_")]
    out["avg_weights"] = {c[2:]: float(df[c].mean()) for c in wcols}
    out["start"], out["end"] = str(df.index[0].date()), str(df.index[-1].date())
    return out
