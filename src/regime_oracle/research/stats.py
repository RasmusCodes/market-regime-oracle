"""Statistical tools for the experiments, from scratch (checked against statsmodels / scikit-learn in tests).

* Newey-West HAC standard error of a mean; Diebold-Mariano test (with the Harvey-Leybourne-Newbold correction)
* Politis-Romano stationary bootstrap; Sharpe ratio and its difference tests (bootstrap and Jobson-Korkie-Memmel)
* Holm step-down adjustment; adjusted Rand index; ROC AUC (Mann-Whitney); drawdown statistics
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["newey_west_se", "hac_mean_test", "diebold_mariano", "stationary_bootstrap_indices", "sharpe",
           "sharpe_diff_bootstrap", "jobson_korkie_memmel", "holm", "adjusted_rand_index", "roc_auc",
           "max_drawdown", "drawdown_series", "annualised", "qlike"]


def newey_west_se(x, lags: int | None = None) -> float:
    """HAC standard error of mean(x) with Bartlett weights 1 - l/(L+1); default L = floor(4 (n/100)^(2/9))."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(np.sqrt(max(s, 0.0) / n))


def hac_mean_test(x, lags: int | None = None, alternative: str = "greater") -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    se = newey_west_se(x, lags)
    t = x.mean() / se if se > 0 else np.nan
    p = stats.norm.sf(t) if alternative == "greater" else (stats.norm.cdf(t) if alternative == "less"
                                                             else 2 * stats.norm.sf(abs(t)))
    return {"mean": float(x.mean()), "se": se, "t": float(t), "p": float(p), "n": int(len(x))}


def diebold_mariano(loss_a, loss_b, h: int = 1, alternative: str = "less") -> dict:
    """DM test on d = loss_a - loss_b. alternative="less": forecast a is better (E d < 0). HAC variance with h - 1
    lags (the forecast errors of h-step forecasts are MA(h-1) under optimality) and the HLN small-sample factor."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    se = newey_west_se(d, lags=max(h - 1, 0))
    dm = d.mean() / se
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    if alternative == "less":
        p = stats.t.cdf(stat, df=n - 1)
    elif alternative == "greater":
        p = stats.t.sf(stat, df=n - 1)
    else:
        p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"mean_diff": float(d.mean()), "dm": float(stat), "p": float(p), "n": n, "h": h}


def stationary_bootstrap_indices(n: int, mean_block: float, rng) -> np.ndarray:
    """Politis and Romano (1994): blocks start at uniform positions and have geometric lengths (mean ``mean_block``),
    wrapping around the end, so the resampled series is stationary."""
    p = 1.0 / mean_block
    new_block = rng.random(n) < p
    new_block[0] = True
    begins = np.flatnonzero(new_block)              # positions where a new block starts
    block_id = np.cumsum(new_block) - 1
    offset = np.arange(n) - begins[block_id]        # position inside the block
    starts = rng.integers(n, size=len(begins))      # uniform start of each block in the original series
    return (starts[block_id] + offset) % n


def sharpe(r, periods: int = 252, rf=None) -> float:
    r = np.asarray(r, float)
    if rf is not None:
        r = r - np.asarray(rf, float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1)
    return float(np.sqrt(periods) * r.mean() / sd) if sd > 0 else np.nan


def sharpe_diff_bootstrap(ra, rb, n_boot: int = 2000, mean_block: float = 21.0, rng=None, periods: int = 252,
                          rf=None) -> dict:
    """H0: SR(a) <= SR(b). The joint (a, b) series is resampled with the stationary bootstrap; the p-value is the
    share of centred bootstrap differences at least as large as the observed difference."""
    rng = np.random.default_rng(rng)
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    ex = np.zeros_like(ra) if rf is None else np.asarray(rf, float)
    ok = ~(np.isnan(ra) | np.isnan(rb) | np.isnan(ex))
    xa, xb = ra[ok] - ex[ok], rb[ok] - ex[ok]
    n = len(xa)
    d_obs = sharpe(xa, periods) - sharpe(xb, periods)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = stationary_bootstrap_indices(n, mean_block, rng)
        diffs[b] = sharpe(xa[i], periods) - sharpe(xb[i], periods)
    p = float((1 + np.sum(diffs - d_obs >= d_obs)) / (1 + n_boot))
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    return {"sharpe_a": sharpe(xa, periods), "sharpe_b": sharpe(xb, periods), "diff": float(d_obs), "p": p,
            "ci90": [float(lo), float(hi)], "n": int(n), "n_boot": n_boot, "mean_block": mean_block}


def jobson_korkie_memmel(ra, rb, rf=None) -> dict:
    """Asymptotic test of equal Sharpe ratios for i.i.d. normal returns (Memmel 2003 correction). Reported as a
    cross-check only: daily strategy returns are neither i.i.d. nor normal."""
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    if rf is not None:
        ra, rb = ra - rf, rb - rf
    ok = ~(np.isnan(ra) | np.isnan(rb))
    ra, rb = ra[ok], rb[ok]
    n = len(ra)
    ma, mb, sa, sb = ra.mean(), rb.mean(), ra.std(ddof=1), rb.std(ddof=1)
    rho = np.corrcoef(ra, rb)[0, 1]
    # Memmel (2003): theta = [2 sa^2 sb^2 - 2 sa sb s_ab + 1/2 ma^2 sb^2 + 1/2 mb^2 sa^2 - ma mb s_ab^2/(sa sb)] / n
    s_ab = rho * sa * sb
    theta = (2 * sa ** 2 * sb ** 2 - 2 * sa * sb * s_ab + 0.5 * ma ** 2 * sb ** 2 + 0.5 * mb ** 2 * sa ** 2
             - ma * mb * s_ab ** 2 / (sa * sb)) / n
    z = (sb * ma - sa * mb) / np.sqrt(theta) if theta > 0 else np.nan
    return {"z": float(z), "p_one_sided": float(stats.norm.sf(z)), "n": n}


def holm(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def adjusted_rand_index(a, b) -> float:
    """Hubert and Arabie (1985) ARI from the contingency table: (sum C(n_ij,2) - E) / (max - E)."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(C, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_ij = comb(C).sum()
    sa, sb = comb(C.sum(axis=1)).sum(), comb(C.sum(axis=0)).sum()
    n2 = comb(C.sum())
    expected = sa * sb / n2 if n2 > 0 else 0.0
    mx = 0.5 * (sa + sb)
    return float((sum_ij - expected) / (mx - expected)) if mx != expected else 1.0


def roc_auc(scores, labels) -> float:
    """Probability that a random positive scores above a random negative (ties count 1/2) = Mann-Whitney U / (n1 n0)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels).astype(bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def drawdown_series(r) -> np.ndarray:
    """Drawdown of the wealth path of simple returns r (fractions)."""
    w = np.cumprod(1.0 + np.nan_to_num(np.asarray(r, float)))
    peak = np.maximum.accumulate(w)
    return w / peak - 1.0


def max_drawdown(r) -> float:
    return float(drawdown_series(r).min())


def annualised(r, periods: int = 252) -> dict:
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    n = len(r)
    growth = np.prod(1.0 + r)
    cagr = growth ** (periods / n) - 1.0 if n else np.nan
    vol = r.std(ddof=1) * np.sqrt(periods)
    mdd = max_drawdown(r)
    down = r[r < 0]
    sortino = (r.mean() * periods) / (np.sqrt((down ** 2).sum() / n) * np.sqrt(periods)) if len(down) else np.nan
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": sharpe(r, periods), "max_drawdown": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan, "sortino": float(sortino), "n": int(n)}


def qlike(realized, forecast) -> np.ndarray:
    """QLIKE loss RV/F - log(RV/F) - 1 (Patton 2011): robust to noise in the realized-variance proxy."""
    rv, f = np.asarray(realized, float), np.asarray(forecast, float)
    x = rv / f
    return x - np.log(x) - 1.0
