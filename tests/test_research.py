import numpy as np
import pandas as pd
import pytest

from regime_oracle.data import synthetic_panel
from regime_oracle.research import crisis, portfolio, stats
from regime_oracle.research.specs import get_spec
from regime_oracle.research.volforecast import ewma_forecast, realized_forward


def test_newey_west_matches_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    x = np.cumsum(rng.normal(size=500)) * 0.01 + rng.normal(size=500)
    se = stats.newey_west_se(x, lags=5)
    res = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    assert se == pytest.approx(float(res.bse[0]), rel=1e-8)


def test_ari_and_auc_match_sklearn(rng):
    skm = pytest.importorskip("sklearn.metrics")
    a = rng.integers(0, 3, 400)
    b = np.where(rng.random(400) < 0.7, a, rng.integers(0, 3, 400))
    assert stats.adjusted_rand_index(a, b) == pytest.approx(skm.adjusted_rand_score(a, b), abs=1e-12)
    s = rng.normal(size=300)
    y = (s + rng.normal(size=300) > 0).astype(int)
    assert stats.roc_auc(s, y) == pytest.approx(skm.roc_auc_score(y, s), abs=1e-12)


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_sharpe_bootstrap_detects_large_difference(rng):
    a = rng.normal(0.001, 0.01, 2000)
    b = rng.normal(0.0, 0.01, 2000)
    r = stats.sharpe_diff_bootstrap(a, b, n_boot=300, rng=0)
    assert r["diff"] > 0 and r["p"] < 0.05
    r0 = stats.sharpe_diff_bootstrap(b, b + rng.normal(0, 1e-4, 2000), n_boot=200, rng=0)
    assert r0["p"] > 0.05


def test_dm_test_sign():
    rng = np.random.default_rng(1)
    la = rng.normal(1.0, 0.5, 1000)
    lb = la + 0.2 + rng.normal(0, 0.1, 1000)
    t = stats.diebold_mariano(la, lb, h=1, alternative="less")
    assert t["mean_diff"] < 0 and t["p"] < 1e-6


def test_backtest_accounting():
    idx = pd.bdate_range("2020-01-01", periods=6)
    rets = pd.DataFrame({"SPY": [0.0, 0.01, -0.02, 0.03, 0.0, 0.01], "CASH": 0.0}, index=idx)
    tgt = pd.DataFrame({"SPY": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0], "CASH": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    bt = portfolio.backtest(tgt, rets, cost_bps=10.0, band=0.0, lag=1)
    # day 0: nothing; day 1: buy at close (decided day 0) -> cost 10 bp; day 2 earns -2%; day 3: sell (decided day 2)
    assert bt["gross"].iloc[1] == 0.0 and bt["turnover"].iloc[1] == pytest.approx(1.0)
    assert bt["gross"].iloc[2] == pytest.approx(-0.02)
    assert bt["turnover"].iloc[3] == pytest.approx(1.0) and bt["gross"].iloc[3] == pytest.approx(0.03)
    assert bt["gross"].iloc[4] == 0.0
    assert bt["net"].iloc[1] == pytest.approx(-0.001)


def test_mv_two_asset_matches_brute_force(rng):
    for _ in range(50):
        mu = rng.normal(0.0004, 0.0004, 2)
        L = rng.normal(size=(2, 2)) * 0.01
        S = L @ L.T + np.eye(2) * 1e-5
        w = portfolio.mv_two_asset(mu, S, 0.0001, gamma=5.0)
        grid = np.linspace(0, 1, 201)
        best = max(((a, b) for a in grid for b in grid if a + b <= 1 + 1e-12),
                   key=lambda ab: np.array(ab) @ (mu - 0.0001) - 2.5 * np.array(ab) @ S @ np.array(ab))
        f = lambda v: v @ (mu - 0.0001) - 2.5 * v @ S @ v  # noqa: E731
        assert f(w) >= f(np.array(best)) - 1e-10


def test_drawdown_episodes_and_timing():
    v = np.r_[np.linspace(100, 120, 50), np.linspace(119, 90, 30), np.linspace(91, 125, 60)]
    idx = pd.Series(v, index=pd.bdate_range("2020-01-01", periods=len(v)))
    eps = crisis.drawdown_episodes(idx, threshold=-0.15)
    assert len(eps) == 1
    e = eps[0]
    assert e["peak"] == idx.index[49] and e["trough"] == idx.index[79] and e["depth"] == pytest.approx(-0.25)
    sig = pd.Series(False, index=idx.index)
    sig.iloc[60:] = True
    t = crisis.signal_timing(eps, {"s": sig}, idx.index)
    assert t[0]["days_vs_peak"] == 11
    y = crisis.forward_drawdown_label(idx, horizon=20, threshold=-0.10)
    assert y.iloc[45] == 1.0 and y.iloc[0] == 0.0


def test_volforecast_helpers():
    r = pd.Series([1.0, -2.0, 0.5, 3.0, -1.0], index=pd.bdate_range("2020-01-01", periods=5))
    rv = realized_forward(r, 2)
    assert rv.iloc[0] == pytest.approx(4.0 + 0.25) and np.isnan(rv.iloc[-1])
    f = ewma_forecast(r, 5, init=2)
    assert (f > 0).all()


def test_spec_stress_mask_and_order(rng):
    P, s = synthetic_panel(3000, seed=2)
    spec = get_spec("CORE4-G3")
    X = P[["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"]].to_numpy() * np.array([1.0, 0.2, 0.2, 0.5])
    m = spec.make(n_init=2, seed=0).fit(X)
    spec.canonical_order(m)
    _, sd = spec.equity_moments(m)
    assert np.all(np.diff(sd) > 0)
    mask = spec.stress_mask(m)
    assert mask[-1] and not mask[0]
