import numpy as np
import pytest
from scipy import stats

from regime_oracle.hmm import BayesianGaussianHMM, effective_sample_size, sample_invwishart, split_rhat


def test_invwishart_moments_match_scipy(rng):
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    nu = 9.0
    draws = np.stack([sample_invwishart(nu, S, rng) for _ in range(20000)])
    np.testing.assert_allclose(draws.mean(axis=0), S / (nu - 2 - 1), rtol=0.04)
    ref = stats.invwishart(df=nu, scale=S).rvs(size=20000, random_state=1)
    np.testing.assert_allclose(draws.var(axis=0), ref.var(axis=0), rtol=0.12)


def test_rhat_and_ess(rng):
    iid = rng.normal(size=(4, 2000))
    assert split_rhat(iid) == pytest.approx(1.0, abs=0.01)
    assert effective_sample_size(iid) == pytest.approx(8000, rel=0.15)
    shifted = iid + np.array([[0.0], [0.0], [0.0], [1.5]])
    assert split_rhat(shifted) > 1.1
    rho = 0.8
    x = np.zeros((4, 20000))
    e = rng.normal(size=x.shape)
    for t in range(1, x.shape[1]):
        x[:, t] = rho * x[:, t - 1] + e[:, t]
    expected = x.size * (1 - rho) / (1 + rho)
    assert effective_sample_size(x) == pytest.approx(expected, rel=0.2)


def test_gibbs_posterior_covers_truth(three_state_model, rng):
    X, _ = three_state_model.sample(2500, rng)
    b = BayesianGaussianHMM(3, n_iter=900, burn=300, thin=2, n_chains=2, random_state=3).fit(X)
    summ = {r["param"]: r for r in b.summary()}
    truth = {"A[0,0]": 0.98, "A[1,1]": 0.96, "A[2,2]": 0.95, "mean[2,0]": -0.25,
             "sd[0,0]": np.sqrt(0.45), "sd[1,0]": np.sqrt(1.2), "sd[2,0]": np.sqrt(4.5)}
    for name, val in truth.items():
        r = summ[name]
        width = r["q95"] - r["q05"]
        # inside a generously widened 90% interval (one dataset; exact coverage is checked by the validation script)
        assert r["q05"] - 0.5 * width <= val <= r["q95"] + 0.5 * width, (name, r)
        assert r["rhat"] < 1.1
    bands = b.filtered_bands(X[:300], n_draws=40, rng=0)
    assert bands["quantiles"]["q05"].shape == (300, 3)
    assert np.all(bands["quantiles"]["q05"] <= bands["quantiles"]["q95"] + 1e-12)
    pm = b.posterior_mean_model()
    assert np.isfinite(pm.score(X))
