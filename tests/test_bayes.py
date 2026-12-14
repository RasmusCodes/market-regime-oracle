import numpy as np
import pytest
from scipy import stats

from regime_oracle.hmm import (BayesianGaussianHMM, GaussianHMMPrior, effective_sample_size, forward, group_chains,
                               mvn_logpdf, sample_invwishart, split_rhat)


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


def test_log_prior_matches_scipy(rng):
    K, d = 3, 2
    X = rng.normal(size=(500, d)) @ np.array([[1.0, 0.0], [0.4, 0.8]])
    pr = GaussianHMMPrior.weakly_informative(X, kappa=5.0)
    pr.alpha_pi = 2.0
    A = np.vstack([rng.dirichlet(pr.alpha + pr.kappa * np.eye(K)[i]) for i in range(K)])
    pi = rng.dirichlet(np.full(K, pr.alpha_pi))
    means = rng.normal(size=(K, d))
    covs = np.stack([sample_invwishart(pr.nu0, pr.S0, rng) for _ in range(K)])
    ref = sum(stats.dirichlet(pr.alpha + pr.kappa * np.eye(K)[i]).logpdf(A[i]) for i in range(K))
    ref += stats.dirichlet(np.full(K, pr.alpha_pi)).logpdf(pi)
    ref += sum(stats.multivariate_normal(pr.m0, pr.V0).logpdf(means[k]) for k in range(K))
    ref += sum(stats.invwishart(df=pr.nu0, scale=pr.S0).logpdf(covs[k]) for k in range(K))
    assert pr.log_density(A, pi, means, covs) == pytest.approx(ref, rel=1e-10)
    # a stack of draws is scored draw by draw
    stack = pr.log_density(np.stack([A, A]), np.stack([pi, pi]), np.stack([means, means + 1]), np.stack([covs, covs]))
    assert stack.shape == (2,) and stack[0] == pytest.approx(ref, rel=1e-10) and stack[1] < stack[0] + 50


def test_recorded_log_posterior_scores_the_kept_draw(three_state_model, rng):
    X, _ = three_state_model.sample(400, rng)
    b = BayesianGaussianHMM(3, n_iter=41, burn=10, thin=3, n_chains=2, random_state=5).fit(X)
    D = b.draws
    for c in range(2):
        for j in (0, 4, D["A"].shape[1] - 1):                     # the last draw is scored after the final sweep
            A, pi, m, v = D["A"][c, j], D["pi"][c, j], D["means"][c, j], D["covs"][c, j]
            logb = np.column_stack([mvn_logpdf(X, m[k], v[k]) for k in range(3)])
            assert D["loglik"][c, j] == pytest.approx(forward(logb, A, pi).loglik, rel=1e-12)
            assert D["logpost"][c, j] == pytest.approx(b.log_posterior(X, A, pi, m, v), rel=1e-12)


def test_em_restart_chains_keep_the_other_seeds(three_state_model, rng):
    X, _ = three_state_model.sample(400, rng)
    one = BayesianGaussianHMM(3, n_iter=30, burn=10, thin=2, n_chains=1, random_state=8).fit(X)
    two = BayesianGaussianHMM(3, n_iter=30, burn=10, thin=2, n_chains=2, random_state=8, em_starts=1).fit(X)
    np.testing.assert_array_equal(one.draws["means"][0], two.draws["means"][0])
    assert two.start_kind_ == ["EM", "EM restart 1"] and len(two.alt_em_fits_) == 1
    with pytest.raises(ValueError):
        BayesianGaussianHMM(3, n_chains=2, em_starts=3)


def test_group_chains_separates_modes(rng):
    a = rng.normal(size=(6, 400))
    a[[1, 4]] += 6.0                                             # two chains sit in another mode
    lp = -rng.random((6, 400))
    lp[[1, 4]] += 30.0                                           # ... with higher posterior density
    groups = group_chains({"x": a, "y": rng.normal(size=(6, 400))}, lp)
    assert groups == [[1, 4], [0, 2, 3, 5]]
    assert group_chains({"x": rng.normal(size=(3, 400))}, np.zeros((3, 400))) == [[0, 1, 2]]
