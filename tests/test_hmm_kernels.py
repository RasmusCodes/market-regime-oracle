import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from regime_oracle.hmm import kernels
from regime_oracle.hmm.online import fixed_lag_smoother


def brute_force(logb, A, pi):
    """Enumerate every state path: exact likelihood, marginals and pair marginals for tiny problems."""
    T, K = logb.shape
    with np.errstate(divide="ignore"):
        logA, logpi = np.log(A), np.log(pi)
    paths = np.array(list(itertools.product(range(K), repeat=T)))
    lp = logpi[paths[:, 0]] + logb[0, paths[:, 0]]
    for t in range(1, T):
        lp = lp + logA[paths[:, t - 1], paths[:, t]] + logb[t, paths[:, t]]
    ll = logsumexp(lp)
    w = np.exp(lp - ll)
    gamma = np.zeros((T, K))
    xi = np.zeros((K, K))
    for t in range(T):
        np.add.at(gamma[t], paths[:, t], w)
    for t in range(T - 1):
        np.add.at(xi, (paths[:, t], paths[:, t + 1]), w)
    best = paths[np.argmax(lp)]
    return ll, gamma, xi, best, lp.max()


@pytest.mark.parametrize("K", [2, 3])
def test_against_enumeration(rng, K):
    T = 7
    A = rng.dirichlet(np.ones(K), size=K)
    pi = rng.dirichlet(np.ones(K))
    logb = rng.normal(scale=2.0, size=(T, K))
    ll, gamma, xi, best, best_lp = brute_force(logb, A, pi)
    for fn in (kernels.posterior_reference, kernels.posterior, kernels.forward_backward_log):
        r = fn(logb, A, pi)
        assert r.loglik == pytest.approx(ll, abs=1e-10)
        np.testing.assert_allclose(r.gamma, gamma, atol=1e-12)
        np.testing.assert_allclose(r.xi_sum, xi, atol=1e-12)
    for fn in (kernels.viterbi_reference, kernels.viterbi):
        path, lp = fn(logb, A, pi)
        assert path.tolist() == best.tolist()
        assert lp == pytest.approx(best_lp, abs=1e-10)


def test_filter_definitions(rng):
    """Filtered = Pr(s_t | x_1..x_t): check against enumeration on the truncated sequence."""
    K, T = 3, 6
    A = rng.dirichlet(np.ones(K), size=K)
    pi = rng.dirichlet(np.ones(K))
    logb = rng.normal(size=(T, K))
    fw = kernels.forward(logb, A, pi)
    for t in range(T):
        _, g, *_ = brute_force(logb[:t + 1], A, pi)
        np.testing.assert_allclose(fw.filtered[t], g[t], atol=1e-12)
    np.testing.assert_allclose(fw.predicted[0], pi)
    np.testing.assert_allclose(fw.predicted[1:], fw.filtered[:-1] @ A, atol=1e-14)


def test_compiled_equals_reference_long(three_state_model, rng):
    X, _ = three_state_model.sample(4000, rng)
    logb = three_state_model.log_emissions(X)
    A, pi = three_state_model.transmat_, three_state_model.startprob_
    r1 = kernels.posterior_reference(logb, A, pi)
    r2 = kernels.posterior(logb, A, pi)
    assert r1.loglik == pytest.approx(r2.loglik, rel=1e-13)
    np.testing.assert_allclose(r1.gamma, r2.gamma, atol=1e-12)
    np.testing.assert_allclose(r1.xi_sum, r2.xi_sum, rtol=1e-10)
    r3 = kernels.forward_backward_log(logb, A, pi)
    np.testing.assert_allclose(r1.gamma, r3.gamma, atol=1e-9)
    p1, _ = kernels.viterbi_reference(logb, A, pi)
    p2, _ = kernels.viterbi(logb, A, pi)
    assert np.array_equal(p1, p2)


def test_log_space_fallback_on_impossible_observation():
    # state 1 cannot be reached from state 0 and x_1 is impossible in state 0 -> scaled pass underflows
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    pi = np.array([1.0, 0.0])
    logb = np.array([[0.0, 0.0], [-800.0, 0.0], [0.0, 0.0]])
    r = kernels.posterior(logb, A, pi)
    assert np.isfinite(r.loglik)
    assert r.loglik == pytest.approx(-800.0)


def test_ffbs_matches_smoothed_marginals(rng):
    K, T = 3, 5
    A = rng.dirichlet(np.ones(K) * 2, size=K)
    pi = rng.dirichlet(np.ones(K))
    logb = rng.normal(size=(T, K))
    r = kernels.posterior(logb, A, pi)
    counts = np.zeros((T, K))
    n = 20000
    for _ in range(n):
        s = kernels.ffbs(r.filtered, A, rng.random(T))
        counts[np.arange(T), s] += 1
    np.testing.assert_allclose(counts / n, r.gamma, atol=0.015)
    u = rng.random(T)
    assert np.array_equal(kernels.ffbs(r.filtered, A, u), kernels.ffbs_reference(r.filtered, A, u))


def test_time_varying_reduces_to_constant(three_state_model, rng):
    X, _ = three_state_model.sample(500, rng)
    logb = three_state_model.log_emissions(X)
    A, pi = three_state_model.transmat_, three_state_model.startprob_
    g, xi, ll = kernels.posterior_time_varying(logb, np.stack([A, A]), (np.arange(500) >= 250).astype(int), pi)
    r = kernels.posterior(logb, A, pi)
    assert ll == pytest.approx(r.loglik, rel=1e-12)
    np.testing.assert_allclose(g, r.gamma, atol=1e-12)
    np.testing.assert_allclose(xi.sum(axis=0), r.xi_sum, rtol=1e-10)


def test_fixed_lag_limits(three_state_model, rng):
    X, _ = three_state_model.sample(600, rng)
    filt = three_state_model.predict_proba(X, "filtered")
    smooth = three_state_model.predict_proba(X, "smoothed")
    np.testing.assert_allclose(fixed_lag_smoother(three_state_model, X, 0), filt, atol=1e-14)
    np.testing.assert_allclose(fixed_lag_smoother(three_state_model, X, 600), smooth, atol=1e-12)
    mid = fixed_lag_smoother(three_state_model, X, 5)
    # a 5-day lag is closer to the smoothed path than the filter is
    assert np.abs(mid - smooth).mean() < np.abs(filt - smooth).mean()


def test_missing_observation_propagates_prediction(three_state_model, rng):
    X, _ = three_state_model.sample(50, rng)
    X[20] = np.nan
    fw = three_state_model.forward(X)
    np.testing.assert_allclose(fw.filtered[20], fw.predicted[20], atol=1e-14)
    assert fw.logc[20] == pytest.approx(0.0)
