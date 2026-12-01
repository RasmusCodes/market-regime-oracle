import numpy as np
import pytest

from regime_oracle.hmm import (AutoregressiveEmission, GaussianEmission, HiddenMarkovModel, MarkovSwitchingAR,
                               gaussian_hmm, gmm_hmm, information_criteria, lag_matrix, simulate_msi_ar)


def monotone(history, tol=1e-7):
    h = np.asarray(history)
    return np.all(np.diff(h) >= -tol * np.maximum(1.0, np.abs(h[1:])))


def test_em_recovers_three_state_model(three_state_model, rng):
    X, s = three_state_model.sample(8000, rng)
    m = gaussian_hmm(3, 1, n_init=4, random_state=1).fit(X)
    assert m.fit_info_.converged
    assert monotone(m.fit_info_.history)
    np.testing.assert_allclose(m.emission.means.ravel(), [0.06, 0.0, -0.25], atol=0.12)
    np.testing.assert_allclose(m.emission.covars.ravel(), [0.45, 1.2, 4.5], rtol=0.2)
    np.testing.assert_allclose(np.diag(m.transmat_), np.diag(three_state_model.transmat_), atol=0.02)
    # decoded path matches the truth most of the time
    assert np.mean(m.decode(X)[0] == s) > 0.8
    # canonical order: variances increase with the label
    assert np.all(np.diff(m.emission.covars.ravel()) > 0)


@pytest.mark.parametrize("cov", ["full", "diag"])
def test_em_multivariate_monotone_and_recovers(two_state_mv_model, rng, cov):
    X, s = two_state_mv_model.sample(5000, rng)
    m = gaussian_hmm(2, 2, covariance_type=cov, n_init=3, random_state=0).fit(X)
    assert monotone(m.fit_info_.history)
    np.testing.assert_allclose(m.emission.means, two_state_mv_model.emission.means, atol=0.15)
    if cov == "full":
        np.testing.assert_allclose(m.emission.covars, two_state_mv_model.emission.covars, atol=0.3)
    acc = max(np.mean(m.decode(X)[0] == s), np.mean(m.decode(X)[0] != s))
    assert acc > 0.9


def test_gmm_emission_em_monotone(three_state_model, rng):
    X, _ = three_state_model.sample(3000, rng)
    m = gmm_hmm(2, 1, n_mix=2, n_init=2, random_state=0, max_iter=150).fit(X)
    assert monotone(m.fit_info_.history)
    w = m.emission.weights
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    # a 2-state mixture model should fit at least as well as a 2-state Gaussian model on the same data
    g = gaussian_hmm(2, 1, n_init=2, random_state=0).fit(X)
    assert m.fit_info_.loglik > g.fit_info_.loglik - 1.0


def test_msi_ar_recovers_parameters(rng):
    coef = np.array([[0.05, 0.3], [-0.8, 0.1]])
    sigma2 = np.array([0.5, 2.0])
    A = np.array([[0.97, 0.03], [0.08, 0.92]])
    y, s = simulate_msi_ar(coef, sigma2, A, 20000, rng)
    m = MarkovSwitchingAR(2, 1, n_init=4, random_state=0).fit(y)
    assert monotone(m.hmm.fit_info_.history)
    np.testing.assert_allclose(m.coef, coef, atol=0.08)
    np.testing.assert_allclose(m.sigma2, sigma2, rtol=0.1)
    np.testing.assert_allclose(np.diag(m.transmat), np.diag(A), atol=0.02)


def test_shared_ar_coefficients_ecm_monotone(rng):
    coef = np.array([[0.4, 0.5], [-0.6, 0.5]])
    y, _ = simulate_msi_ar(coef, np.array([1.0, 1.0]), np.array([[0.95, 0.05], [0.1, 0.9]]), 3000, rng)
    m = MarkovSwitchingAR(2, 1, switching_ar=False, switching_variance=False, n_init=3, random_state=0).fit(y)
    assert monotone(m.hmm.fit_info_.history)
    assert m.coef[0, 1] == pytest.approx(m.coef[1, 1])
    assert m.coef[0, 1] == pytest.approx(0.5, abs=0.08)
    assert m.hmm.n_parameters() == 1 + 2 + 2 + 1 + 1       # free pi, A off-diagonals, 2 intercepts, 1 AR, 1 var


def test_roundtrip_and_parameter_count(three_state_model, rng):
    X, _ = three_state_model.sample(1000, rng)
    m = gaussian_hmm(3, 1, n_init=2, random_state=0).fit(X)
    m2 = HiddenMarkovModel.from_dict(m.to_dict())
    assert m2.score(X) == pytest.approx(m.score(X), rel=1e-12)
    assert m.n_parameters() == 2 + 6 + 3 + 3
    ic = m.information_criteria(X)
    assert ic["bic"] == pytest.approx(-2 * ic["loglik"] + 14 * np.log(1000))
    assert information_criteria(-10.0, 3, 100)["aic"] == pytest.approx(26.0)


def test_oos_loglik_is_score_difference(three_state_model, rng):
    X, _ = three_state_model.sample(1500, rng)
    m = gaussian_hmm(3, 1, n_init=1, random_state=0).fit(X[:1000])
    tot, terms = m.oos_loglik(X[:1000], X[1000:])
    assert len(terms) == 500
    assert tot == pytest.approx(m.score(X) - m.score(X[:1000]), rel=1e-10)


def test_sticky_prior_increases_persistence(three_state_model, rng):
    X, _ = three_state_model.sample(1500, rng)
    a = gaussian_hmm(3, 1, n_init=2, random_state=0).fit(X)
    b = gaussian_hmm(3, 1, n_init=2, random_state=0, sticky=500.0).fit(X)
    assert np.diag(b.transmat_).mean() > np.diag(a.transmat_).mean()
    assert monotone(b.fit_info_.history)


def test_multiple_sequences(three_state_model, rng):
    X1, _ = three_state_model.sample(800, rng)
    X2, _ = three_state_model.sample(700, rng)
    X = np.vstack([X1, X2])
    m = gaussian_hmm(3, 1, n_init=2, random_state=0).fit(X, lengths=[800, 700])
    assert m.score(X, lengths=[800, 700]) == pytest.approx(m.score(X1) + m.score(X2), rel=1e-12)


def test_fit_rejects_nan(three_state_model, rng):
    X, _ = three_state_model.sample(200, rng)
    X[5] = np.nan
    with pytest.raises(ValueError):
        gaussian_hmm(2, 1).fit(X)


def test_forecast_states_converges_to_stationary(three_state_model):
    f = three_state_model.forecast_states([1.0, 0.0, 0.0], 3000)
    np.testing.assert_allclose(f[-1], three_state_model.stationary(), atol=1e-10)


def test_autoregressive_regime_moments():
    em = AutoregressiveEmission(1, 1, coef=[[0.2, 0.5]], sigma2=[0.75])
    m, v = em.regime_moments()
    assert m[0] == pytest.approx(0.4)
    assert v[0] == pytest.approx(0.75 / (1 - 0.25))
    em2 = AutoregressiveEmission(1, 2, coef=[[0.0, 0.5, 0.2]], sigma2=[1.0])
    y = np.zeros(200_000)
    e = np.random.default_rng(0).standard_normal(len(y))
    for t in range(2, len(y)):
        y[t] = 0.5 * y[t - 1] + 0.2 * y[t - 2] + e[t]
    assert em2.regime_moments()[1][0] == pytest.approx(y[1000:].var(), rel=0.03)
    assert lag_matrix(np.arange(5.0), 2).tolist() == [[2, 1, 0], [3, 2, 1], [4, 3, 2]]


def test_gaussian_emission_nan_marginalisation():
    em = GaussianEmission(1, 2, "full", means=[[0.0, 1.0]], covars=[[[1.0, 0.5], [0.5, 2.0]]])
    from scipy.stats import norm
    lp = em.log_prob(np.array([[np.nan, 2.0], [0.3, np.nan], [np.nan, np.nan]]))
    assert lp[0, 0] == pytest.approx(norm.logpdf(2.0, 1.0, np.sqrt(2.0)))
    assert lp[1, 0] == pytest.approx(norm.logpdf(0.3, 0.0, 1.0))
    assert lp[2, 0] == 0.0
