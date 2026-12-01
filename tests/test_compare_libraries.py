"""The from-scratch engine against trusted libraries: hmmlearn (HMMs), statsmodels (Markov switching),
scikit-learn (k-means) and scipy (distributions)."""
import warnings

import numpy as np
import pytest

from regime_oracle.hmm import (AutoregressiveEmission, GaussianMixtureEmission, HamiltonMSM, HiddenMarkovModel,
                               gaussian_hmm, kernels, kmeans, lag_matrix)

hmmlearn = pytest.importorskip("hmmlearn.hmm")
sm = pytest.importorskip("statsmodels.api")


def _hl_gaussian(m, cov="full"):
    ref = hmmlearn.GaussianHMM(n_components=m.K, covariance_type=cov, init_params="", params="")
    ref.startprob_ = m.startprob_
    ref.transmat_ = m.transmat_
    ref.means_ = m.emission.means
    ref.covars_ = m.emission.covars
    return ref


@pytest.mark.parametrize("cov", ["full", "diag"])
def test_same_parameters_same_answers_as_hmmlearn(two_state_mv_model, rng, cov):
    X, _ = two_state_mv_model.sample(3000, rng)
    m = gaussian_hmm(2, 2, covariance_type=cov, n_init=2, random_state=0).fit(X)
    ref = _hl_gaussian(m, cov)
    assert m.score(X) == pytest.approx(ref.score(X), rel=1e-11)
    _, post = ref.score_samples(X)
    np.testing.assert_allclose(m.predict_proba(X), post, atol=1e-9)
    assert np.array_equal(m.decode(X)[0], ref.predict(X))


def test_fitted_optimum_matches_hmmlearn(three_state_model, rng):
    X, _ = three_state_model.sample(6000, rng)
    mine = gaussian_hmm(3, 1, n_init=5, random_state=0, min_covar=1e-10, tol=1e-10, max_iter=1000).fit(X)
    best = None
    for seed in range(5):
        r = hmmlearn.GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, tol=1e-8, random_state=seed,
                                 min_covar=1e-10).fit(X)
        if best is None or r.score(X) > best.score(X):
            best = r
    assert mine.fit_info_.loglik == pytest.approx(best.score(X), abs=0.05)
    order = np.argsort(best.covars_.ravel())
    np.testing.assert_allclose(mine.emission.means.ravel(), best.means_.ravel()[order], atol=5e-3)


def test_gmm_emission_matches_hmmlearn_gmmhmm(rng):
    K, M = 2, 2
    em = GaussianMixtureEmission(K, 1, M, "diag", weights=[[0.7, 0.3], [0.5, 0.5]],
                                 means=[[[0.1], [-0.3]], [[0.0], [0.5]]], covars=[[[0.5], [2.0]], [[1.0], [3.0]]])
    A = np.array([[0.95, 0.05], [0.1, 0.9]])
    m = HiddenMarkovModel(em, transmat=A, startprob=[0.5, 0.5], order_by=None)
    X, _ = m.sample(1500, rng)
    ref = hmmlearn.GMMHMM(n_components=K, n_mix=M, covariance_type="diag", init_params="", params="")
    ref.startprob_, ref.transmat_ = m.startprob_, A
    ref.weights_ = em.weights
    ref.means_ = em.means
    ref.covars_ = em.covars
    assert m.score(X) == pytest.approx(ref.score(X), rel=1e-11)


def test_hamilton_1989_replication():
    """Hamilton's (1989) US GNP model: switching mean, AR(4). Our MLE should equal statsmodels' and Table I."""
    try:
        from statsmodels.tsa.regime_switching.tests.test_markov_autoregression import rgnp
    except ImportError:  # pragma: no cover
        pytest.skip("statsmodels test data not installed")
    y = np.asarray(rgnp)
    mine = HamiltonMSM(2, 4).fit(y, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sm.tsa.MarkovAutoregression(y, k_regimes=2, order=4, switching_ar=False).fit(disp=False)
    p = np.asarray(ref.params)
    # statsmodels parameters: p[0->0], p[1->0], const[0], const[1], sigma2, ar.L1..L4
    from regime_oracle.hmm.msar import MSMParams
    P = np.array([[p[0], 1 - p[0]], [p[1], 1 - p[1]]])
    at_ref = mine.loglik(y, MSMParams(np.array([p[2], p[3]]), p[5:9], p[4], P))
    assert at_ref == pytest.approx(ref.llf, abs=1e-6)
    assert mine.loglik_ == pytest.approx(ref.llf, abs=1e-3)
    # Hamilton (1989), Table I: mu0 = -0.358, mu1 = 1.163, phi = (0.014, -0.058, -0.247, -0.213), sigma = 0.769,
    # p (expansion stays) = 0.904, q (recession stays) = 0.755
    np.testing.assert_allclose(mine.params.mu, [-0.358, 1.163], atol=0.01)
    np.testing.assert_allclose(mine.params.phi, [0.014, -0.058, -0.247, -0.213], atol=0.01)
    assert np.sqrt(mine.params.sigma2) == pytest.approx(0.769, abs=0.005)
    np.testing.assert_allclose(np.diag(mine.params.P), [0.755, 0.904], atol=0.005)


def test_msi_ar_likelihood_matches_statsmodels_markov_regression(rng):
    from regime_oracle.hmm import simulate_msi_ar
    y, _ = simulate_msi_ar(np.array([[0.1, 0.4], [-0.5, 0.2]]), np.array([0.6, 2.0]),
                           np.array([[0.95, 0.05], [0.1, 0.9]]), 800, rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.random.seed(0)
        mod = sm.tsa.MarkovRegression(y[1:], k_regimes=2, exog=y[:-1, None], switching_exog=True,
                                      switching_variance=True)
        ref = mod.fit(disp=False)
    p = np.asarray(ref.params)
    P = np.array([[p[0], 1 - p[0]], [p[1], 1 - p[1]]])
    em = AutoregressiveEmission(2, 1, coef=[[p[2], p[4]], [p[3], p[5]]], sigma2=[p[6], p[7]])
    pi0 = mod.initial_probabilities(p)
    ll = kernels.forward(em.log_prob(lag_matrix(y, 1)), P, pi0).loglik
    assert ll == pytest.approx(ref.llf, abs=1e-6)


def test_kmeans_matches_sklearn(rng):
    from sklearn.cluster import KMeans
    X = np.vstack([rng.normal(c, 0.5, size=(300, 2)) for c in ([0, 0], [3, 1], [-2, 4])])
    mine = kmeans(X, 3, rng=0, n_init=5, standardize=False)
    ref = KMeans(3, n_init=5, random_state=0).fit(X)
    assert mine.inertia == pytest.approx(ref.inertia_, rel=1e-6)
