import numpy as np
import pytest
from scipy import stats

from regime_oracle import markov


def random_chain(rng, K):
    P = rng.dirichlet(np.ones(K), size=K) + np.eye(K) * 2
    return P / P.sum(axis=1, keepdims=True)


def test_two_state_stationary_closed_form():
    p, q = 0.1, 0.3                       # leave 0 w.p. p, leave 1 w.p. q
    P = np.array([[1 - p, p], [q, 1 - q]])
    expected = np.array([q / (p + q), p / (p + q)])
    for method in ("linear", "eig", "power"):
        np.testing.assert_allclose(markov.stationary_distribution(P, method), expected, atol=1e-10)


def test_stationary_methods_agree_and_are_invariant(rng):
    for K in (2, 3, 5, 8):
        P = random_chain(rng, K)
        pis = [markov.stationary_distribution(P, m) for m in ("linear", "eig", "power")]
        for pi in pis:
            np.testing.assert_allclose(pi @ P, pi, atol=1e-10)
            np.testing.assert_allclose(pi, pis[0], atol=1e-9)


def test_n_step_converges_to_stationary(rng):
    P = random_chain(rng, 4)
    Pn = markov.n_step(P, 500)
    pi = markov.stationary_distribution(P)
    np.testing.assert_allclose(Pn, np.tile(pi, (4, 1)), atol=1e-10)
    np.testing.assert_allclose(markov.n_step(P, 7), markov.n_step(P, 3) @ markov.n_step(P, 4))


def test_durations_and_geometric_pmf():
    P = np.array([[0.95, 0.05], [0.2, 0.8]])
    np.testing.assert_allclose(markov.expected_durations(P), [20.0, 5.0])
    pmf = markov.duration_pmf(0.95, 2000)
    assert abs(pmf.sum() - 1) < 1e-12
    assert abs((np.arange(1, 2001) * pmf).sum() - 20.0) < 1e-6


def test_mean_first_passage_kac_and_monte_carlo(rng):
    P = np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
    M = markov.mean_first_passage_times(P)
    pi = markov.stationary_distribution(P)
    np.testing.assert_allclose(np.diag(M), 1 / pi)
    # Monte Carlo: hitting time of state 2 from state 0
    hits = []
    cdf = np.cumsum(P, axis=1)
    for _ in range(4000):
        s, n = 0, 0
        while True:
            s = int(np.searchsorted(cdf[s], rng.random(), side="right"))
            n += 1
            if s == 2:
                break
        hits.append(n)
    hits = np.asarray(hits)
    assert abs(hits.mean() - M[0, 2]) < 4 * hits.std() / np.sqrt(len(hits))
    # first-step analysis identity: M_ij = 1 + sum_{k != j} P_ik M_kj
    for j in range(3):
        for i in range(3):
            if i != j:
                rhs = 1 + sum(P[i, k] * M[k, j] for k in range(3) if k != j)
                assert abs(M[i, j] - rhs) < 1e-9


def test_spectral_gap_and_half_life():
    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    gap, eig = markov.spectral_gap(P)
    assert abs((1 - gap) - 0.6) < 1e-12           # lambda_2 = 1 - p - q
    assert abs(markov.mixing_half_life(P) - np.log(0.5) / np.log(0.6)) < 1e-12
    assert markov.is_reversible(P)


def test_entropy_rate_extremes():
    assert markov.entropy_rate(np.eye(3)[[1, 2, 0]]) == pytest.approx(0.0, abs=1e-12)
    assert markov.entropy_rate(np.full((4, 4), 0.25)) == pytest.approx(np.log(4))


def test_mle_recovers_transition_matrix(rng):
    P = np.array([[0.97, 0.02, 0.01], [0.05, 0.9, 0.05], [0.02, 0.08, 0.9]])
    s = markov.simulate(P, 60_000, rng=rng)
    fit = markov.fit_mle(s, 3)
    z = np.abs(fit.P - P) / fit.se
    assert np.nanmax(z) < 4.5
    np.testing.assert_allclose(fit.P.sum(axis=1), 1.0)


def test_sojourn_times_handmade():
    s = [0, 0, 1, 1, 1, 0, 2, 2, 0, 0, 0]
    out = markov.sojourn_times(s)
    assert out[0]["censored"].tolist() == [2, 3]
    assert out[0]["complete"].tolist() == [1]
    assert out[1]["complete"].tolist() == [3]
    assert out[2]["complete"].tolist() == [2]


def test_anderson_goodman_matches_scipy_rowwise(rng):
    P1 = np.array([[0.9, 0.1], [0.2, 0.8]])
    P2 = np.array([[0.8, 0.2], [0.3, 0.7]])
    N1 = markov.count_transitions(markov.simulate(P1, 3000, rng=rng), 2)
    N2 = markov.count_transitions(markov.simulate(P2, 3000, rng=rng), 2)
    ag = markov.anderson_goodman_test([N1, N2])
    pearson = sum(stats.chi2_contingency(np.vstack([N1[i], N2[i]]), correction=False)[0] for i in range(2))
    gtest = sum(stats.chi2_contingency(np.vstack([N1[i], N2[i]]), correction=False, lambda_="log-likelihood")[0]
                for i in range(2))
    assert ag["pearson"] == pytest.approx(pearson, rel=1e-10)
    assert ag["lr"] == pytest.approx(gtest, rel=1e-10)
    assert ag["df"] == 2 and ag["p_lr"] < 1e-6


def test_markov_order_test_matches_scipy(rng):
    s = markov.simulate(np.array([[0.9, 0.1], [0.4, 0.6]]), 2000, rng=rng)
    res = markov.markov_order_test(s, 2)
    ref = stats.chi2_contingency(markov.count_transitions(s, 2), correction=False, lambda_="log-likelihood")
    assert res["G"] == pytest.approx(ref[0], rel=1e-10)
    iid = rng.integers(0, 3, size=5000)
    assert markov.markov_order_test(iid, 3)["p_value"] > 0.001


def test_geometric_sojourn_test(rng):
    geo = rng.geometric(0.1, size=800)
    res = markov.geometric_sojourn_test(geo)
    assert res["p_value"] > 0.001
    assert abs(res["cv"] - res["cv_geom"]) < 0.15
    heavy = np.ceil(rng.pareto(1.5, size=800) * 5 + 1)
    assert markov.geometric_sojourn_test(heavy)["p_value"] < 1e-4
