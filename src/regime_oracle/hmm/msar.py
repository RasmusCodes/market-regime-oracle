"""Regime-switching autoregressive models.

Two classic specifications (derivations in docs/tutorial/07_markov_switching_ar.md):

1. MSI(AH)-AR(p), switching intercept (Krolzig 1997):
       y_t = c_{s_t} + sum_l phi_{s_t, l} y_{t-l} + sigma_{s_t} e_t
   Given the observed lags the regime only shifts a regression, so it is an HMM with
   :class:`~regime_oracle.hmm.emissions.AutoregressiveEmission` and is fitted by Baum-Welch.

2. MSM-AR(p), switching mean (Hamilton 1989):
       y_t - mu_{s_t} = sum_l phi_l (y_{t-l} - mu_{s_{t-l}}) + sigma e_t
   The density of y_t depends on s_t, ..., s_{t-p}, so the filter runs on the augmented state
   z_t = (s_t, s_{t-1}, ..., s_{t-p}) with K^(p+1) values; z can only move to tuples that share the overlapping
   regimes, with probability P[s_{t-1}, s_t]. This is Hamilton's filter. The parameters are found by direct
   numerical maximisation of the exact (conditional on the first p observations) log-likelihood.

Both condition on the first p observations; their likelihoods are comparable with statsmodels'
MarkovRegression / MarkovAutoregression (tests/test_compare_libraries.py).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import kernels
from .emissions import AutoregressiveEmission
from .model import HiddenMarkovModel

__all__ = ["lag_matrix", "MarkovSwitchingAR", "HamiltonMSM", "simulate_msi_ar"]


def lag_matrix(y, p: int) -> np.ndarray:
    """Rows [y_t, y_{t-1}, ..., y_{t-p}] for t = p..T-1 (shape (T-p, p+1))."""
    y = np.asarray(y, float).reshape(-1)
    T = len(y)
    return np.column_stack([y[p - l:T - l] for l in range(p + 1)])


class MarkovSwitchingAR:
    """Switching-intercept AR(p), estimated by EM. Probabilities refer to y[p:]."""

    def __init__(self, n_states: int = 2, order: int = 1, switching_ar: bool = True, switching_variance: bool = True,
                 min_var: float = 1e-8, **hmm_kwargs):
        self.K, self.p = int(n_states), int(order)
        hmm_kwargs.setdefault("order_by", None)
        self.hmm = HiddenMarkovModel(AutoregressiveEmission(n_states, order, switching_ar, switching_variance, min_var),
                                     **hmm_kwargs)

    def fit(self, y) -> "MarkovSwitchingAR":
        self.hmm.fit(lag_matrix(y, self.p))
        # canonical labels: ascending innovation variance, then intercept
        em = self.hmm.emission
        perm = np.lexsort((em.coef[:, 0], em.sigma2))
        self.hmm.permute(perm)
        return self

    @property
    def coef(self) -> np.ndarray:
        return self.hmm.emission.coef

    @property
    def sigma2(self) -> np.ndarray:
        return self.hmm.emission.sigma2

    @property
    def transmat(self) -> np.ndarray:
        return self.hmm.transmat_

    def loglik(self, y) -> float:
        return self.hmm.score(lag_matrix(y, self.p))

    def predict_proba(self, y, kind: str = "smoothed") -> np.ndarray:
        return self.hmm.predict_proba(lag_matrix(y, self.p), kind)

    def n_parameters(self) -> int:
        return self.hmm.n_parameters()


def simulate_msi_ar(coef, sigma2, A, T: int, rng=None, burn: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Simulate an MSI(AH)-AR(p) path. coef: (K, p+1) rows [c, phi_1..phi_p]."""
    from ..markov import simulate
    rng = np.random.default_rng(rng)
    coef = np.asarray(coef, float)
    K, p1 = coef.shape
    p = p1 - 1
    s = simulate(A, T + burn, rng=rng)
    y = np.zeros(T + burn)
    e = rng.standard_normal(T + burn)
    for t in range(T + burn):
        lags = np.array([y[t - l] if t - l >= 0 else 0.0 for l in range(1, p + 1)])
        y[t] = coef[s[t], 0] + coef[s[t], 1:] @ lags + np.sqrt(sigma2[s[t]]) * e[t]
    return y[burn:], s[burn:]


# ------------------------------------------------------------------------------------- Hamilton switching mean

@dataclass
class MSMParams:
    mu: np.ndarray        # (K,)
    phi: np.ndarray       # (p,)
    sigma2: float
    P: np.ndarray         # (K, K) transition matrix


class HamiltonMSM:
    """Hamilton (1989) Markov-switching mean AR(p) with K regimes, fitted by maximum likelihood."""

    def __init__(self, n_states: int = 2, order: int = 4):
        self.K, self.p = int(n_states), int(order)
        self.tuples = np.array(list(itertools.product(range(self.K), repeat=self.p + 1)))  # (K^(p+1), p+1)
        self.Kz = len(self.tuples)
        # tuple index lookup and allowed transitions z -> z' with z'[1:] == z[:-1]
        index = {tuple(z): i for i, z in enumerate(self.tuples)}
        self._src, self._dst, self._from, self._to = [], [], [], []
        for i, z in enumerate(self.tuples):
            for s_new in range(self.K):
                j = index[(s_new,) + tuple(z[:-1])]
                self._src.append(i)
                self._dst.append(j)
                self._from.append(z[0])
                self._to.append(s_new)
        self._src, self._dst = np.array(self._src), np.array(self._dst)
        self._from, self._to = np.array(self._from), np.array(self._to)
        self.params: MSMParams | None = None
        self.loglik_: float | None = None
        self.opt_result_ = None

    # augmented chain
    def augmented_transmat(self, P) -> np.ndarray:
        Az = np.zeros((self.Kz, self.Kz))
        Az[self._src, self._dst] = np.asarray(P)[self._from, self._to]
        return Az

    def augmented_initial(self, P) -> np.ndarray:
        """Stationary probability of the regime tuple (s_t, ..., s_{t-p}): pi(s_{t-p}) prod P transitions."""
        from ..markov import stationary_distribution
        P = np.asarray(P)
        pi = stationary_distribution(P)
        z = self.tuples
        prob = pi[z[:, -1]].copy()
        for l in range(self.p, 0, -1):            # from oldest to newest
            prob *= P[z[:, l], z[:, l - 1]]
        return prob / prob.sum()

    def log_emissions(self, y, params: MSMParams) -> np.ndarray:
        Xl = lag_matrix(y, self.p)                 # (T-p, p+1): y_t, y_{t-1}, ...
        mu_z = params.mu[self.tuples]              # (Kz, p+1): mu_{s_t}, mu_{s_{t-1}}, ...
        dev = Xl[:, None, :] - mu_z[None, :, :]    # (T-p, Kz, p+1)
        resid = dev[:, :, 0] - dev[:, :, 1:] @ params.phi
        return -0.5 * (np.log(2 * np.pi * params.sigma2) + resid ** 2 / params.sigma2)

    def loglik(self, y, params: MSMParams | None = None) -> float:
        params = params or self.params
        logb = self.log_emissions(y, params)
        return kernels.forward(logb, self.augmented_transmat(params.P), self.augmented_initial(params.P)).loglik

    def regime_probabilities(self, y, kind: str = "smoothed", params: MSMParams | None = None) -> np.ndarray:
        """Pr(s_t = k | ...) for t = p..T-1 (marginalising the augmented state)."""
        params = params or self.params
        logb = self.log_emissions(y, params)
        Az, pz = self.augmented_transmat(params.P), self.augmented_initial(params.P)
        if kind == "smoothed":
            g = kernels.posterior(logb, Az, pz).gamma
        else:
            fw = kernels.forward(logb, Az, pz)
            g = fw.filtered if kind == "filtered" else fw.predicted
        out = np.zeros((g.shape[0], self.K))
        for k in range(self.K):
            out[:, k] = g[:, self.tuples[:, 0] == k].sum(axis=1)
        return out

    # parameter vector <-> structured parameters
    def _unpack(self, theta) -> MSMParams:
        K, p = self.K, self.p
        mu = theta[:K]
        phi = theta[K:K + p]
        sigma2 = float(np.exp(theta[K + p]))
        logits = theta[K + p + 1:].reshape(K, K - 1)
        full = np.column_stack([logits, np.zeros(K)])        # last column is the reference category
        P = np.exp(full - logsumexp(full, axis=1, keepdims=True))
        return MSMParams(mu, phi, sigma2, P)

    def _pack(self, prm: MSMParams) -> np.ndarray:
        P = np.clip(np.asarray(prm.P, float), 1e-10, 1.0)
        logits = np.log(P[:, :-1]) - np.log(P[:, -1:])
        return np.r_[prm.mu, prm.phi, np.log(prm.sigma2), logits.reshape(-1)]

    def fit(self, y, starts: list[MSMParams] | None = None, n_random: int = 8, rng=None) -> "HamiltonMSM":
        """Maximise the log-likelihood with L-BFGS from several starting points (the surface is multimodal)."""
        y = np.asarray(y, float)
        rng = np.random.default_rng(rng)
        starts = list(starts or [])
        sd = y.std()
        qs = np.quantile(y, np.linspace(0.15, 0.85, self.K))
        for _ in range(n_random):
            mu0 = np.sort(qs + rng.normal(0, 0.3 * sd, self.K))
            P0 = np.full((self.K, self.K), 0.1 / max(self.K - 1, 1))
            np.fill_diagonal(P0, 0.9 if self.K > 1 else 1.0)
            P0 = 0.7 * P0 + 0.3 * rng.dirichlet(np.ones(self.K), size=self.K)
            P0 /= P0.sum(axis=1, keepdims=True)
            starts.append(MSMParams(mu0, rng.normal(0, 0.1, self.p), float(sd ** 2 * rng.uniform(0.3, 0.9)), P0))

        def nll(theta):
            try:
                v = -self.loglik(y, self._unpack(theta))
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                return 1e12
            return v if np.isfinite(v) else 1e12

        best = None
        for s0 in starts:
            res = minimize(nll, self._pack(s0), method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 40000})
            if best is None or res.fun < best.fun:
                best = res
        self.opt_result_ = best
        prm = self._unpack(best.x)
        order = np.argsort(prm.mu)                       # canonical: regime 0 has the lowest mean
        prm = MSMParams(prm.mu[order], prm.phi, prm.sigma2, prm.P[np.ix_(order, order)])
        self.params = prm
        self.loglik_ = -float(best.fun)
        return self

    def n_parameters(self) -> int:
        return self.K + self.p + 1 + self.K * (self.K - 1)
