"""Emission distributions p(x_t | s_t = k): Gaussian (univariate and multivariate, full or diagonal covariance),
Gaussian mixtures, and autoregressive Gaussian (for Markov-switching AR models).

Each emission supplies the E-step input (``log_prob``: T x K log densities) and the M-step (``m_step``: maximise
sum_t sum_k gamma_tk log p(x_t | k) given smoothed state probabilities gamma). The M-step formulas are derived in
docs/tutorial/06_emissions.md. Log densities skip missing (NaN) coordinates, which marginalises them out of a
Gaussian; fitting requires complete rows.
"""
from __future__ import annotations

import copy as _copy

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from .kmeans import kmeans

LOG2PI = float(np.log(2.0 * np.pi))

__all__ = ["Emission", "GaussianEmission", "GaussianMixtureEmission", "AutoregressiveEmission",
           "mvn_logpdf", "emission_from_dict"]


def _patterns(mask: np.ndarray):
    """Group rows by their pattern of observed coordinates."""
    if mask.all():
        return [(np.ones(mask.shape[1], bool), np.arange(mask.shape[0]))]
    pats, inv = np.unique(mask, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    return [(pats[i], np.flatnonzero(inv == i)) for i in range(len(pats))]


def mvn_logpdf(X, mean, cov) -> np.ndarray:
    """log N(x_t; mean, cov) for every row, by Cholesky factor L (cov = L L^T):
    log N = -1/2 [d log(2 pi) + 2 sum log L_ii + |L^-1 (x - mean)|^2]. NaN coordinates are marginalised out
    (the marginal of a Gaussian is the Gaussian of the observed sub-vector); all-NaN rows get log density 0."""
    X = np.atleast_2d(np.asarray(X, float))
    mean = np.asarray(mean, float)
    cov = np.atleast_2d(np.asarray(cov, float))
    out = np.zeros(X.shape[0])
    for pat, rows in _patterns(~np.isnan(X)):
        idx = np.flatnonzero(pat)
        if len(idx) == 0:
            continue
        L = np.linalg.cholesky(cov[np.ix_(idx, idx)])
        Z = solve_triangular(L, (X[np.ix_(rows, idx)] - mean[idx]).T, lower=True)
        out[rows] = -0.5 * (len(idx) * LOG2PI + 2.0 * np.log(np.diag(L)).sum() + (Z * Z).sum(axis=0))
    return out


def _diag_logpdf(X, mean, var) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, float))
    z = (X - mean) ** 2 / var + np.log(var) + LOG2PI
    return -0.5 * np.where(np.isnan(X), 0.0, z).sum(axis=1)


class Emission:
    """Interface. ``K`` states, ``d`` features."""
    kind = "base"

    def __init__(self, n_states: int, n_features: int):
        self.K = int(n_states)
        self.d = int(n_features)

    # E-step input
    def log_prob(self, X) -> np.ndarray:
        raise NotImplementedError

    # M-step
    def m_step(self, X, gamma) -> None:
        raise NotImplementedError

    def init_from_labels(self, X, labels, rng) -> None:
        raise NotImplementedError

    def n_parameters(self) -> int:
        raise NotImplementedError

    def permute(self, perm) -> None:
        raise NotImplementedError

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-state mean (K x d) and covariance (K x d x d) of x_t."""
        raise NotImplementedError

    def sample(self, k: int, rng, size: int = 1) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    def copy(self):
        return _copy.deepcopy(self)

    def log_prior(self) -> float:
        return 0.0


class GaussianEmission(Emission):
    """x_t | s_t = k ~ N(mu_k, Sigma_k). ``covariance_type`` "full" or "diag". ``min_covar`` is added to the
    diagonal in every M-step: without it the likelihood is unbounded (a state can collapse onto one point)."""
    kind = "gaussian"

    def __init__(self, n_states: int, n_features: int = 1, covariance_type: str = "full", min_covar: float = 1e-6,
                 means=None, covars=None):
        super().__init__(n_states, n_features)
        if covariance_type not in ("full", "diag"):
            raise ValueError("covariance_type must be 'full' or 'diag'")
        self.covariance_type = covariance_type
        self.min_covar = float(min_covar)
        self.means = None if means is None else np.asarray(means, float).reshape(self.K, self.d)
        if covars is None:
            self.covars = None
        elif covariance_type == "full":
            self.covars = np.asarray(covars, float).reshape(self.K, self.d, self.d)
        else:
            self.covars = np.asarray(covars, float).reshape(self.K, self.d)

    def full_covars(self) -> np.ndarray:
        if self.covariance_type == "full":
            return self.covars
        return np.stack([np.diag(c) for c in self.covars])

    def log_prob(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, self.d)
        out = np.empty((X.shape[0], self.K))
        for k in range(self.K):
            if self.covariance_type == "full":
                out[:, k] = mvn_logpdf(X, self.means[k], self.covars[k])
            else:
                out[:, k] = _diag_logpdf(X, self.means[k], self.covars[k])
        return out

    def _cov_from_weights(self, X, w, mean):
        # MAP update under the prior p(Sigma) ~ exp(-tr(min_covar * Sigma^-1) / 2):
        # Sigma = (sum_t w_t (x_t - mu)(x_t - mu)' + min_covar I) / sum_t w_t. Keeps EM monotone (in the penalised
        # objective) while bounding the likelihood when a state collapses onto a few points.
        D = X - mean
        n = w.sum()
        if self.covariance_type == "full":
            C = (w[:, None] * D).T @ D
            C = 0.5 * (C + C.T)
            C[np.diag_indices(self.d)] += self.min_covar
            return C / n
        return ((w[:, None] * D * D).sum(axis=0) + self.min_covar) / n

    def log_prior(self) -> float:
        if self.min_covar <= 0 or self.covars is None:
            return 0.0
        if self.covariance_type == "full":
            return float(-0.5 * self.min_covar * sum(np.trace(np.linalg.inv(C)) for C in self.covars))
        return float(-0.5 * self.min_covar * (1.0 / self.covars).sum())

    def m_step(self, X, gamma) -> None:
        X = np.asarray(X, float).reshape(-1, self.d)
        Nk = gamma.sum(axis=0)
        for k in range(self.K):
            if Nk[k] < 1e-8:                  # state never visited: keep its parameters
                continue
            w = gamma[:, k]
            self.means[k] = w @ X / Nk[k]
            self.covars[k] = self._cov_from_weights(X, w, self.means[k])

    def init_from_labels(self, X, labels, rng) -> None:
        X = np.asarray(X, float).reshape(-1, self.d)
        glob = np.cov(X.T).reshape(self.d, self.d) + self.min_covar * np.eye(self.d)
        self.means = np.empty((self.K, self.d))
        self.covars = np.empty((self.K, self.d, self.d)) if self.covariance_type == "full" else np.empty((self.K, self.d))
        for k in range(self.K):
            pts = X[labels == k]
            if len(pts) < self.d + 2:
                pts = X[rng.choice(len(X), size=max(self.d + 2, 10), replace=False)]
            self.means[k] = pts.mean(axis=0)
            C = np.cov(pts.T).reshape(self.d, self.d) + self.min_covar * np.eye(self.d)
            C = 0.7 * C + 0.3 * glob * (np.trace(C) / np.trace(glob))      # mild shrinkage for stability
            self.covars[k] = C if self.covariance_type == "full" else np.diag(C).copy()

    def n_parameters(self) -> int:
        cov = self.d * (self.d + 1) // 2 if self.covariance_type == "full" else self.d
        return self.K * (self.d + cov)

    def permute(self, perm) -> None:
        perm = np.asarray(perm)
        self.means = self.means[perm]
        self.covars = self.covars[perm]

    def moments(self):
        return self.means.copy(), self.full_covars().copy()

    def sample(self, k: int, rng, size: int = 1) -> np.ndarray:
        return rng.multivariate_normal(self.means[k], self.full_covars()[k], size=size)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "n_states": self.K, "n_features": self.d, "covariance_type": self.covariance_type,
                "min_covar": self.min_covar, "means": self.means.tolist(), "covars": self.covars.tolist()}


class GaussianMixtureEmission(Emission):
    """x_t | s_t = k ~ sum_m w_km N(mu_km, Sigma_km): fat tails and skew inside a regime. The M-step splits each
    state's responsibility gamma_tk across components (a nested EM): r_tkm = gamma_tk * w_km N_km(x_t) / p(x_t|k)."""
    kind = "gmm"

    def __init__(self, n_states: int, n_features: int = 1, n_mix: int = 2, covariance_type: str = "full",
                 min_covar: float = 1e-6, weights=None, means=None, covars=None):
        super().__init__(n_states, n_features)
        if covariance_type not in ("full", "diag"):
            raise ValueError("covariance_type must be 'full' or 'diag'")
        self.M = int(n_mix)
        self.covariance_type = covariance_type
        self.min_covar = float(min_covar)
        self.weights = None if weights is None else np.asarray(weights, float).reshape(self.K, self.M)
        self.means = None if means is None else np.asarray(means, float).reshape(self.K, self.M, self.d)
        if covars is None:
            self.covars = None
        elif covariance_type == "full":
            self.covars = np.asarray(covars, float).reshape(self.K, self.M, self.d, self.d)
        else:
            self.covars = np.asarray(covars, float).reshape(self.K, self.M, self.d)

    def _component_logp(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, self.d)
        out = np.empty((X.shape[0], self.K, self.M))
        with np.errstate(divide="ignore"):
            logw = np.log(self.weights)
        for k in range(self.K):
            for m in range(self.M):
                if self.covariance_type == "full":
                    lp = mvn_logpdf(X, self.means[k, m], self.covars[k, m])
                else:
                    lp = _diag_logpdf(X, self.means[k, m], self.covars[k, m])
                out[:, k, m] = logw[k, m] + lp
        return out

    def log_prob(self, X) -> np.ndarray:
        return logsumexp(self._component_logp(X), axis=2)

    def m_step(self, X, gamma) -> None:
        X = np.asarray(X, float).reshape(-1, self.d)
        comp = self._component_logp(X)
        resp = gamma[:, :, None] * np.exp(comp - logsumexp(comp, axis=2, keepdims=True))
        Nkm = resp.sum(axis=0)
        for k in range(self.K):
            if Nkm[k].sum() < 1e-8:
                continue
            self.weights[k] = np.maximum(Nkm[k], 1e-12) / np.maximum(Nkm[k], 1e-12).sum()
            for m in range(self.M):
                if Nkm[k, m] < 1e-8:
                    continue
                w = resp[:, k, m]
                mu = w @ X / Nkm[k, m]
                self.means[k, m] = mu
                D = X - mu
                if self.covariance_type == "full":
                    C = (w[:, None] * D).T @ D
                    C = 0.5 * (C + C.T)
                    C[np.diag_indices(self.d)] += self.min_covar
                    self.covars[k, m] = C / Nkm[k, m]
                else:
                    self.covars[k, m] = ((w[:, None] * D * D).sum(axis=0) + self.min_covar) / Nkm[k, m]

    def log_prior(self) -> float:
        if self.min_covar <= 0 or self.covars is None:
            return 0.0
        if self.covariance_type == "full":
            return float(-0.5 * self.min_covar * sum(np.trace(np.linalg.inv(C)) for row in self.covars for C in row))
        return float(-0.5 * self.min_covar * (1.0 / self.covars).sum())

    def init_from_labels(self, X, labels, rng) -> None:
        X = np.asarray(X, float).reshape(-1, self.d)
        self.weights = np.full((self.K, self.M), 1.0 / self.M)
        self.means = np.empty((self.K, self.M, self.d))
        shape = (self.K, self.M, self.d, self.d) if self.covariance_type == "full" else (self.K, self.M, self.d)
        self.covars = np.empty(shape)
        for k in range(self.K):
            pts = X[labels == k]
            if len(pts) < self.M * (self.d + 2):
                pts = X[rng.choice(len(X), size=max(self.M * (self.d + 2), 20), replace=False)]
            sub = kmeans(pts, self.M, rng=rng, n_init=2).labels
            base = np.cov(pts.T).reshape(self.d, self.d) + self.min_covar * np.eye(self.d)
            for m in range(self.M):
                q = pts[sub == m]
                if len(q) < self.d + 2:
                    q = pts
                self.means[k, m] = q.mean(axis=0)
                # component covariances start wide/narrow around the state covariance to break symmetry
                C = base * (0.5 + m) / (0.5 + (self.M - 1) / 2.0)
                self.covars[k, m] = C if self.covariance_type == "full" else np.diag(C).copy()
                self.weights[k, m] = max(len(q), 1)
            self.weights[k] /= self.weights[k].sum()

    def n_parameters(self) -> int:
        cov = self.d * (self.d + 1) // 2 if self.covariance_type == "full" else self.d
        return self.K * ((self.M - 1) + self.M * (self.d + cov))

    def permute(self, perm) -> None:
        perm = np.asarray(perm)
        self.weights, self.means, self.covars = self.weights[perm], self.means[perm], self.covars[perm]

    def moments(self):
        cov_full = self.covars if self.covariance_type == "full" else np.stack(
            [np.stack([np.diag(c) for c in row]) for row in self.covars])
        mean = np.einsum("km,kmd->kd", self.weights, self.means)
        second = np.einsum("km,kmde->kde", self.weights, cov_full + np.einsum("kmd,kme->kmde", self.means, self.means))
        cov = second - np.einsum("kd,ke->kde", mean, mean)
        return mean, cov

    def sample(self, k: int, rng, size: int = 1) -> np.ndarray:
        comps = rng.choice(self.M, size=size, p=self.weights[k])
        cov_full = self.covars[k] if self.covariance_type == "full" else np.stack([np.diag(c) for c in self.covars[k]])
        return np.stack([rng.multivariate_normal(self.means[k, m], cov_full[m]) for m in comps])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "n_states": self.K, "n_features": self.d, "n_mix": self.M,
                "covariance_type": self.covariance_type, "min_covar": self.min_covar, "weights": self.weights.tolist(),
                "means": self.means.tolist(), "covars": self.covars.tolist()}


class AutoregressiveEmission(Emission):
    """Markov-switching AR(p) with switching intercept (MSI(AH)-AR, Krolzig 1997):

        y_t = c_{s_t} + phi_{s_t,1} y_{t-1} + ... + phi_{s_t,p} y_{t-p} + sigma_{s_t} e_t,  e_t ~ N(0, 1)

    Input rows are [y_t, y_{t-1}, ..., y_{t-p}] (see :func:`regime_oracle.hmm.msar.lag_matrix`). Conditional on the
    lags this is a Gaussian emission whose mean is a regression, so forward-backward applies unchanged and the
    M-step is weighted least squares. ``switching_ar`` / ``switching_variance`` choose which coefficients depend on
    the regime; with shared AR coefficients the M-step is one generalised least-squares solve over all (t, k) pairs
    with weights gamma_tk / sigma_k^2 followed by the variance update (an ECM step, still monotone).
    """
    kind = "autoregressive"

    def __init__(self, n_states: int, order: int = 1, switching_ar: bool = True, switching_variance: bool = True,
                 min_var: float = 1e-8, coef=None, sigma2=None):
        super().__init__(n_states, order + 1)
        self.p = int(order)
        self.switching_ar = bool(switching_ar)
        self.switching_variance = bool(switching_variance)
        self.min_var = float(min_var)
        self.coef = None if coef is None else np.asarray(coef, float).reshape(self.K, self.p + 1)
        self.sigma2 = None if sigma2 is None else np.asarray(sigma2, float).reshape(self.K)

    def _split(self, X):
        X = np.asarray(X, float).reshape(-1, self.p + 1)
        y = X[:, 0]
        Z = np.column_stack([np.ones(len(X)), X[:, 1:]])
        return y, Z

    def log_prob(self, X) -> np.ndarray:
        y, Z = self._split(X)
        mu = Z @ self.coef.T                          # (T, K) conditional means
        r2 = (y[:, None] - mu) ** 2
        lp = -0.5 * (LOG2PI + np.log(self.sigma2)[None, :] + r2 / self.sigma2[None, :])
        return np.where(np.isnan(y)[:, None], 0.0, lp)

    def m_step(self, X, gamma) -> None:
        y, Z = self._split(X)
        T, K = gamma.shape
        if self.switching_ar:
            for k in range(K):
                w = gamma[:, k]
                if w.sum() < 1e-8:
                    continue
                Zw = Z * w[:, None]
                self.coef[k] = np.linalg.lstsq(Zw.T @ Z, Zw.T @ y, rcond=None)[0]
        else:
            # stacked regression: columns = K regime intercepts + p shared AR coefficients
            wts = gamma / self.sigma2[None, :]                       # (T, K)
            ncol = K + self.p
            G = np.zeros((ncol, ncol))
            g = np.zeros(ncol)
            lagZ = Z[:, 1:]
            for k in range(K):
                Dk = np.zeros((T, ncol))
                Dk[:, k] = 1.0
                Dk[:, K:] = lagZ
                Dw = Dk * wts[:, k:k + 1]
                G += Dw.T @ Dk
                g += Dw.T @ y
            beta = np.linalg.lstsq(G, g, rcond=None)[0]
            self.coef[:, 0] = beta[:K]
            self.coef[:, 1:] = beta[K:][None, :]
        resid2 = (y[:, None] - Z @ self.coef.T) ** 2
        # MAP variance under p(sigma^2) ~ exp(-min_var / (2 sigma^2)), the 1-d analogue of GaussianEmission
        if self.switching_variance:
            Nk = gamma.sum(axis=0)
            s2 = ((gamma * resid2).sum(axis=0) + self.min_var) / np.maximum(Nk, 1e-12)
            self.sigma2 = np.where(Nk > 1e-8, s2, self.sigma2)
        else:
            self.sigma2 = np.full(K, float(((gamma * resid2).sum() + self.min_var) / T))

    def log_prior(self) -> float:
        if self.min_var <= 0 or self.sigma2 is None:
            return 0.0
        if self.switching_variance:
            return float(-0.5 * self.min_var * (1.0 / self.sigma2).sum())
        return float(-0.5 * self.min_var / self.sigma2[0])

    def init_from_labels(self, X, labels, rng) -> None:
        y, Z = self._split(X)
        beta_all = np.linalg.lstsq(Z, y, rcond=None)[0]
        resid = y - Z @ beta_all
        self.coef = np.tile(beta_all, (self.K, 1))
        self.sigma2 = np.full(self.K, resid.var())
        for k in range(self.K):
            sel = labels == k
            if sel.sum() > self.p + 3:
                if self.switching_ar:
                    self.coef[k] = np.linalg.lstsq(Z[sel], y[sel], rcond=None)[0]
                else:
                    self.coef[k, 0] = (y[sel] - Z[sel, 1:] @ beta_all[1:]).mean()
                r = y[sel] - Z[sel] @ self.coef[k]
                self.sigma2[k] = max(r.var(), self.min_var)
        if not self.switching_variance:
            self.sigma2[:] = self.sigma2.mean()

    def n_parameters(self) -> int:
        return self.K + (self.K * self.p if self.switching_ar else self.p) + (self.K if self.switching_variance else 1)

    def permute(self, perm) -> None:
        perm = np.asarray(perm)
        self.coef, self.sigma2 = self.coef[perm], self.sigma2[perm]

    def regime_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of y if the process stayed in regime k forever (stationary AR(p) in that regime):
        mean = c / (1 - sum phi); variance from the companion-form Lyapunov equation S = F S F' + Q."""
        means, vars_ = np.empty(self.K), np.empty(self.K)
        for k in range(self.K):
            c, phi = self.coef[k, 0], self.coef[k, 1:]
            denom = 1.0 - phi.sum()
            means[k] = c / denom if abs(denom) > 1e-10 else np.nan
            F = np.zeros((self.p, self.p))
            F[0, :] = phi
            if self.p > 1:
                F[1:, :-1] = np.eye(self.p - 1)
            if np.max(np.abs(np.linalg.eigvals(F))) >= 1.0:
                vars_[k] = np.nan
                continue
            Q = np.zeros((self.p, self.p))
            Q[0, 0] = self.sigma2[k]
            S = np.linalg.solve(np.eye(self.p * self.p) - np.kron(F, F), Q.reshape(-1)).reshape(self.p, self.p)
            vars_[k] = S[0, 0]
        return means, vars_

    def moments(self):
        m, v = self.regime_moments()
        return m.reshape(self.K, 1), v.reshape(self.K, 1, 1)

    def sample(self, k: int, rng, size: int = 1) -> np.ndarray:  # pragma: no cover - needs history, see msar
        raise NotImplementedError("sample MS-AR paths with regime_oracle.hmm.msar.simulate_msar")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "n_states": self.K, "order": self.p, "switching_ar": self.switching_ar,
                "switching_variance": self.switching_variance, "min_var": self.min_var, "coef": self.coef.tolist(),
                "sigma2": self.sigma2.tolist()}


def emission_from_dict(d: dict) -> Emission:
    kind = d["kind"]
    if kind == "gaussian":
        return GaussianEmission(d["n_states"], d["n_features"], d["covariance_type"], d.get("min_covar", 1e-6),
                                d["means"], d["covars"])
    if kind == "gmm":
        return GaussianMixtureEmission(d["n_states"], d["n_features"], d["n_mix"], d["covariance_type"],
                                       d.get("min_covar", 1e-6), d["weights"], d["means"], d["covars"])
    if kind == "autoregressive":
        return AutoregressiveEmission(d["n_states"], d["order"], d["switching_ar"], d["switching_variance"],
                                      d.get("min_var", 1e-8), d["coef"], d["sigma2"])
    raise ValueError(f"unknown emission kind {kind!r}")
