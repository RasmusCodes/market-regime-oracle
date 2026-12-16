"""Bayesian Gaussian HMM by Gibbs sampling, from scratch.

Model and priors (docs/tutorial/08_bayesian_hmm.md):

    A_i.  ~ Dirichlet(alpha + kappa e_i)        rows of the transition matrix; kappa > 0 favours persistence
    pi    ~ Dirichlet(alpha_pi)
    mu_k  ~ N(m0, V0)                           semi-conjugate (independent) priors
    Sig_k ~ InvWishart(nu0, S0)
    s     ~ Markov(pi, A),   x_t | s_t = k ~ N(mu_k, Sig_k)

One Gibbs sweep draws, in turn, from exact full conditionals:
    1. s_1..s_T | theta, x     forward filtering, backward sampling (FFBS)
    2. A_i. | s                Dirichlet(alpha + kappa e_i + n_i.)     (n_ij = transition counts)
    3. pi | s                  Dirichlet(alpha_pi + e_{s_1})
    4. mu_k | Sig_k, s, x      N(m_n, V_n),  V_n = (V0^-1 + n_k Sig_k^-1)^-1,  m_n = V_n (V0^-1 m0 + Sig_k^-1 sum x)
    5. Sig_k | mu_k, s, x      InvWishart(nu0 + n_k, S0 + sum (x - mu_k)(x - mu_k)')

Label switching: the likelihood is invariant to permuting state labels, so an unconstrained sampler can swap
labels between sweeps. The identifiability constraint is imposed: Var_1(x_f) < Var_2(x_f) < ... (relabel after
every sweep), which is adequate when the states differ clearly in volatility (check: posterior of the ordered
variances should not pile up at the boundaries). Convergence: split R-hat and effective sample size, both
implemented here (Gelman et al., Bayesian Data Analysis, 3rd ed., ch. 11).

Multimodality: every kept draw records its log-likelihood and log posterior (log p(x | theta) + log p(theta), up to
the constant log p(x)). :func:`group_chains` puts chains that agree (pairwise split R-hat) into one mode, so chains
stuck in different modes can be told apart and compared by posterior density.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from . import kernels
from .emissions import GaussianEmission, mvn_logpdf
from .model import HiddenMarkovModel

__all__ = ["GaussianHMMPrior", "BayesianGaussianHMM", "sample_invwishart", "split_rhat", "effective_sample_size",
           "group_chains"]


def sample_invwishart(nu: float, S, rng) -> np.ndarray:
    """Sigma ~ InvWishart(nu, S) via the Bartlett decomposition of Sigma^-1 ~ Wishart(nu, S^-1):
    S^-1 = L L', B = L A with A lower-triangular, A_ii = sqrt(chi2(nu - i)), A_ij ~ N(0, 1) (i > j);
    Sigma = (B B')^-1 = B^-T B^-1. Mean: S / (nu - d - 1)."""
    S = np.atleast_2d(np.asarray(S, float))
    d = S.shape[0]
    L = np.linalg.cholesky(np.linalg.inv(S))
    A = np.zeros((d, d))
    for i in range(d):
        A[i, i] = np.sqrt(rng.chisquare(nu - i))
        A[i, :i] = rng.standard_normal(i)
    B = L @ A
    Binv = solve_triangular(B, np.eye(d), lower=True)
    Sig = Binv.T @ Binv
    return 0.5 * (Sig + Sig.T)


def split_rhat(chains) -> float:
    """Split-chain potential scale reduction (BDA3 eq. 11.4). chains: (C, N) draws of one scalar."""
    x = np.asarray(chains, float)
    C, N = x.shape
    half = N // 2
    if half < 2:
        return np.nan
    x = np.concatenate([x[:, :half], x[:, half:2 * half]], axis=0)          # 2C chains of length half
    n = x.shape[1]
    means = x.mean(axis=1)
    W = x.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1)
    if W <= 0:
        return 1.0 if B <= 0 else np.inf
    var_plus = (n - 1) / n * W + B / n
    return float(np.sqrt(var_plus / W))


def effective_sample_size(chains) -> float:
    """Multi-chain ESS with Geyer's initial monotone sequence on the combined autocorrelation (BDA3 eq. 11.7-11.8):
    rho_t = 1 - (W - mean_c autocov_c(t)) / var_plus; ESS = C N / (1 + 2 sum_t rho_t)."""
    x = np.asarray(chains, float)
    C, N = x.shape
    if N < 4:
        return np.nan
    xc = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << int(np.ceil(np.log2(2 * N)))
    f = np.fft.rfft(xc, n=nfft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :N] / N        # biased autocovariance per chain
    W = x.var(axis=1, ddof=1).mean()
    B_over_n = x.mean(axis=1).var(ddof=1) if C > 1 else 0.0
    var_plus = (N - 1) / N * W + B_over_n
    if var_plus <= 0:
        return float(C * N)
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer: sum adjacent pairs while positive, enforce monotone decrease
    pair_sums = []
    t = 0
    while t + 1 < N:
        s = rho[t] + rho[t + 1]
        if s <= 0:
            break
        pair_sums.append(s)
        t += 2
    pair_sums = np.minimum.accumulate(np.asarray(pair_sums)) if pair_sums else np.array([1.0])
    tau = -1.0 + 2.0 * pair_sums.sum()
    return float(C * N / max(tau, 1e-12))


def group_chains(scalars: dict, logpost, rhat_max: float = 1.1) -> list[list[int]]:
    """Group chains into posterior modes. The ungrouped chain with the highest mean log posterior seeds a mode; every
    other ungrouped chain joins it when the split R-hat of the pair (seed, chain) is below ``rhat_max`` for every
    scalar parameter. Repeat until all chains are grouped. Modes are returned by mean log posterior, highest first.
    scalars: name -> (C, N) draws (e.g. :meth:`BayesianGaussianHMM.scalar_draws`); logpost: (C, N)."""
    lp = np.asarray(logpost, float)
    left = [int(c) for c in np.argsort(-lp.mean(axis=1), kind="stable")]
    groups = []
    while left:
        seed = left.pop(0)
        g = [seed]
        for c in list(left):
            if all(split_rhat(np.asarray(v)[[seed, c]]) < rhat_max for v in scalars.values()):
                g.append(c)
                left.remove(c)
        groups.append(sorted(g))
    return sorted(groups, key=lambda g: -lp[g].mean())


@dataclass
class GaussianHMMPrior:
    m0: np.ndarray
    V0: np.ndarray
    nu0: float
    S0: np.ndarray
    alpha: float = 1.0
    kappa: float = 0.0
    alpha_pi: float = 1.0

    @classmethod
    def weakly_informative(cls, X, kappa: float = 0.0, mean_scale: float = 4.0) -> "GaussianHMMPrior":
        """Centred on the data: mu_k ~ N(mean, mean_scale * Cov), Sigma_k ~ IW(d + 3, Cov) (prior mean Cov / 1)."""
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[0] == 1:
            X = X.T
        d = X.shape[1]
        cov = np.cov(X.T).reshape(d, d)
        nu0 = d + 3.0
        return cls(m0=X.mean(axis=0), V0=mean_scale * cov, nu0=nu0, S0=cov * (nu0 - d - 1), kappa=kappa)

    def to_dict(self) -> dict:
        return {"m0": np.asarray(self.m0).tolist(), "V0": np.asarray(self.V0).tolist(), "nu0": self.nu0,
                "S0": np.asarray(self.S0).tolist(), "alpha": self.alpha, "kappa": self.kappa,
                "alpha_pi": self.alpha_pi}

    def log_density(self, A, pi, means, covs):
        """log p(theta) under this prior, for one draw or a stack of draws (leading axes broadcast):
        A (..., K, K), pi (..., K), means (..., K, d), covs (..., K, d, d)."""
        from scipy.special import gammaln, multigammaln, xlogy
        A, pi = np.asarray(A, float), np.asarray(pi, float)
        means, covs = np.asarray(means, float), np.asarray(covs, float)
        K, d = means.shape[-2], means.shape[-1]
        a = self.alpha + self.kappa * np.eye(K)                       # Dirichlet parameters, one row per state
        lp = (gammaln(a.sum(axis=1)) - gammaln(a).sum(axis=1)).sum() + xlogy(a - 1.0, A).sum(axis=(-2, -1))
        ap = np.full(K, float(self.alpha_pi))
        lp = lp + gammaln(ap.sum()) - gammaln(ap).sum() + xlogy(ap - 1.0, pi).sum(axis=-1)
        V0 = np.atleast_2d(np.asarray(self.V0, float))
        dm = means - np.asarray(self.m0, float)
        quad = np.einsum("...ki,ij,...kj->...k", dm, np.linalg.inv(V0), dm)
        lp = lp + (-0.5 * (d * np.log(2 * np.pi) + np.linalg.slogdet(V0)[1] + quad)).sum(axis=-1)
        S0, nu = np.atleast_2d(np.asarray(self.S0, float)), float(self.nu0)
        tr = np.einsum("ij,...kji->...k", S0, np.linalg.inv(covs))         # tr(S0 Sigma_k^-1)
        liw = (0.5 * nu * np.linalg.slogdet(S0)[1] - 0.5 * nu * d * np.log(2.0) - multigammaln(0.5 * nu, d)
               - 0.5 * (nu + d + 1) * np.linalg.slogdet(covs)[1] - 0.5 * tr)
        return lp + liw.sum(axis=-1)


class BayesianGaussianHMM:
    """Gibbs sampler for a K-state Gaussian HMM (full covariances)."""

    def __init__(self, n_states: int, prior: GaussianHMMPrior | None = None, n_iter: int = 3000, burn: int = 1000,
                 thin: int = 2, n_chains: int = 4, order_feature: int = 0, random_state=None,
                 keep_state_probs: bool = True, relabel: str = "variance", em_starts: int = 0):
        """``relabel``: "variance" sorts states by the variance of ``order_feature`` after every sweep (an
        identifiability constraint); "pivot" permutes them to best match the EM solution (Hungarian assignment on
        standardised means and log variances; Marin, Mengersen and Robert 2005), which also separates regimes with
        similar volatility. ``em_starts``: the last ``em_starts`` chains start exactly at separate single-start EM
        fits (other local optima of the likelihood) instead of around the main EM solution; the other chains keep
        their seeds, so they reproduce a run without them."""
        self.K = int(n_states)
        self.prior = prior
        self.n_iter, self.burn, self.thin = int(n_iter), int(burn), int(thin)
        self.n_chains = int(n_chains)
        self.order_feature = int(order_feature)
        self.random_state = random_state
        self.keep_state_probs = keep_state_probs
        if relabel not in ("variance", "pivot"):
            raise ValueError("relabel must be 'variance' or 'pivot'")
        self.relabel = relabel
        if not 0 <= int(em_starts) <= self.n_chains:
            raise ValueError("em_starts must be between 0 and n_chains")
        self.em_starts = int(em_starts)
        self._pivot = None
        self.draws: dict | None = None

    # ---------------------------------------------------------------------------------------------- one sweep
    def _logb(self, X, means, covs):
        return np.column_stack([mvn_logpdf(X, means[k], covs[k]) for k in range(self.K)])

    def _sweep(self, X, theta, rng):
        A, pi, means, covs = theta
        K, d = self.K, X.shape[1]
        pr = self.prior
        logb = self._logb(X, means, covs)
        fw = kernels.forward(logb, A, pi)
        s = kernels.ffbs(fw.filtered, A, rng.random(len(X)))
        # transitions and initial state
        N = np.zeros((K, K))
        np.add.at(N, (s[:-1], s[1:]), 1.0)
        A = np.vstack([rng.dirichlet(pr.alpha + pr.kappa * np.eye(K)[i] + N[i]) for i in range(K)])
        pi = rng.dirichlet(pr.alpha_pi + np.eye(K)[s[0]])
        V0inv = np.linalg.inv(pr.V0)
        means, covs = means.copy(), covs.copy()
        for k in range(K):
            xk = X[s == k]
            nk = len(xk)
            Sinv = np.linalg.inv(covs[k])
            Vn = np.linalg.inv(V0inv + nk * Sinv)
            Vn = 0.5 * (Vn + Vn.T)
            mn = Vn @ (V0inv @ pr.m0 + Sinv @ xk.sum(axis=0))
            means[k] = rng.multivariate_normal(mn, Vn)
            D = xk - means[k]
            covs[k] = sample_invwishart(pr.nu0 + nk, pr.S0 + D.T @ D, rng)
        # identifiability: order states by the variance of the chosen feature, or match them to the EM pivot
        if self.relabel == "pivot" and self._pivot is not None:
            from scipy.optimize import linear_sum_assignment
            pm, plv, scale = self._pivot
            lv = np.log(np.maximum(np.diagonal(covs, axis1=1, axis2=2), 1e-300))
            cost = (((means[:, None, :] - pm[None, :, :]) / scale) ** 2).sum(axis=2) + ((lv[:, None, :] - plv[None, :, :]) ** 2).sum(axis=2)
            rows, cols = linear_sum_assignment(cost)          # draw state rows[i] plays pivot state cols[i]
            perm = np.empty(K, int)
            perm[cols] = rows
        else:
            perm = np.argsort(covs[:, self.order_feature, self.order_feature], kind="stable")
        if np.any(perm != np.arange(K)):
            inv = np.empty(K, int)
            inv[perm] = np.arange(K)
            A, pi, means, covs, s = A[np.ix_(perm, perm)], pi[perm], means[perm], covs[perm], inv[s]
        return (A, pi, means, covs), s, fw.loglik

    # -------------------------------------------------------------------------------------------------- fit
    def _initial(self, X, rng, chain: int, em_fit: HiddenMarkovModel):
        K, d = self.K, X.shape[1]
        means, covs = em_fit.emission.moments()
        A = em_fit.transmat_.copy()
        if chain > 0:                                   # over-dispersed starts around the EM solution
            sd = X.std(axis=0)
            means = means + rng.normal(0, 0.5, size=means.shape) * sd
            covs = covs * rng.uniform(0.5, 2.0, size=(K, 1, 1))
            A = 0.5 * A + 0.5 * rng.dirichlet(np.ones(K), size=K)
        pi = np.full(K, 1.0 / K)
        return A, pi, means, covs

    def fit(self, X) -> "BayesianGaussianHMM":
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        T, d = X.shape
        if self.prior is None:
            self.prior = GaussianHMMPrior.weakly_informative(X)
        rng = np.random.default_rng(self.random_state)
        em = HiddenMarkovModel(GaussianEmission(self.K, d, "full"), n_init=3, random_state=rng.integers(1 << 31),
                               order_by=(self.order_feature, "var")).fit(X)
        pm, pc = em.emission.moments()
        self._pivot = (pm, np.log(np.maximum(np.diagonal(pc, axis1=1, axis2=2), 1e-300)), X.std(axis=0) / np.sqrt(len(X)) * 10)
        keep = list(range(self.burn, self.n_iter, self.thin))
        S = len(keep)
        out = {"A": np.empty((self.n_chains, S, self.K, self.K)), "pi": np.empty((self.n_chains, S, self.K)),
               "means": np.empty((self.n_chains, S, self.K, d)), "covs": np.empty((self.n_chains, S, self.K, d, d)),
               "loglik": np.empty((self.n_chains, S))}
        # other EM local optima for the last em_starts chains, from a separate seed stream
        alt = []
        if self.em_starts:
            base = int(self.random_state) if isinstance(self.random_state, (int, np.integer)) else 0
            srng = np.random.default_rng([base, 7919])
            for _ in range(self.em_starts):
                alt.append(HiddenMarkovModel(GaussianEmission(self.K, d, "full"), n_init=1,
                                             random_state=int(srng.integers(1 << 31)),
                                             order_by=(self.order_feature, "var")).fit(X))
        self.alt_em_fits_ = alt
        self.start_kind_ = []
        state_probs = np.zeros((T, self.K)) if self.keep_state_probs else None
        for c in range(self.n_chains):
            crng = np.random.default_rng(rng.integers(1 << 63))
            a = c - (self.n_chains - self.em_starts)
            if a >= 0:
                theta = self._initial(X, crng, 0, alt[a])
                self.start_kind_.append(f"EM restart {a + 1}")
            else:
                theta = self._initial(X, crng, c, em)
                self.start_kind_.append("EM" if c == 0 else "around EM")
            j, pending = 0, None
            for it in range(self.n_iter):
                theta, s, ll = self._sweep(X, theta, crng)
                if pending is not None:          # the forward pass of this sweep scored the draw kept last sweep
                    out["loglik"][c, pending] = ll
                    pending = None
                if j < S and it == keep[j]:
                    out["A"][c, j], out["pi"][c, j], out["means"][c, j], out["covs"][c, j] = theta
                    if state_probs is not None:
                        state_probs[np.arange(T), s] += 1.0
                    pending = j
                    j += 1
            if pending is not None:
                A_, pi_, m_, v_ = theta
                out["loglik"][c, pending] = kernels.forward(self._logb(X, m_, v_), A_, pi_).loglik
        out["logpost"] = out["loglik"] + self.prior.log_density(out["A"], out["pi"], out["means"], out["covs"])
        if state_probs is not None:
            state_probs /= state_probs.sum(axis=1, keepdims=True)
        self.draws = out
        self.state_probs_ = state_probs
        self.em_fit_ = em
        return self

    def log_posterior(self, X, A, pi, means, covs) -> float:
        """Unnormalised log posterior log p(x | theta) + log p(theta) of one parameter set."""
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        ll = kernels.forward(self._logb(X, np.asarray(means, float), np.asarray(covs, float)),
                             np.asarray(A, float), np.asarray(pi, float)).loglik
        return float(ll + self.prior.log_density(A, pi, means, covs))

    # --------------------------------------------------------------------------------------------- summaries
    def scalar_draws(self) -> dict:
        """Named scalar parameters (chains x draws): transition probabilities, durations, means, vols."""
        D = self.draws
        res = {}
        K, d = self.K, D["means"].shape[-1]
        for i in range(K):
            for j in range(K):
                res[f"A[{i},{j}]"] = D["A"][:, :, i, j]
            res[f"duration[{i}]"] = 1.0 / np.maximum(1.0 - D["A"][:, :, i, i], 1e-12)
            for f in range(d):
                res[f"mean[{i},{f}]"] = D["means"][:, :, i, f]
                res[f"sd[{i},{f}]"] = np.sqrt(D["covs"][:, :, i, f, f])
        return res

    def summary(self, q=(0.05, 0.5, 0.95)) -> list[dict]:
        rows = []
        for name, ch in self.scalar_draws().items():
            flat = ch.reshape(-1)
            rows.append({"param": name, "mean": float(flat.mean()), "sd": float(flat.std(ddof=1)),
                         **{f"q{int(100 * qq):02d}": float(np.quantile(flat, qq)) for qq in q},
                         "rhat": split_rhat(ch), "ess": effective_sample_size(ch)})
        return rows

    def posterior_mean_model(self) -> HiddenMarkovModel:
        """Plug-in HMM at the posterior means (for comparison with EM)."""
        D = self.draws
        K, d = self.K, D["means"].shape[-1]
        A = D["A"].mean(axis=(0, 1))
        A /= A.sum(axis=1, keepdims=True)
        em = GaussianEmission(K, d, "full", means=D["means"].mean(axis=(0, 1)), covars=D["covs"].mean(axis=(0, 1)))
        return HiddenMarkovModel(em, transmat=A, startprob=np.full(K, 1.0 / K), order_by=None)

    def filtered_bands(self, X, n_draws: int = 200, q=(0.05, 0.5, 0.95), rng=None, chains=None,
                       return_draws: bool = False) -> dict:
        """Real-time (filtered) regime probabilities under parameter uncertainty: run the forward filter for
        ``n_draws`` posterior draws (from ``chains`` only, if given) and report quantiles of Pr(s_t = k | x_1..x_t)
        across draws. ``return_draws`` adds the per-draw probabilities and the (chain, draw) index of each."""
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        rng = np.random.default_rng(rng)
        D = self.draws
        C, S = D["A"].shape[:2]
        pool = np.arange(C * S) if chains is None else np.concatenate([np.arange(S) + c * S for c in chains])
        pick = rng.choice(pool, size=min(n_draws, len(pool)), replace=False)
        probs = np.empty((len(pick), X.shape[0], self.K))
        idx = []
        for n, flat in enumerate(pick):
            c, s = divmod(int(flat), S)
            idx.append((c, s))
            logb = self._logb(X, D["means"][c, s], D["covs"][c, s])
            pi = np.full(self.K, 1.0 / self.K)
            probs[n] = kernels.forward(logb, D["A"][c, s], pi).filtered
        out = {"quantiles": {f"q{int(100 * qq):02d}": np.quantile(probs, qq, axis=0) for qq in q},
               "mean": probs.mean(axis=0), "n_draws": len(pick)}
        if return_draws:
            out["probs"], out["index"] = probs, idx
        return out
