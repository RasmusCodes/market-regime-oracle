"""Hidden Markov model with a pluggable emission, estimated by Baum-Welch (EM), from scratch.

    s_t | s_{t-1} = i  ~ Categorical(A[i, :])          hidden regime, first-order Markov
    x_t | s_t = k      ~ emission_k                      observation (Gaussian, mixture, autoregressive, ...)

E-step: forward-backward gives gamma_t(k) = Pr(s_t = k | x_1..x_T) and xi_t(i, j) = Pr(s_t = i, s_{t+1} = j | x).
M-step: A_ij = (sum_t xi_t(i, j) + a_ij) / sum_j (sum_t xi_t(i, j) + a_ij)   (a_ij: Dirichlet pseudo-counts)
        pi_k = gamma_1(k);  emission parameters by gamma-weighted maximum likelihood.
Each iteration cannot decrease the penalised log-likelihood  log L + log prior  (tested in tests/test_hmm_em.py).

Filtered vs smoothed. ``predict_proba(kind="filtered")`` uses x_1..x_t only and is what an investor could have
known on day t; ``kind="smoothed"`` uses the whole sample (including the future of t) and is for describing history.
"""
from __future__ import annotations

import copy as _copy
import json
import time
from dataclasses import dataclass

import numpy as np

from . import kernels
from .emissions import Emission, emission_from_dict
from .kmeans import kmeans

__all__ = ["HiddenMarkovModel", "FitInfo"]


@dataclass
class FitInfo:
    loglik: float
    objective: float
    n_iter: int
    converged: bool
    history: list
    restart_objectives: list
    seconds: float


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def _segments(n: int, lengths):
    if lengths is None:
        return [(0, n)]
    ends = np.cumsum(lengths)
    if ends[-1] != n:
        raise ValueError("lengths must sum to the number of rows")
    starts = np.r_[0, ends[:-1]]
    return list(zip(starts.tolist(), ends.tolist()))


class HiddenMarkovModel:
    """K-state HMM.

    Parameters
    ----------
    emission : Emission
        Emission family (its K defines the number of states). Parameters, if already set, are used as the first
        starting point.
    n_init : int
        EM restarts (k-means seeds differ); the best penalised likelihood wins.
    transmat_prior : float
        Dirichlet pseudo-count added to every transition count (0 = maximum likelihood).
    sticky : float
        Extra pseudo-counts on the diagonal (prior belief that regimes persist; 0 = none).
    startprob_mode : "fit" | "stationary" | "uniform"
        "fit" estimates pi = gamma_1 (exact EM); "stationary" ties pi to the stationary law of A; "uniform" fixes it.
    init_persistence : float
        Diagonal of the starting transition matrix.
    order_by : None or (feature index, "var" | "mean")
        After fitting, relabel states in ascending order of this emission moment (canonical labels).
    """

    def __init__(self, emission: Emission, *, n_init: int = 5, max_iter: int = 300, tol: float = 1e-8,
                 transmat_prior: float = 0.0, sticky: float = 0.0, startprob_mode: str = "fit",
                 init_persistence: float = 0.95, order_by=(0, "var"), random_state=None, startprob=None,
                 transmat=None, iid: bool = False):
        self.emission = emission
        self.K = emission.K
        # iid=True ties every row of A to the same vector w (A = 1 w'): the states are then independent draws, i.e.
        # an ordinary mixture model. Used as the "no persistence" benchmark.
        self.iid = bool(iid)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.transmat_prior = float(transmat_prior)
        self.sticky = float(sticky)
        if startprob_mode not in ("fit", "stationary", "uniform"):
            raise ValueError("startprob_mode must be fit, stationary or uniform")
        self.startprob_mode = startprob_mode
        self.init_persistence = float(init_persistence)
        self.order_by = order_by
        self.random_state = random_state
        self.startprob_ = None if startprob is None else np.asarray(startprob, float)
        self.transmat_ = None if transmat is None else np.asarray(transmat, float)
        self.fit_info_: FitInfo | None = None

    # ------------------------------------------------------------------------------------------------ parameters
    @property
    def prior_counts(self) -> np.ndarray:
        return np.full((self.K, self.K), self.transmat_prior) + self.sticky * np.eye(self.K)

    def n_parameters(self) -> int:
        if self.iid:
            return (self.K - 1) + self.emission.n_parameters()
        free_pi = self.K - 1 if self.startprob_mode == "fit" else 0
        return free_pi + self.K * (self.K - 1) + self.emission.n_parameters()

    def _log_prior_transitions(self, A) -> float:
        """Dirichlet pseudo-count term sum_ij a_ij log A_ij (0 when no transition prior is used)."""
        a = self.prior_counts
        if not np.any(a > 0):
            return 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.where(a > 0, a * np.log(A), 0.0).sum())

    def _initial_transmat(self, rng, jitter: bool) -> np.ndarray:
        K = self.K
        if K == 1:
            return np.ones((1, 1))
        A = np.full((K, K), (1.0 - self.init_persistence) / (K - 1))
        np.fill_diagonal(A, self.init_persistence)
        if jitter:
            A = 0.8 * A + 0.2 * rng.dirichlet(np.ones(K) * 2.0, size=K) * (1 - self.init_persistence) \
                + 0.2 * self.init_persistence * np.eye(K)
            A /= A.sum(axis=1, keepdims=True)
        return A

    def _startprob(self, A, gamma_starts=None) -> np.ndarray:
        if self.startprob_mode == "uniform" or self.K == 1:
            return np.full(self.K, 1.0 / self.K)
        if self.startprob_mode == "stationary":
            from ..markov import stationary_distribution
            return stationary_distribution(A)
        if gamma_starts is None:
            return np.full(self.K, 1.0 / self.K)
        pi = np.mean(gamma_starts, axis=0)
        pi = np.maximum(pi, 1e-300)
        return pi / pi.sum()

    # -------------------------------------------------------------------------------------------------- E-step
    def _estep(self, X, segs, A, pi, emission):
        logb = emission.log_prob(X)
        gamma = np.empty((X.shape[0], self.K))
        xi = np.zeros((self.K, self.K))
        ll = 0.0
        starts = []
        for a, b in segs:
            r = kernels.posterior(logb[a:b], A, pi)
            gamma[a:b] = r.gamma
            xi += r.xi_sum
            ll += r.loglik
            starts.append(r.gamma[0])
        return ll, gamma, xi, np.array(starts)

    # --------------------------------------------------------------------------------------------------- fitting
    def fit(self, X, lengths=None, init_from: "HiddenMarkovModel | None" = None) -> "HiddenMarkovModel":
        """Baum-Welch with ``n_init`` restarts. ``init_from`` warm-starts the first restart from another fit."""
        t0 = time.perf_counter()
        X = _as_2d(X)
        if np.isnan(X).any():
            raise ValueError("fit() needs complete rows; NaNs are only supported when filtering")
        segs = _segments(len(X), lengths)
        rng = np.random.default_rng(self.random_state)
        best = None
        objectives = []
        have_params = getattr(self.emission, "means", None) is not None or getattr(self.emission, "coef", None) is not None
        for r in range(max(1, self.n_init)):
            em = self.emission.copy()
            if r == 0 and init_from is not None:
                em = init_from.emission.copy()
                A = init_from.transmat_.copy()
                pi = init_from.startprob_.copy()
            elif r == 0 and have_params and self.transmat_ is not None:
                A = self.transmat_.copy()
                pi = self.startprob_.copy() if self.startprob_ is not None else np.full(self.K, 1.0 / self.K)
            else:
                labels = kmeans(X, self.K, rng=rng, n_init=2).labels if self.K > 1 else np.zeros(len(X), int)
                em.init_from_labels(X, labels, rng)
                A = self._initial_transmat(rng, jitter=r > 0)
                pi = np.full(self.K, 1.0 / self.K)
                if self.iid:
                    w = np.bincount(labels, minlength=self.K) + 1.0
                    A = np.tile(w / w.sum(), (self.K, 1))
                    pi = A[0].copy()
            # Bookkeeping. The M-step below is the exact MAP update, so EM never decreases the penalised objective
            #   log L + log Dirichlet(A) + emission log prior          (recorded in ``history``).
            # Stopping and the choice among restarts use  log L + log Dirichlet(A)  ("crit"): the variance
            # regulariser only bounds degenerate solutions and is left out of model comparison.
            history = []
            converged = False
            prev = -np.inf
            crit = -np.inf
            it = 0
            for it in range(1, self.max_iter + 1):
                try:
                    ll, gamma, xi, starts = self._estep(X, segs, A, pi, em)
                except (FloatingPointError, np.linalg.LinAlgError):
                    ll = -np.inf
                    break
                crit = ll + self._log_prior_transitions(A)
                history.append(crit + em.log_prior())
                if np.isfinite(prev) and abs(crit - prev) <= self.tol * max(1.0, abs(crit)):
                    converged = True
                    break
                prev = crit
                # ---- M-step
                if self.iid:
                    w = np.maximum(gamma.mean(axis=0), 1e-300)
                    w /= w.sum()
                    A = np.tile(w, (self.K, 1))
                    pi = w.copy()
                else:
                    counts = xi + self.prior_counts
                    rows = counts.sum(axis=1, keepdims=True)
                    A = np.where(rows > 0, counts / np.where(rows > 0, rows, 1.0), A)
                    pi = self._startprob(A, starts)
                try:
                    em.m_step(X, gamma)
                except np.linalg.LinAlgError:
                    ll = -np.inf
                    break
            if not converged and np.isfinite(ll):          # evaluate the final parameters
                try:
                    ll, *_ = self._estep(X, segs, A, pi, em)
                    crit = ll + self._log_prior_transitions(A)
                    history.append(crit + em.log_prior())
                except (FloatingPointError, np.linalg.LinAlgError):
                    ll = -np.inf
            objectives.append(crit if np.isfinite(ll) else -np.inf)
            if np.isfinite(ll) and (best is None or crit > best[0]):
                best = (crit, ll, A.copy(), pi.copy(), em, it, converged, history)
        if best is None:
            raise RuntimeError("every EM restart failed")
        crit, ll, A, pi, em, it, converged, history = best
        obj = history[-1]
        self.transmat_, self.startprob_, self.emission = A, pi, em
        if self.order_by is not None and self.K > 1:
            self.canonicalize(*self.order_by)
        self.fit_info_ = FitInfo(loglik=float(ll), objective=float(obj), n_iter=int(it), converged=bool(converged),
                                 history=[float(h) for h in history], restart_objectives=[float(o) for o in objectives],
                                 seconds=time.perf_counter() - t0)
        return self

    def canonicalize(self, feature: int = 0, by: str = "var") -> np.ndarray:
        """Relabel states so that the chosen per-state moment of ``feature`` increases with the state index."""
        means, covs = self.emission.moments()
        key = covs[:, feature, feature] if by == "var" else means[:, feature]
        perm = np.argsort(key, kind="stable")
        self.permute(perm)
        return perm

    def permute(self, perm) -> None:
        perm = np.asarray(perm)
        self.transmat_ = self.transmat_[np.ix_(perm, perm)]
        self.startprob_ = self.startprob_[perm]
        self.emission.permute(perm)

    # ------------------------------------------------------------------------------------------------ inference
    def _check(self):
        if self.transmat_ is None:
            raise RuntimeError("model is not fitted")

    def log_emissions(self, X) -> np.ndarray:
        return self.emission.log_prob(_as_2d(X))

    def forward(self, X, startprob=None) -> kernels.ForwardResult:
        self._check()
        pi = self.startprob_ if startprob is None else np.asarray(startprob, float)
        return kernels.forward(self.log_emissions(X), self.transmat_, pi)

    def posterior(self, X) -> kernels.PosteriorResult:
        self._check()
        return kernels.posterior(self.log_emissions(X), self.transmat_, self.startprob_)

    def score(self, X, lengths=None) -> float:
        X = _as_2d(X)
        logb = self.log_emissions(X)
        return float(sum(kernels.forward(logb[a:b], self.transmat_, self.startprob_).loglik
                         for a, b in _segments(len(X), lengths)))

    def predict_proba(self, X, kind: str = "smoothed") -> np.ndarray:
        """kind: "filtered" Pr(s_t | x_1..x_t), "predicted" Pr(s_t | x_1..x_{t-1}), "smoothed" Pr(s_t | x_1..x_T)."""
        if kind == "smoothed":
            return self.posterior(X).gamma
        fw = self.forward(X)
        if kind == "filtered":
            return fw.filtered
        if kind == "predicted":
            return fw.predicted
        raise ValueError(f"unknown kind {kind!r}")

    def decode(self, X) -> tuple[np.ndarray, float]:
        """Viterbi path."""
        self._check()
        return kernels.viterbi(self.log_emissions(X), self.transmat_, self.startprob_)

    def oos_loglik(self, X_train, X_test) -> tuple[float, np.ndarray]:
        """Out-of-sample predictive log-likelihood of X_test given X_train with the fitted parameters:
        sum over test days of log p(x_t | x_1..x_{t-1}). Returns the total and the per-day terms."""
        Xtr, Xte = _as_2d(X_train), _as_2d(X_test)
        fw = self.forward(np.vstack([Xtr, Xte]))
        terms = fw.logc[len(Xtr):]
        return float(terms.sum()), terms

    def forecast_states(self, filtered_last, h: int) -> np.ndarray:
        """Pr(s_{T+h} | x_1..x_T) = alpha_T A^h for h = 1..H (rows)."""
        out = np.empty((h, self.K))
        p = np.asarray(filtered_last, float)
        for i in range(h):
            p = p @ self.transmat_
            out[i] = p
        return out

    def stationary(self) -> np.ndarray:
        from ..markov import stationary_distribution
        return stationary_distribution(self.transmat_)

    def expected_durations(self) -> np.ndarray:
        from ..markov import expected_durations
        return expected_durations(self.transmat_)

    def information_criteria(self, X, lengths=None) -> dict:
        X = _as_2d(X)
        ll = self.score(X, lengths)
        p = self.n_parameters()
        n = X.shape[0]
        return {"loglik": ll, "n_params": p, "n_obs": n, "aic": -2 * ll + 2 * p, "bic": -2 * ll + p * np.log(n),
                "hqc": -2 * ll + 2 * p * np.log(np.log(n))}

    # ---------------------------------------------------------------------------------------------- simulation
    def sample(self, T: int, rng=None, start_state: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        from ..markov import simulate
        rng = np.random.default_rng(rng)
        pi0 = None
        if start_state is not None:
            pi0 = np.eye(self.K)[start_state]
        elif self.startprob_ is not None:
            pi0 = self.startprob_
        states = simulate(self.transmat_, T, pi0, rng)
        X = np.empty((T, self.emission.d))
        for k in range(self.K):
            idx = np.flatnonzero(states == k)
            if len(idx):
                X[idx] = self.emission.sample(k, rng, size=len(idx))
        return X, states

    # --------------------------------------------------------------------------------------------- persistence
    def copy(self) -> "HiddenMarkovModel":
        return _copy.deepcopy(self)

    def to_dict(self) -> dict:
        self._check()
        return {"n_states": self.K, "startprob": self.startprob_.tolist(), "transmat": self.transmat_.tolist(),
                "emission": self.emission.to_dict(), "startprob_mode": self.startprob_mode,
                "transmat_prior": self.transmat_prior, "sticky": self.sticky, "iid": self.iid,
                "fit_info": None if self.fit_info_ is None else {
                    "loglik": self.fit_info_.loglik, "objective": self.fit_info_.objective,
                    "n_iter": self.fit_info_.n_iter, "converged": self.fit_info_.converged}}

    @classmethod
    def from_dict(cls, d: dict) -> "HiddenMarkovModel":
        m = cls(emission_from_dict(d["emission"]), startprob=d["startprob"], transmat=d["transmat"],
                startprob_mode=d.get("startprob_mode", "fit"), transmat_prior=d.get("transmat_prior", 0.0),
                sticky=d.get("sticky", 0.0), order_by=None, iid=d.get("iid", False))
        return m

    def save_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load_json(cls, path) -> "HiddenMarkovModel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
