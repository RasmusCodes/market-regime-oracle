"""The HMM recursions: forward, backward, posterior, Viterbi and forward-filtering backward-sampling.

Every function works on log emission densities ``logb`` (T x K, ``logb[t, k] = log p(x_t | s_t = k)``), so it does
not care which emission family produced them. Derivations: docs/tutorial/02-05.

Scaling. Probabilities of whole paths underflow after a few hundred steps, so the forward pass carries the
*normalised* filter alpha_hat_t(k) = Pr(s_t = k | x_1..x_t) and the normaliser
c_t = p(x_t | x_1..x_{t-1}) instead (Rabiner 1989). Emission densities are first divided by their row maximum
exp(m_t) so that b~_t(k) = exp(logb[t,k] - m_t) lies in (0, 1]; the shift is added back to the log normaliser:

    alpha~_t(j) = [sum_i alpha_hat_{t-1}(i) A_ij] * b~_t(j)          (predict, then update)
    c~_t        = sum_j alpha~_t(j),   alpha_hat_t = alpha~_t / c~_t
    log p(x_t | x_{<t}) = log c~_t + m_t,     log L = sum_t (log c~_t + m_t)

The backward pass reuses the same scale factors, so gamma_t = alpha_hat_t * beta_hat_t is already normalised.

Two implementations:
* ``*_reference``: NumPy written line by line from the equations (used in the tutorial and in tests);
* numba-compiled kernels with the same arithmetic, used automatically when numba is installed (set the
  environment variable REGIME_ORACLE_DISABLE_NUMBA=1 to force the reference path).
If the scaled recursion ever meets c~_t = 0 (an observation impossible under every reachable state), the code
falls back to the fully log-space recursion, which is exact but slower.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

try:  # pragma: no cover - import guard
    if os.environ.get("REGIME_ORACLE_DISABLE_NUMBA") == "1":
        raise ImportError
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):  # noqa: D401 - identity decorator
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

__all__ = ["HAVE_NUMBA", "ForwardResult", "PosteriorResult", "forward", "posterior", "viterbi", "ffbs",
           "forward_reference", "backward_reference", "posterior_reference", "viterbi_reference",
           "forward_backward_log", "ffbs_reference", "expected_transitions_by_step"]


@dataclass
class ForwardResult:
    filtered: np.ndarray    # (T, K) Pr(s_t | x_1..x_t)
    predicted: np.ndarray   # (T, K) Pr(s_t | x_1..x_{t-1}); predicted[0] = initial distribution
    logc: np.ndarray        # (T,)   log p(x_t | x_1..x_{t-1}), one-step predictive log density

    @property
    def loglik(self) -> float:
        return float(self.logc.sum())


@dataclass
class PosteriorResult:
    gamma: np.ndarray       # (T, K) smoothed Pr(s_t | x_1..x_T)
    xi_sum: np.ndarray      # (K, K) sum_t Pr(s_t = i, s_{t+1} = j | x_1..x_T)
    loglik: float
    filtered: np.ndarray
    predicted: np.ndarray
    logc: np.ndarray
    beta: np.ndarray | None = None


def _prep(logb, A, pi):
    logb = np.ascontiguousarray(logb, dtype=np.float64)
    A = np.ascontiguousarray(A, dtype=np.float64)
    pi = np.ascontiguousarray(pi, dtype=np.float64)
    if logb.ndim != 2 or A.shape != (logb.shape[1], logb.shape[1]) or pi.shape != (logb.shape[1],):
        raise ValueError(f"shape mismatch: logb {logb.shape}, A {A.shape}, pi {pi.shape}")
    return logb, A, pi


# ----------------------------------------------------------------------------------------------- reference (NumPy)

def forward_reference(logb, A, pi) -> ForwardResult:
    """Scaled forward recursion, one NumPy statement per equation."""
    logb, A, pi = _prep(logb, A, pi)
    T, K = logb.shape
    m = logb.max(axis=1)
    if not np.all(np.isfinite(m)):
        raise FloatingPointError("an observation has zero density under every state")
    b = np.exp(logb - m[:, None])                     # b~_t(k) in (0, 1]
    filtered = np.empty((T, K))
    predicted = np.empty((T, K))
    logc = np.empty(T)
    p = pi.copy()                                     # Pr(s_0) before seeing x_0
    for t in range(T):
        predicted[t] = p
        a = p * b[t]                                  # alpha~_t = predict * update
        c = a.sum()
        if not (c > 0.0 and np.isfinite(c)):
            raise FloatingPointError(f"scaled forward pass underflowed at t={t}")
        filtered[t] = a / c
        logc[t] = np.log(c) + m[t]
        p = filtered[t] @ A                           # Chapman-Kolmogorov prediction for t+1
    return ForwardResult(filtered, predicted, logc)


def backward_reference(logb, A, logc) -> np.ndarray:
    """Scaled backward recursion beta_hat_t(i) = sum_j A_ij b~_{t+1}(j) beta_hat_{t+1}(j) / c~_{t+1}."""
    logb = np.asarray(logb, float)
    A = np.asarray(A, float)
    T, K = logb.shape
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    c = np.exp(np.asarray(logc) - m)
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (b[t + 1] * beta[t + 1]) / c[t + 1]
    return beta


def posterior_reference(logb, A, pi) -> PosteriorResult:
    """Smoothed state probabilities gamma and summed pair probabilities xi (the E-step of Baum-Welch)."""
    logb, A, pi = _prep(logb, A, pi)
    fw = forward_reference(logb, A, pi)
    beta = backward_reference(logb, A, fw.logc)
    T, K = logb.shape
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    c = np.exp(fw.logc - m)
    gamma = fw.filtered * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi_sum = np.zeros((K, K))
    for t in range(T - 1):
        xi_sum += fw.filtered[t][:, None] * A * (b[t + 1] * beta[t + 1])[None, :] / c[t + 1]
    return PosteriorResult(gamma, xi_sum, fw.loglik, fw.filtered, fw.predicted, fw.logc, beta)


def viterbi_reference(logb, A, pi) -> tuple[np.ndarray, float]:
    """Most probable state path argmax_s Pr(s_1..s_T | x_1..x_T) by dynamic programming in log space:
    delta_t(j) = max_i [delta_{t-1}(i) + log A_ij] + log b_t(j)."""
    logb, A, pi = _prep(logb, A, pi)
    T, K = logb.shape
    with np.errstate(divide="ignore"):
        logA, logpi = np.log(A), np.log(pi)
    delta = logpi + logb[0]
    psi = np.zeros((T, K), dtype=np.int64)
    for t in range(1, T):
        scores = delta[:, None] + logA                 # scores[i, j]: best path ending in i, then i -> j
        psi[t] = np.argmax(scores, axis=0)
        delta = scores[psi[t], np.arange(K)] + logb[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path, float(delta.max())


def forward_backward_log(logb, A, pi) -> PosteriorResult:
    """Fully log-space forward-backward (no scaling). Exact, slower; the fallback for pathological inputs."""
    logb, A, pi = _prep(logb, A, pi)
    T, K = logb.shape
    with np.errstate(divide="ignore"):
        logA, logpi = np.log(A), np.log(pi)
    la = np.empty((T, K))
    la[0] = logpi + logb[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + logb[t]
    norm = logsumexp(la, axis=1)                        # log p(x_1..x_t)
    ll = float(norm[-1])
    lb = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(logA + (logb[t + 1] + lb[t + 1])[None, :], axis=1)
    lg = la + lb - ll
    gamma = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    xi_sum = np.zeros((K, K))
    for t in range(T - 1):
        xi_sum += np.exp(la[t][:, None] + logA + (logb[t + 1] + lb[t + 1])[None, :] - ll)
    filtered = np.exp(la - norm[:, None])
    logc = np.diff(np.r_[0.0, norm])
    predicted = np.empty((T, K))
    predicted[0] = pi
    predicted[1:] = filtered[:-1] @ A
    return PosteriorResult(gamma, xi_sum, ll, filtered, predicted, logc, None)


def ffbs_reference(filtered, A, u) -> np.ndarray:
    """Forward-filtering backward-sampling (Carter and Kohn 1994; Fruhwirth-Schnatter 1994): draw one state path
    from Pr(s_1..s_T | x_1..x_T) using Pr(s_t | s_{t+1}, x_1..x_t) proportional to alpha_hat_t(i) A[i, s_{t+1}].
    ``u`` are T uniforms (inverse-CDF sampling, so results are reproducible across implementations)."""
    filtered = np.asarray(filtered, float)
    T, K = filtered.shape
    s = np.empty(T, dtype=np.int64)
    s[-1] = min(int(np.searchsorted(np.cumsum(filtered[-1]), u[-1] * filtered[-1].sum(), side="right")), K - 1)
    for t in range(T - 2, -1, -1):
        w = filtered[t] * A[:, s[t + 1]]
        s[t] = min(int(np.searchsorted(np.cumsum(w), u[t] * w.sum(), side="right")), K - 1)
    return s


# ------------------------------------------------------------------------------------------------ compiled kernels

@njit(cache=True)
def _forward_nb(logb, A, pi):  # pragma: no cover - compiled
    T, K = logb.shape
    filtered = np.empty((T, K))
    predicted = np.empty((T, K))
    logc = np.empty(T)
    p = pi.copy()
    for t in range(T):
        m = -np.inf
        for k in range(K):
            if logb[t, k] > m:
                m = logb[t, k]
        if not np.isfinite(m):
            return filtered, predicted, logc, False
        s = 0.0
        for k in range(K):
            predicted[t, k] = p[k]
            a = p[k] * np.exp(logb[t, k] - m)
            filtered[t, k] = a
            s += a
        if not (s > 0.0) or not np.isfinite(s):
            return filtered, predicted, logc, False
        for k in range(K):
            filtered[t, k] /= s
        logc[t] = np.log(s) + m
        for j in range(K):
            acc = 0.0
            for i in range(K):
                acc += filtered[t, i] * A[i, j]
            p[j] = acc
    return filtered, predicted, logc, True


@njit(cache=True)
def _backward_xi_nb(logb, A, filtered, logc):  # pragma: no cover - compiled
    T, K = logb.shape
    beta = np.empty((T, K))
    xi_sum = np.zeros((K, K))
    for k in range(K):
        beta[T - 1, k] = 1.0
    tmp = np.empty(K)
    for t in range(T - 2, -1, -1):
        m = -np.inf
        for k in range(K):
            if logb[t + 1, k] > m:
                m = logb[t + 1, k]
        c = np.exp(logc[t + 1] - m)
        for j in range(K):
            tmp[j] = np.exp(logb[t + 1, j] - m) * beta[t + 1, j] / c
        for i in range(K):
            acc = 0.0
            for j in range(K):
                acc += A[i, j] * tmp[j]
                xi_sum[i, j] += filtered[t, i] * A[i, j] * tmp[j]
            beta[t, i] = acc
    return beta, xi_sum


@njit(cache=True)
def _viterbi_nb(logb, logA, logpi):  # pragma: no cover - compiled
    T, K = logb.shape
    delta = np.empty(K)
    new = np.empty(K)
    psi = np.zeros((T, K), dtype=np.int64)
    for k in range(K):
        delta[k] = logpi[k] + logb[0, k]
    for t in range(1, T):
        for j in range(K):
            best = -np.inf
            arg = 0
            for i in range(K):
                v = delta[i] + logA[i, j]
                if v > best:
                    best = v
                    arg = i
            psi[t, j] = arg
            new[j] = best + logb[t, j]
        for j in range(K):
            delta[j] = new[j]
    path = np.empty(T, dtype=np.int64)
    best = -np.inf
    arg = 0
    for k in range(K):
        if delta[k] > best:
            best = delta[k]
            arg = k
    path[T - 1] = arg
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path, best


@njit(cache=True)
def _ffbs_nb(filtered, A, u):  # pragma: no cover - compiled
    T, K = filtered.shape
    s = np.empty(T, dtype=np.int64)
    w = np.empty(K)
    tot = 0.0
    for k in range(K):
        tot += filtered[T - 1, k]
    acc = 0.0
    s[T - 1] = K - 1
    for k in range(K):
        acc += filtered[T - 1, k]
        if u[T - 1] * tot < acc:
            s[T - 1] = k
            break
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for i in range(K):
            w[i] = filtered[t, i] * A[i, s[t + 1]]
            tot += w[i]
        acc = 0.0
        s[t] = K - 1
        for i in range(K):
            acc += w[i]
            if u[t] * tot < acc:
                s[t] = i
                break
    return s


# --------------------------------------------------------------------------------------------- public dispatchers

def forward(logb, A, pi) -> ForwardResult:
    """Filtered and predicted state probabilities and the one-step predictive log densities."""
    logb, A, pi = _prep(logb, A, pi)
    if HAVE_NUMBA:
        f, p, lc, ok = _forward_nb(logb, A, pi)
        if ok:
            return ForwardResult(f, p, lc)
    else:
        try:
            return forward_reference(logb, A, pi)
        except FloatingPointError:
            pass
    r = forward_backward_log(logb, A, pi)
    return ForwardResult(r.filtered, r.predicted, r.logc)


def posterior(logb, A, pi, keep_beta: bool = False) -> PosteriorResult:
    """Forward-backward: smoothed gamma, summed xi and the log-likelihood (Baum-Welch E-step)."""
    logb, A, pi = _prep(logb, A, pi)
    if HAVE_NUMBA:
        f, p, lc, ok = _forward_nb(logb, A, pi)
        if ok:
            beta, xi_sum = _backward_xi_nb(logb, A, f, lc)
            gamma = f * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            return PosteriorResult(gamma, xi_sum, float(lc.sum()), f, p, lc, beta if keep_beta else None)
    else:
        try:
            r = posterior_reference(logb, A, pi)
            if not keep_beta:
                r.beta = None
            return r
        except FloatingPointError:
            pass
    return forward_backward_log(logb, A, pi)


def viterbi(logb, A, pi) -> tuple[np.ndarray, float]:
    """Most probable state path and its joint log probability log p(x, s*)."""
    logb, A, pi = _prep(logb, A, pi)
    if HAVE_NUMBA:
        with np.errstate(divide="ignore"):
            path, lp = _viterbi_nb(logb, np.log(A), np.log(pi))
        return path, float(lp)
    return viterbi_reference(logb, A, pi)


def ffbs(filtered, A, u) -> np.ndarray:
    """One posterior draw of the state path given the forward filter (see :func:`ffbs_reference`)."""
    filtered = np.ascontiguousarray(filtered, float)
    A = np.ascontiguousarray(A, float)
    u = np.ascontiguousarray(u, float)
    if HAVE_NUMBA:
        return _ffbs_nb(filtered, A, u)
    return ffbs_reference(filtered, A, u)


# ------------------------------------------------------------------- time-varying transition matrices (change tests)

@njit(cache=True)
def _posterior_tv_nb(logb, As, aidx, pi):  # pragma: no cover - compiled
    """Forward-backward when transition t-1 -> t uses As[aidx[t]] (aidx[0] unused). Returns gamma, per-matrix
    xi sums, loglik, ok flag."""
    T, K = logb.shape
    nA = As.shape[0]
    filt = np.empty((T, K))
    logc = np.empty(T)
    p = pi.copy()
    for t in range(T):
        if t > 0:
            Am = As[aidx[t]]
            for j in range(K):
                acc = 0.0
                for i in range(K):
                    acc += filt[t - 1, i] * Am[i, j]
                p[j] = acc
        m = -np.inf
        for k in range(K):
            if logb[t, k] > m:
                m = logb[t, k]
        s = 0.0
        for k in range(K):
            a = p[k] * np.exp(logb[t, k] - m)
            filt[t, k] = a
            s += a
        if not (s > 0.0) or not np.isfinite(s):
            return filt, np.zeros((nA, K, K)), 0.0, False
        for k in range(K):
            filt[t, k] /= s
        logc[t] = np.log(s) + m
    beta = np.ones((T, K))
    xi = np.zeros((nA, K, K))
    tmp = np.empty(K)
    for t in range(T - 2, -1, -1):
        Am = As[aidx[t + 1]]
        m = -np.inf
        for k in range(K):
            if logb[t + 1, k] > m:
                m = logb[t + 1, k]
        c = np.exp(logc[t + 1] - m)
        for j in range(K):
            tmp[j] = np.exp(logb[t + 1, j] - m) * beta[t + 1, j] / c
        for i in range(K):
            acc = 0.0
            for j in range(K):
                acc += Am[i, j] * tmp[j]
                xi[aidx[t + 1], i, j] += filt[t, i] * Am[i, j] * tmp[j]
            beta[t, i] = acc
    gamma = filt * beta
    for t in range(T):
        s = 0.0
        for k in range(K):
            s += gamma[t, k]
        for k in range(K):
            gamma[t, k] /= s
    ll = 0.0
    for t in range(T):
        ll += logc[t]
    return gamma, xi, ll, True


def posterior_time_varying(logb, As, aidx, pi) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward-backward with a transition matrix that switches between ``As[m]`` according to ``aidx[t]``
    (the matrix used for the move into t). Returns (gamma, xi sums per matrix, loglik)."""
    logb = np.ascontiguousarray(logb, float)
    As = np.ascontiguousarray(As, float)
    aidx = np.ascontiguousarray(aidx, np.int64)
    pi = np.ascontiguousarray(pi, float)
    if HAVE_NUMBA:
        g, xi, ll, ok = _posterior_tv_nb(logb, As, aidx, pi)
        if ok:
            return g, xi, float(ll)
    # reference: explicit loops in NumPy
    T, K = logb.shape
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    filt = np.empty((T, K))
    logc = np.empty(T)
    p = pi.copy()
    for t in range(T):
        if t > 0:
            p = filt[t - 1] @ As[aidx[t]]
        a = p * b[t]
        c = a.sum()
        if not c > 0:
            raise FloatingPointError("time-varying forward pass underflowed")
        filt[t] = a / c
        logc[t] = np.log(c) + m[t]
    c = np.exp(logc - m)
    beta = np.ones((T, K))
    xi = np.zeros((len(As), K, K))
    for t in range(T - 2, -1, -1):
        Am = As[aidx[t + 1]]
        nxt = b[t + 1] * beta[t + 1] / c[t + 1]
        beta[t] = Am @ nxt
        xi[aidx[t + 1]] += filt[t][:, None] * Am * nxt[None, :]
    g = filt * beta
    return g / g.sum(axis=1, keepdims=True), xi, float(logc.sum())


def expected_transitions_by_step(filtered, logb, A, logc, beta) -> np.ndarray:
    """xi_t(i, j) for every t (T-1 x K x K); memory O(T K^2). Used for windowed transition counts."""
    logb = np.asarray(logb, float)
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    c = np.exp(np.asarray(logc) - m)
    nxt = (b[1:] * beta[1:]) / c[1:, None]
    return filtered[:-1, :, None] * np.asarray(A)[None, :, :] * nxt[:, None, :]
