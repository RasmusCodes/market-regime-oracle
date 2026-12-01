"""Discrete-time, finite-state Markov chains, from scratch.

Notation (derivations in docs/tutorial/01_markov_chains.md):

    P[i, j] = Pr(s_{t+1} = j | s_t = i)       row-stochastic transition matrix, K x K
    p_t      row vector of state probabilities  p_{t+1} = p_t P,  p_{t+n} = p_t P^n
    pi       stationary distribution            pi = pi P,  sum(pi) = 1

Everything here is plain NumPy; scipy is used only for chi-square tail probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = [
    "validate_transition_matrix", "stationary_distribution", "n_step", "expected_durations", "duration_pmf",
    "mean_first_passage_times", "spectral_gap", "mixing_half_life", "entropy_rate", "is_reversible", "simulate",
    "count_transitions", "fit_mle", "sojourn_times", "anderson_goodman_test", "markov_order_test",
    "geometric_sojourn_test", "MarkovChain",
]


def validate_transition_matrix(P, atol: float = 1e-8) -> np.ndarray:
    """Return P as a float array after checking it is square, non-negative and row-stochastic."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"transition matrix must be square, got shape {P.shape}")
    if np.any(P < -atol) or not np.all(np.isfinite(P)):
        raise ValueError("transition matrix has negative or non-finite entries")
    rows = P.sum(axis=1)
    if not np.allclose(rows, 1.0, atol=atol):
        raise ValueError(f"rows must sum to 1, got {rows}")
    return np.clip(P, 0.0, None)


def stationary_distribution(P, method: str = "linear", tol: float = 1e-13, max_iter: int = 100_000) -> np.ndarray:
    """Stationary distribution pi with pi = pi P and sum(pi) = 1.

    method="linear": solve the K equations (P^T - I) pi^T = 0 with one equation replaced by sum(pi) = 1
        (exact when the chain has a single recurrent class).
    method="eig":    left eigenvector of P for the eigenvalue closest to 1, normalised to sum to 1.
    method="power":  iterate p <- p P from the uniform vector (converges at rate |lambda_2|^n).
    """
    P = validate_transition_matrix(P)
    K = P.shape[0]
    if method == "linear":
        M = P.T - np.eye(K)
        M[-1, :] = 1.0                       # replace the last balance equation by the normalisation
        rhs = np.zeros(K)
        rhs[-1] = 1.0
        pi = np.linalg.lstsq(M, rhs, rcond=None)[0]
    elif method == "eig":
        w, V = np.linalg.eig(P.T)
        k = int(np.argmin(np.abs(w - 1.0)))
        pi = np.real(V[:, k])
        pi = pi / pi.sum()
    elif method == "power":
        pi = np.full(K, 1.0 / K)
        for _ in range(max_iter):
            nxt = pi @ P
            if np.abs(nxt - pi).sum() < tol:
                pi = nxt
                break
            pi = nxt
    else:
        raise ValueError(f"unknown method {method!r}")
    pi = np.clip(np.real(pi), 0.0, None)
    return pi / pi.sum()


def n_step(P, n: int) -> np.ndarray:
    """n-step transition matrix P^n (Chapman-Kolmogorov: P^(m+n) = P^m P^n)."""
    return np.linalg.matrix_power(validate_transition_matrix(P), int(n))


def expected_durations(P) -> np.ndarray:
    """Expected sojourn time of each state, 1 / (1 - P_ii), in time steps.

    The time spent in state i before leaving is geometric: Pr(D = d) = P_ii^(d-1) (1 - P_ii), d = 1, 2, ...
    """
    p = np.diag(validate_transition_matrix(P))
    with np.errstate(divide="ignore"):
        return np.where(p < 1.0, 1.0 / (1.0 - p), np.inf)


def duration_pmf(p_stay: float, d_max: int) -> np.ndarray:
    """Geometric sojourn-time probabilities Pr(D = d) for d = 1..d_max."""
    d = np.arange(1, d_max + 1)
    return (1.0 - p_stay) * p_stay ** (d - 1)


def mean_first_passage_times(P) -> np.ndarray:
    """Matrix M with M[i, j] = expected number of steps to first reach j starting from i (i != j) and
    M[i, i] = expected return time 1 / pi_i (Kac's lemma), via the fundamental matrix
    Z = (I - P + 1 pi)^-1:  M[i, j] = (Z[j, j] - Z[i, j]) / pi_j  (Kemeny and Snell 1960)."""
    P = validate_transition_matrix(P)
    K = P.shape[0]
    pi = stationary_distribution(P)
    Z = np.linalg.inv(np.eye(K) - P + np.outer(np.ones(K), pi))
    M = (np.diag(Z)[None, :] - Z) / pi[None, :]
    M[np.diag_indices(K)] = 1.0 / pi
    return M


def spectral_gap(P) -> tuple[float, np.ndarray]:
    """1 - |lambda_2| and the eigenvalues sorted by modulus. The distance to stationarity shrinks like
    |lambda_2|^n, so the gap measures how fast the chain forgets where it started."""
    w = np.linalg.eigvals(validate_transition_matrix(P))
    w = w[np.argsort(-np.abs(w))]
    lam2 = float(np.abs(w[1])) if len(w) > 1 else 0.0
    return 1.0 - lam2, w


def mixing_half_life(P) -> float:
    """Steps for the slowest-decaying deviation from stationarity to halve: log(1/2) / log|lambda_2|."""
    gap, w = spectral_gap(P)
    lam2 = 1.0 - gap
    if lam2 <= 0:
        return 0.0
    if lam2 >= 1:
        return np.inf
    return float(np.log(0.5) / np.log(lam2))


def entropy_rate(P, pi=None) -> float:
    """H = -sum_i pi_i sum_j P_ij log P_ij (nats per step): 0 for a deterministic chain."""
    P = validate_transition_matrix(P)
    pi = stationary_distribution(P) if pi is None else np.asarray(pi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * np.log(P), 0.0)
    return float(-(pi[:, None] * terms).sum())


def is_reversible(P, atol: float = 1e-10) -> bool:
    """Detailed balance pi_i P_ij = pi_j P_ji. Every 2-state chain is reversible."""
    P = validate_transition_matrix(P)
    pi = stationary_distribution(P)
    F = pi[:, None] * P
    return bool(np.allclose(F, F.T, atol=atol))


def simulate(P, T: int, pi0=None, rng=None) -> np.ndarray:
    """Draw a state path s_0..s_{T-1} by inverse-CDF sampling from the rows of P."""
    P = validate_transition_matrix(P)
    rng = np.random.default_rng(rng)
    K = P.shape[0]
    pi0 = stationary_distribution(P) if pi0 is None else np.asarray(pi0, float)
    cdf = np.cumsum(P, axis=1)
    u = rng.random(T)
    s = np.empty(T, dtype=np.int64)
    s[0] = min(int(np.searchsorted(np.cumsum(pi0), u[0], side="right")), K - 1)
    for t in range(1, T):
        s[t] = min(int(np.searchsorted(cdf[s[t - 1]], u[t], side="right")), K - 1)
    return s


def count_transitions(states, K: int | None = None) -> np.ndarray:
    """N[i, j] = number of t with s_t = i and s_{t+1} = j (negative states mark gaps and are skipped)."""
    s = np.asarray(states, dtype=np.int64)
    K = int(s.max()) + 1 if K is None else K
    a, b = s[:-1], s[1:]
    ok = (a >= 0) & (b >= 0)
    N = np.zeros((K, K))
    np.add.at(N, (a[ok], b[ok]), 1.0)
    return N


@dataclass
class TransitionFit:
    P: np.ndarray
    counts: np.ndarray
    se: np.ndarray            # multinomial standard errors sqrt(p (1 - p) / n_i)
    loglik: float


def fit_mle(states, K: int | None = None, pseudo_count: float = 0.0) -> TransitionFit:
    """Maximum likelihood (pseudo_count = 0) or posterior-mean (Dirichlet(1 + pseudo_count - 1)) estimate.

    The likelihood of an observed path factorises over rows: L(P) = prod_i prod_j P_ij^{n_ij}. Maximising each
    row subject to sum_j P_ij = 1 with a Lagrange multiplier gives P_ij = n_ij / n_i.
    """
    N = count_transitions(states, K)
    K = N.shape[0]
    Np = N + pseudo_count
    rows = Np.sum(axis=1, keepdims=True)
    P = np.where(rows > 0, Np / np.where(rows > 0, rows, 1.0), 1.0 / K)
    n_i = N.sum(axis=1, keepdims=True)
    se = np.sqrt(np.where(n_i > 0, P * (1 - P) / np.where(n_i > 0, n_i, 1.0), np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = float(np.where(N > 0, N * np.log(P), 0.0).sum())
    return TransitionFit(P=P, counts=N, se=se, loglik=ll)


def sojourn_times(states) -> dict:
    """Run lengths per state. Returns {state: {"complete": array, "censored": array}}; the first and last runs
    are censored (we do not see when they started or ended)."""
    s = np.asarray(states)
    if len(s) == 0:
        return {}
    change = np.flatnonzero(np.diff(s) != 0) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(s)]
    out: dict = {}
    for idx, (a, b) in enumerate(zip(starts, ends)):
        k = int(s[a])
        d = out.setdefault(k, {"complete": [], "censored": []})
        (d["censored"] if idx == 0 or idx == len(starts) - 1 else d["complete"]).append(int(b - a))
    return {k: {kk: np.asarray(v, dtype=np.int64) for kk, v in d.items()} for k, d in out.items()}


def anderson_goodman_test(count_list) -> dict:
    """Test that G groups (e.g. two sub-periods) share one transition matrix (Anderson and Goodman 1957).

    For each row i the G x K table of counts n^g_ij is a contingency table; under H0 the row probabilities are
    equal across groups. Likelihood-ratio statistic  2 sum_g sum_i sum_j n^g_ij log(phat^g_ij / phat_ij),
    Pearson statistic  sum_g sum_i n^g_i (phat^g_ij - phat_ij)^2 / phat_ij, both chi-square with
    sum_i (G_i - 1)(m_i - 1) degrees of freedom, where G_i counts groups that visit row i and m_i the
    destinations with positive pooled probability.
    """
    Ns = [np.asarray(N, float) for N in count_list]
    K = Ns[0].shape[0]
    pooled = sum(Ns)
    lr = pearson = 0.0
    df = 0
    for i in range(K):
        rows = np.array([N[i] for N in Ns if N[i].sum() > 0])
        if len(rows) < 2:
            continue
        p_pool = pooled[i] / pooled[i].sum()
        keep = p_pool > 0
        n_g = rows.sum(axis=1, keepdims=True)
        p_g = rows / n_g
        with np.errstate(divide="ignore", invalid="ignore"):
            lr += 2.0 * np.where(rows[:, keep] > 0, rows[:, keep] * np.log(p_g[:, keep] / p_pool[keep]), 0.0).sum()
        pearson += (n_g * (p_g[:, keep] - p_pool[keep]) ** 2 / p_pool[keep]).sum()
        df += (len(rows) - 1) * (int(keep.sum()) - 1)
    return {"lr": float(lr), "pearson": float(pearson), "df": int(df),
            "p_lr": float(stats.chi2.sf(lr, df)) if df > 0 else np.nan,
            "p_pearson": float(stats.chi2.sf(pearson, df)) if df > 0 else np.nan}


def markov_order_test(states, K: int | None = None) -> dict:
    """H0: s_{t+1} is independent of s_t (order 0) against a first-order chain. G-test on the transition table:
    G = 2 sum n_ij log(n_ij n / (n_i. n_.j)), chi-square with (K-1)^2 df (rows/columns with no counts dropped)."""
    N = count_transitions(states, K)
    r, c = N.sum(1), N.sum(0)
    keep_r, keep_c = r > 0, c > 0
    N = N[np.ix_(keep_r, keep_c)]
    n = N.sum()
    E = np.outer(N.sum(1), N.sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        G = 2.0 * np.where(N > 0, N * np.log(N / E), 0.0).sum()
    df = (N.shape[0] - 1) * (N.shape[1] - 1)
    return {"G": float(G), "df": int(df), "p_value": float(stats.chi2.sf(G, df)) if df > 0 else np.nan}


def geometric_sojourn_test(durations, p_stay: float | None = None, n_bins: int = 12) -> dict:
    """Compare observed complete sojourn times with the geometric law a first-order chain implies.

    p_stay defaults to the MLE 1 - 1/mean(D). Pearson chi-square on bins of equal geometric probability
    (last bin open); df = bins - 1 - (1 if p_stay was estimated). Also reports the coefficient of variation:
    a geometric law has CV = sqrt(p_stay) < 1, while heavy-tailed (semi-Markov) sojourns push it above.
    """
    d = np.asarray(durations, dtype=float)
    d = d[d >= 1]
    n = len(d)
    if n < 10:
        return {"n": n, "p_value": np.nan, "chi2": np.nan, "df": 0, "p_stay": np.nan, "cv": np.nan, "cv_geom": np.nan}
    estimated = p_stay is None
    if estimated:
        p_stay = 1.0 - 1.0 / d.mean()
    # bin edges at geometric quantiles so expected counts are roughly equal
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.ceil(np.log1p(-qs) / np.log(p_stay)).astype(int))
    edges = edges[edges >= 1]
    cuts = np.r_[0, edges, np.inf]
    obs = np.array([np.sum((d > lo) & (d <= hi)) for lo, hi in zip(cuts[:-1], cuts[1:])], float)
    cdf = lambda x: 1.0 - p_stay ** x if np.isfinite(x) else 1.0  # noqa: E731
    exp = n * np.array([cdf(hi) - cdf(lo) for lo, hi in zip(cuts[:-1], cuts[1:])])
    keep = exp > 0
    chi2 = float(((obs[keep] - exp[keep]) ** 2 / exp[keep]).sum())
    df = int(keep.sum() - 1 - (1 if estimated else 0))
    return {"n": n, "chi2": chi2, "df": df, "p_value": float(stats.chi2.sf(chi2, df)) if df > 0 else np.nan,
            "p_stay": float(p_stay), "cv": float(d.std(ddof=1) / d.mean()), "cv_geom": float(np.sqrt(p_stay)),
            "observed": obs.tolist(), "expected": exp.tolist(), "bin_edges": [float(c) for c in cuts]}


@dataclass
class MarkovChain:
    """Convenience wrapper. ``MarkovChain([[0.9, 0.1], [0.3, 0.7]]).stationary()`` -> [0.75, 0.25]."""
    P: np.ndarray
    labels: list = field(default_factory=list)

    def __post_init__(self):
        self.P = validate_transition_matrix(self.P)
        if not self.labels:
            self.labels = [f"S{k}" for k in range(self.P.shape[0])]

    @property
    def K(self) -> int:
        return self.P.shape[0]

    def stationary(self, method: str = "linear") -> np.ndarray:
        return stationary_distribution(self.P, method)

    def n_step(self, n: int) -> np.ndarray:
        return n_step(self.P, n)

    def durations(self) -> np.ndarray:
        return expected_durations(self.P)

    def first_passage(self) -> np.ndarray:
        return mean_first_passage_times(self.P)

    def simulate(self, T: int, pi0=None, rng=None) -> np.ndarray:
        return simulate(self.P, T, pi0, rng)

    def distribution_path(self, p0, n: int) -> np.ndarray:
        """p_0, p_0 P, ..., p_0 P^n stacked as an (n+1) x K array."""
        out = np.empty((n + 1, self.K))
        out[0] = np.asarray(p0, float)
        for t in range(n):
            out[t + 1] = out[t] @ self.P
        return out

    def summary(self) -> dict:
        gap, eig = spectral_gap(self.P)
        return {"stationary": self.stationary().tolist(), "expected_durations": self.durations().tolist(),
                "spectral_gap": gap, "eigenvalues": [complex(e) for e in eig], "half_life": mixing_half_life(self.P),
                "entropy_rate": entropy_rate(self.P), "reversible": is_reversible(self.P)}
