"""Has the transition matrix changed? Tests and monitors, from scratch.

1. :func:`transition_change_test` - likelihood-ratio test of H0 "one transition matrix" against H1 "A1 before tau,
   A2 from tau on", holding the emission distributions fixed (the question is about regime dynamics, not about what
   the regimes look like). Both hypotheses are fitted by EM on the transition probabilities only. The p-value comes
   from the chi-square(K(K-1)) approximation and, optionally, a parametric bootstrap that simulates from H0.
2. :func:`scan_transition_change` - the same statistic maximised over candidate dates (sup-LR, Andrews 1993);
   because the break date is searched, only the bootstrap p-value is valid.
3. :func:`rolling_transition_estimates` - transition probabilities re-estimated in trailing windows using only data
   up to each window end (real-time), with Dirichlet credible intervals from expected transition counts.
4. :func:`cusum_monitor` - Page's one-sided CUSUM on standardised out-of-sample predictive log densities: alarms
   when the model starts to explain new data worse than it explained its training data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import kernels
from .model import HiddenMarkovModel

__all__ = ["fit_transition_segments", "transition_change_test", "scan_transition_change",
           "rolling_transition_estimates", "cusum_monitor"]


def fit_transition_segments(logb, segment_of_step, n_segments: int, pi, A0, max_iter: int = 200, tol: float = 1e-9,
                            pseudo: float = 1e-6) -> tuple[np.ndarray, float]:
    """EM for segment-specific transition matrices with fixed emissions. ``segment_of_step[t]`` (t >= 1) says which
    matrix governs the move into t. Returns (As, loglik)."""
    K = logb.shape[1]
    As = np.repeat(np.asarray(A0, float)[None], n_segments, axis=0)
    prev = -np.inf
    ll = -np.inf
    for _ in range(max_iter):
        _, xi, ll = kernels.posterior_time_varying(logb, As, segment_of_step, pi)
        if ll - prev <= tol * max(1.0, abs(ll)):
            break
        prev = ll
        counts = xi + pseudo
        As = counts / counts.sum(axis=2, keepdims=True)
    return As, float(ll)


def _lr_at(logb, tau, pi, A, max_iter):
    T = logb.shape[0]
    seg0 = np.zeros(T, np.int64)
    A0, ll0 = fit_transition_segments(logb, seg0, 1, pi, A, max_iter)
    seg1 = (np.arange(T) >= tau).astype(np.int64)
    A12, ll1 = fit_transition_segments(logb, seg1, 2, pi, A0[0], max_iter)
    return 2.0 * max(ll1 - ll0, 0.0), A0[0], A12, ll0, ll1


def transition_change_test(model: HiddenMarkovModel, X, tau: int, n_boot: int = 0, rng=None,
                           max_iter: int = 200) -> dict:
    """LR test for a change of the transition matrix at row ``tau`` (emissions fixed at ``model``'s)."""
    logb = model.log_emissions(X)
    pi = model.startprob_
    K = model.K
    lr, A0, A12, ll0, ll1 = _lr_at(logb, tau, pi, model.transmat_, max_iter)
    df = K * (K - 1)
    out = {"tau": int(tau), "lr": float(lr), "df": df, "p_chi2": float(stats.chi2.sf(lr, df)),
           "A_pooled": A0.tolist(), "A_before": A12[0].tolist(), "A_after": A12[1].tolist(),
           "loglik_h0": ll0, "loglik_h1": ll1}
    if n_boot > 0:
        rng = np.random.default_rng(rng)
        h0 = model.copy()
        h0.transmat_ = A0
        boot = []
        for _ in range(n_boot):
            Xb, _ = h0.sample(len(logb), rng)
            lb = h0.log_emissions(Xb)
            boot.append(_lr_at(lb, tau, pi, A0, max_iter)[0])
        boot = np.asarray(boot)
        out["p_boot"] = float((1 + np.sum(boot >= lr)) / (1 + n_boot))
        out["boot_quantiles"] = {q: float(np.quantile(boot, q)) for q in (0.5, 0.9, 0.95, 0.99)}
    return out


def scan_transition_change(model: HiddenMarkovModel, X, candidates, n_boot: int = 49, rng=None,
                           max_iter: int = 150) -> dict:
    """sup-LR over candidate break rows; bootstrap distribution of the supremum under H0."""
    logb = model.log_emissions(X)
    pi = model.startprob_
    cand = [int(c) for c in candidates]
    lrs = []
    A0 = None
    for c in cand:
        lr, A0_, *_ = _lr_at(logb, c, pi, model.transmat_ if A0 is None else A0, max_iter)
        A0 = A0_
        lrs.append(lr)
    lrs = np.asarray(lrs)
    best = int(np.argmax(lrs))
    out = {"candidates": cand, "lr": lrs.tolist(), "sup_lr": float(lrs[best]), "argmax": cand[best],
           "df": model.K * (model.K - 1)}
    if n_boot > 0:
        rng = np.random.default_rng(rng)
        h0 = model.copy()
        h0.transmat_ = A0
        sups = []
        for _ in range(n_boot):
            Xb, _ = h0.sample(len(logb), rng)
            lb = h0.log_emissions(Xb)
            sups.append(max(_lr_at(lb, c, pi, A0, max_iter)[0] for c in cand))
        sups = np.asarray(sups)
        out["p_boot"] = float((1 + np.sum(sups >= out["sup_lr"])) / (1 + n_boot))
        out["boot_sup_quantiles"] = {q: float(np.quantile(sups, q)) for q in (0.5, 0.9, 0.95)}
    return out


def rolling_transition_estimates(model: HiddenMarkovModel, X, window: int, step: int = 21, pseudo: float = 1.0,
                                 q=(0.05, 0.95)) -> dict:
    """Trailing-window transition matrices with emissions fixed. The window's initial distribution is the filtered
    probability at the row before the window (computed with data up to then), so each estimate uses data up to
    the window end only. Credible intervals: Beta marginals of Dirichlet(pseudo + expected counts)."""
    logb = model.log_emissions(X)
    T, K = logb.shape
    fw = kernels.forward(logb, model.transmat_, model.startprob_)
    ends, A_hat, lo, hi, counts_out = [], [], [], [], []
    for e in range(window, T + 1, step):
        s = e - window
        pi_w = model.startprob_ if s == 0 else fw.predicted[s]
        res = kernels.posterior(logb[s:e], model.transmat_, pi_w)
        C = res.xi_sum + pseudo
        rows = C.sum(axis=1, keepdims=True)
        A = C / rows
        ends.append(e - 1)
        A_hat.append(A)
        lo.append(stats.beta.ppf(q[0], C, rows - C))
        hi.append(stats.beta.ppf(q[1], C, rows - C))
        counts_out.append(res.xi_sum)
    return {"end_rows": np.asarray(ends), "A": np.asarray(A_hat), "lo": np.asarray(lo), "hi": np.asarray(hi),
            "expected_counts": np.asarray(counts_out), "window": window, "step": step}


def cusum_monitor(logc, ref_mean: float, ref_sd: float, k: float = 0.5, h: float = 8.0) -> dict:
    """Page's CUSUM for a DROP in predictive log density: z_t = (ref_mean - logc_t) / ref_sd,
    S_t = max(0, S_{t-1} + z_t - k), alarm when S_t > h (then reset). Returns the path and alarm rows."""
    z = (ref_mean - np.asarray(logc, float)) / ref_sd
    S = np.zeros(len(z))
    alarms = []
    s = 0.0
    for t, zt in enumerate(z):
        s = max(0.0, s + zt - k)
        if s > h:
            alarms.append(t)
            s = 0.0
        S[t] = s
    return {"S": S, "alarms": np.asarray(alarms, int), "k": k, "h": h}
