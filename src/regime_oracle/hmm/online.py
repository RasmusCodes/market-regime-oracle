"""Real-time regime inference: online filtering, fixed-lag smoothing and walk-forward (re-)estimation.

The distinction that matters for honest research (docs/tutorial/10_filtering_vs_smoothing.md):

* filtered   Pr(s_t | x_1..x_t)           known at the close of day t  -> usable for decisions
* fixed-lag  Pr(s_t | x_1..x_{t+L})       known L days later           -> a delayed but sharper view
* smoothed   Pr(s_t | x_1..x_T)           uses the whole sample        -> description of history only

and parameters must also be estimated from past data only. :func:`walk_forward` re-fits the model at given
positions on data strictly before each position and filters forward with those parameters until the next re-fit,
so every probability it returns was computable on its date.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import kernels
from .model import HiddenMarkovModel

__all__ = ["OnlineRegimeFilter", "fixed_lag_smoother", "walk_forward", "WalkForwardResult", "align_states"]


class OnlineRegimeFilter:
    """Streaming forward filter with fixed parameters. ``update(x_t)`` costs O(K^2)."""

    def __init__(self, model: HiddenMarkovModel, prior=None):
        self.model = model
        self.A = np.asarray(model.transmat_, float)
        self.predicted = np.asarray(model.startprob_ if prior is None else prior, float).copy()
        self.filtered = None
        self.t = 0
        self.loglik = 0.0

    def update(self, x) -> dict:
        """Bayes' rule with the one-step prediction as prior: alpha_t proportional to (alpha_{t-1} A) * b_t.
        Missing coordinates (NaN) are marginalised out; an all-NaN row only propagates the prediction."""
        logb = self.model.emission.log_prob(np.atleast_2d(np.asarray(x, float)))[0]
        m = logb.max()
        a = self.predicted * np.exp(logb - m)
        c = a.sum()
        self.filtered = a / c
        logc = float(np.log(c) + m)
        self.loglik += logc
        prior = self.predicted
        self.predicted = self.filtered @ self.A
        self.t += 1
        return {"t": self.t - 1, "prior": prior, "filtered": self.filtered.copy(),
                "predicted_next": self.predicted.copy(), "logc": logc}

    def forecast(self, h: int) -> np.ndarray:
        """Pr(s_{t+j} | x_1..x_t) for j = 1..h."""
        out = np.empty((h, len(self.predicted)))
        p = self.filtered if self.filtered is not None else self.predicted @ np.linalg.pinv(self.A)
        for j in range(h):
            p = p @ self.A
            out[j] = p
        return out


def fixed_lag_smoother(model: HiddenMarkovModel, X, lag: int) -> np.ndarray:
    """Pr(s_t | x_1..x_{t+L}) for every t (rows near the end use what is available).

    gamma_t^(L) is proportional to alpha_hat_t * beta_t^(t+L), where beta^(t+L) is the backward recursion started
    at t+L with beta = 1. All t are processed together, one lag step at a time (L vectorised steps)."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    logb = model.log_emissions(X)
    fw = kernels.forward(logb, model.transmat_, model.startprob_)
    T, K = logb.shape
    if lag <= 0:
        return fw.filtered
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    c = np.exp(fw.logc - m)
    A = model.transmat_
    beta = np.ones((T, K))
    for l in range(lag, 0, -1):
        idx = np.arange(T) + l
        ok = idx < T
        # beta(t) <- A (b_{t+l} * beta(t)) / c_{t+l} for t whose window reaches t+l
        nb = beta[ok] * b[idx[ok]] / c[idx[ok], None]
        beta[ok] = nb @ A.T
    g = fw.filtered * beta
    return g / g.sum(axis=1, keepdims=True)


def align_states(ref_means, means, ref_covs=None, covs=None) -> np.ndarray:
    """Permutation of ``means`` states that best matches ``ref_means`` (Hungarian assignment on standardised
    distances between state means and, if given, log variances). Returns perm with new[perm[k]] ~ ref[k]."""
    ref_means, means = np.atleast_2d(ref_means), np.atleast_2d(means)
    scale = np.maximum(np.abs(ref_means).mean(axis=0), 1e-12)
    D = (((ref_means[:, None, :] - means[None, :, :]) / scale) ** 2).sum(axis=2)
    if ref_covs is not None and covs is not None:
        lv_r = np.log(np.maximum(np.diagonal(ref_covs, axis1=1, axis2=2), 1e-300))
        lv = np.log(np.maximum(np.diagonal(covs, axis1=1, axis2=2), 1e-300))
        D = D + ((lv_r[:, None, :] - lv[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(D)
    perm = np.empty(len(rows), int)
    perm[rows] = cols
    return perm


@dataclass
class WalkForwardResult:
    positions: np.ndarray            # row positions (in X) of the evaluation period
    filtered: np.ndarray             # (n, K) Pr(s_t | x_1..x_t) with parameters fitted before the segment
    predicted: np.ndarray            # (n, K) Pr(s_t | x_1..x_{t-1})
    logc: np.ndarray                 # (n,)   log p(x_t | x_1..x_{t-1}): out-of-sample predictive log density
    fit_id: np.ndarray               # (n,)   index into ``fits`` of the parameters used on each row
    fits: list = field(default_factory=list)

    @property
    def oos_loglik(self) -> float:
        return float(self.logc.sum())


def walk_forward(X, make_model, refit_positions, window: int | None = None, min_train: int = 250,
                 warm_start: bool = True, keep_models: bool = True, verbose: bool = False,
                 post_fit=None, full_restart_every: int = 12) -> WalkForwardResult:
    """Expanding (``window=None``) or rolling-window re-estimation without look-ahead.

    For each refit position p (sorted), a model from ``make_model()`` is fitted on X[max(0, p - window):p] (rows
    strictly before p) and the forward filter is run from the start of that training window through the row
    before the next refit, keeping the rows >= p. The returned probabilities therefore use, on every row t,
    parameters estimated with data before the segment start and observations up to t.

    With ``warm_start`` each fit starts from the previous fit's parameters; every ``full_restart_every``-th refit
    (and the first) also runs the model's random restarts, so a poor local optimum cannot persist for long.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    T = len(X)
    pos = sorted(int(p) for p in refit_positions if min_train <= int(p) < T)
    if not pos:
        raise ValueError("no refit position leaves enough training data")
    filt, pred, logc, fid, rows = [], [], [], [], []
    fits = []
    prev = None
    for r, p in enumerate(pos):
        start = 0 if window is None else max(0, p - window)
        end = pos[r + 1] if r + 1 < len(pos) else T
        t0 = time.perf_counter()
        model = make_model()
        train = X[start:p]
        train = train[~np.isnan(train).any(axis=1)]          # fit on complete rows; the filter handles gaps
        use_prev = warm_start and prev is not None
        if use_prev and full_restart_every and r % full_restart_every != 0:
            model.n_init = 1                                  # warm start only; full restarts once per cycle
        model.fit(train, init_from=prev if use_prev else None)
        if post_fit is not None:
            post_fit(model)
        fw = model.forward(X[start:end])
        k0 = p - start
        filt.append(fw.filtered[k0:])
        pred.append(fw.predicted[k0:])
        logc.append(fw.logc[k0:])
        fid.append(np.full(end - p, r))
        rows.append(np.arange(p, end))
        info = model.fit_info_
        fits.append({"refit": r, "position": p, "train_start": start, "train_end": p, "segment_end": end,
                     "loglik": info.loglik if info else None, "n_iter": info.n_iter if info else None,
                     "converged": info.converged if info else None, "seconds": time.perf_counter() - t0,
                     "params": model.to_dict(), "model": model if keep_models else None})
        if verbose:
            print(f"walk_forward refit {r + 1}/{len(pos)} at {p}: ll={info.loglik:.1f} it={info.n_iter} "
                  f"{time.perf_counter() - t0:.2f}s")
        prev = model
    return WalkForwardResult(np.concatenate(rows), np.vstack(filt), np.vstack(pred), np.concatenate(logc),
                             np.concatenate(fid), fits)
