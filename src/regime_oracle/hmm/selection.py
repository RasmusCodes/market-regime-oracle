"""Choosing the number of regimes: information criteria and out-of-sample predictive likelihood.

AIC = -2 log L + 2 p,   BIC = -2 log L + p log n,   HQC = -2 log L + 2 p log log n.

p counts free parameters: (K - 1) initial probabilities (if estimated) + K (K - 1) transition probabilities + the
emission parameters (K d means + K d (d + 1) / 2 covariances for full Gaussians). For HMMs the regularity
conditions behind these penalties fail at the boundary (a K-state model nests a (K-1)-state model only on the
boundary of the parameter space), so they are heuristics; the honest yardstick is the out-of-sample predictive
log-likelihood sum_t log p(x_t | x_1..x_{t-1}) on data not used for fitting (docs/tutorial/09_model_selection.md).
"""
from __future__ import annotations

import time

import numpy as np

from .model import HiddenMarkovModel

__all__ = ["information_criteria", "compare_state_counts"]


def information_criteria(loglik: float, n_params: int, n_obs: int) -> dict:
    return {"loglik": float(loglik), "n_params": int(n_params), "n_obs": int(n_obs),
            "aic": -2 * loglik + 2 * n_params, "bic": -2 * loglik + n_params * np.log(n_obs),
            "hqc": -2 * loglik + 2 * n_params * np.log(np.log(n_obs))}


def compare_state_counts(X_train, make_model, ks, X_test=None) -> list[dict]:
    """Fit ``make_model(k)`` for each k on X_train; report in-sample criteria and, if X_test is given, the test-set
    predictive log-likelihood per observation (filter started from the training history)."""
    X_train = np.asarray(X_train, float)
    rows = []
    for k in ks:
        t0 = time.perf_counter()
        m: HiddenMarkovModel = make_model(k).fit(X_train)
        ic = information_criteria(m.fit_info_.loglik, m.n_parameters(), len(X_train))
        row = {"k": int(k), **ic, "converged": m.fit_info_.converged, "n_iter": m.fit_info_.n_iter,
               "restarts": m.fit_info_.restart_objectives}
        if X_test is not None and len(X_test):
            tot, terms = m.oos_loglik(X_train, X_test)
            row["oos_loglik"] = tot
            row["oos_loglik_per_obs"] = tot / len(terms)
        row["seconds"] = time.perf_counter() - t0
        row["model"] = m
        rows.append(row)
    return rows
