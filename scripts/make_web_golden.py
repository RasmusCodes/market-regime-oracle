"""Reference values for the browser engine (web/src/engine/hmm.ts), computed with the Python implementation.

    python scripts/make_web_golden.py      # writes web/tests/golden.json (checked by scripts/build_web.py --test)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from regime_oracle import markov
from regime_oracle.hmm import GaussianEmission, HiddenMarkovModel, fixed_lag_smoother, kernels

OUT = Path(__file__).resolve().parents[1] / "web" / "tests" / "golden.json"


def case(seed, A, pi, mu, v, T, em_init, n_iter=25):
    em = GaussianEmission(len(mu), 1, "full", min_covar=1e-6, means=np.reshape(mu, (-1, 1)),
                          covars=np.reshape(v, (-1, 1, 1)))
    m = HiddenMarkovModel(em, transmat=A, startprob=pi, order_by=None)
    X, s = m.sample(T, np.random.default_rng(seed))
    x = X[:, 0]
    logb = m.log_emissions(X)
    post = kernels.posterior_reference(logb, m.transmat_, m.startprob_)
    path, lp = kernels.viterbi_reference(logb, m.transmat_, m.startprob_)
    fl = fixed_lag_smoother(m, X, 3)
    # Baum-Welch from a given start, exactly n_iter E+M steps (tol 0), no relabelling
    em0 = GaussianEmission(len(mu), 1, "full", min_covar=1e-6, means=np.reshape(em_init["mu"], (-1, 1)),
                           covars=np.reshape(em_init["v"], (-1, 1, 1)))
    start = HiddenMarkovModel(em0, transmat=em_init["A"], startprob=em_init["pi"], order_by=None)
    fit = HiddenMarkovModel(em0.copy(), n_init=1, max_iter=n_iter, tol=0.0, order_by=None).fit(X, init_from=start)
    return {"x": x.tolist(), "A": A, "pi": pi, "mu": mu, "v": v,
            "loglik": post.loglik, "filtered": post.filtered.tolist(), "gamma": post.gamma.tolist(),
            "xiSum": post.xi_sum.tolist(), "logc": post.logc.tolist(), "viterbi": path.tolist(), "viterbi_logprob": lp,
            "fixedLag3": fl.tolist(),
            "em": {"init": em_init, "n_iter": n_iter, "A": fit.transmat_.tolist(), "pi": fit.startprob_.tolist(),
                   "mu": fit.emission.means[:, 0].tolist(), "v": fit.emission.covars[:, 0, 0].tolist(),
                   "loglik": fit.fit_info_.loglik, "history": fit.fit_info_.history}}


def main():
    P = [[0.95, 0.04, 0.01], [0.05, 0.9, 0.05], [0.02, 0.08, 0.9]]
    golden = {
        "markov": {"P": P, "stationary": markov.stationary_distribution(P).tolist(),
                   "durations": markov.expected_durations(P).tolist(), "P5": markov.n_step(P, 5).tolist()},
        "hmm2": case(7, [[0.97, 0.03], [0.08, 0.92]], [0.9, 0.1], [0.05, -0.15], [0.5, 3.0], 400,
                     {"A": [[0.9, 0.1], [0.1, 0.9]], "pi": [0.5, 0.5], "mu": [0.0, 0.1], "v": [0.8, 2.0]}),
        "hmm3": case(11, [[0.98, 0.015, 0.005], [0.02, 0.96, 0.02], [0.01, 0.04, 0.95]], [0.6, 0.3, 0.1],
                     [0.06, 0.0, -0.25], [0.45, 1.2, 4.5], 500,
                     {"A": [[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]], "pi": [1 / 3, 1 / 3, 1 / 3],
                      "mu": [0.1, 0.0, -0.1], "v": [0.3, 1.0, 3.0]}),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
