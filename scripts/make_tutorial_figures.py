"""Figures for docs/tutorial: intermediate quantities of every algorithm on synthetic data with a known answer
(plus Hamilton's GNP data, which is public US national-accounts data shipped with statsmodels).

    python scripts/make_tutorial_figures.py        # writes docs/tutorial/figures/*.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from regime_oracle import markov  # noqa: E402
from regime_oracle.hmm import (BayesianGaussianHMM, GaussianEmission, HamiltonMSM, HiddenMarkovModel,  # noqa: E402
                               fixed_lag_smoother, gaussian_hmm, kernels, transition_change_test)

OUT = Path(__file__).resolve().parents[1] / "docs" / "tutorial" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "text.parse_math": False})
C = ["#2f6db5", "#d07a2b", "#3a9a5b", "#b3403a", "#7a5ab8", "#6b6b6b"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def truth_model():
    A = np.array([[0.97, 0.03], [0.08, 0.92]])
    em = GaussianEmission(2, 1, means=[[0.05], [-0.15]], covars=[[[0.5]], [[3.0]]])
    return HiddenMarkovModel(em, transmat=A, startprob=[0.9, 0.1], order_by=None)


def fig_markov():
    P = np.array([[0.95, 0.04, 0.01], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
    ch = markov.MarkovChain(P, ["calm", "normal", "stress"])
    path = ch.distribution_path([0, 0, 1.0], 120)
    pi = ch.stationary()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for k in range(3):
        ax[0].plot(path[:, k], color=C[k], label=ch.labels[k])
        ax[0].axhline(pi[k], color=C[k], ls=":", lw=1)
    ax[0].set(title="p_t = p_0 P^t from 'stress' converges to pi", xlabel="steps", ylabel="probability")
    ax[0].legend(frameon=False)
    rng = np.random.default_rng(0)
    s = ch.simulate(200_000, rng=rng)
    soj = markov.sojourn_times(s)[2]["complete"]
    d = np.arange(1, 41)
    ax[1].bar(d, np.bincount(soj, minlength=41)[1:41] / len(soj), color=C[3], alpha=0.5, label="simulated sojourns")
    ax[1].plot(d, markov.duration_pmf(P[2, 2], 40), color="k", lw=1.2, label="geometric (1 - p) p^(d-1)")
    ax[1].set(title="Time spent in 'stress' is geometric, mean 1/(1-p_ii) = 10", xlabel="days")
    ax[1].legend(frameon=False)
    save(fig, "01_markov.png")


def fig_forward_backward():
    m = truth_model()
    rng = np.random.default_rng(4)
    X, s = m.sample(300, rng)
    logb = m.log_emissions(X)
    r = kernels.posterior_reference(logb, m.transmat_, m.startprob_)
    fig, ax = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True)
    ax[0].plot(X[:, 0], color="k", lw=0.7)
    ax[0].fill_between(np.arange(300), -8, 8, where=s == 1, color=C[3], alpha=0.12, step="mid", label="true state 1")
    ax[0].set(ylim=(-6, 6), title="observations x_t (true high-volatility spells shaded)")
    ax[0].legend(frameon=False, loc="upper left")
    ax[1].plot(r.predicted[:, 1], color=C[1], lw=1, label="predicted Pr(s_t=1 | x_1..x_{t-1})")
    ax[1].plot(r.filtered[:, 1], color=C[0], lw=1, label="filtered Pr(s_t=1 | x_1..x_t)  (alpha_hat)")
    ax[1].set(title="forward pass: predict, then update with the emission density", ylim=(-0.03, 1.03))
    ax[1].legend(frameon=False, loc="upper left")
    ax[2].plot(np.log(r.beta[:, 1] / r.beta[:, 0]), color=C[4], lw=1)
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set(title="backward pass: log beta_t(1)/beta_t(0) = evidence from the future for state 1")
    ax[3].plot(r.filtered[:, 1], color=C[0], lw=1, label="filtered")
    ax[3].plot(r.gamma[:, 1], color=C[3], lw=1.3, label="smoothed gamma_t = alpha_hat * beta_hat")
    ax[3].set(title="smoothing uses the future: earlier switches, fewer false alarms", ylim=(-0.03, 1.03), xlabel="t")
    ax[3].legend(frameon=False, loc="upper left")
    save(fig, "02_forward_backward.png")
    # log normalisers
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.plot(r.logc, color=C[2], lw=0.8)
    ax.set(title="log c_t = log p(x_t | x_1..x_{t-1}): the log-likelihood is their sum "
                 f"({r.loglik:.2f}; enumeration agrees to 1e-10 on small T)", xlabel="t")
    save(fig, "02_log_normalisers.png")


def fig_viterbi():
    m = truth_model()
    rng = np.random.default_rng(9)
    X, s = m.sample(120, rng)
    logb = m.log_emissions(X)
    T, K = logb.shape
    logA = np.log(m.transmat_)
    delta = np.zeros((T, K))
    delta[0] = np.log(m.startprob_) + logb[0]
    for t in range(1, T):
        delta[t] = (delta[t - 1][:, None] + logA).max(axis=0) + logb[t]
    path, _ = kernels.viterbi(logb, m.transmat_, m.startprob_)
    gamma = m.predict_proba(X)
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    ax[0].plot(delta[:, 1] - delta[:, 0], color=C[4])
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set(title="delta_t(1) - delta_t(0): best path ending in state 1 minus best path ending in state 0")
    ax[1].step(np.arange(T), s, where="mid", color="k", lw=1, label="true path")
    ax[1].step(np.arange(T), path + 0.04, where="mid", color=C[3], lw=1.2, label="Viterbi path (joint argmax)")
    ax[1].plot(gamma[:, 1], color=C[0], lw=0.9, alpha=0.8, label="smoothed Pr(s_t = 1) (marginal)")
    ax[1].set(xlabel="t", yticks=[0, 1])
    ax[1].legend(frameon=False, loc="center right")
    save(fig, "04_viterbi.png")


def fig_em():
    m = truth_model()
    rng = np.random.default_rng(1)
    X, _ = m.sample(3000, rng)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    hs = []
    for seed, persist in enumerate([0.5, 0.6, 0.7, 0.8, 0.9, 0.97]):
        mm = gaussian_hmm(2, 1, n_init=1, random_state=seed, init_persistence=persist, max_iter=400, tol=1e-10).fit(X)
        h = np.asarray(mm.fit_info_.history)
        hs.append(h)
        ax[0].plot(h, lw=1, color=C[seed % len(C)], label=f"start A_ii = {persist}")
    lo = min(h[0] for h in hs)
    hi = max(h[-1] for h in hs)
    ax[0].set(title="EM never decreases the (penalised) log-likelihood", xlabel="iteration", ylabel="log L",
              ylim=(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)), xscale="symlog")
    ax[0].legend(frameon=False, fontsize=7)
    # parameter trajectory: re-run with a hook
    em = GaussianEmission(2, 1)
    model = HiddenMarkovModel(em, n_init=1, random_state=3, max_iter=1, init_persistence=0.6, order_by=None)
    traj = []
    model.fit(X)
    for _ in range(80):
        traj.append([model.emission.covars[0, 0, 0], model.emission.covars[1, 0, 0], model.transmat_[0, 0],
                     model.transmat_[1, 1]])
        model.max_iter = 1
        model.n_init = 1
        model.fit(X, init_from=model)
    traj = np.asarray(traj)
    ax[1].plot(traj[:, 0], color=C[0], label="sigma^2 state 0 (true 0.5)")
    ax[1].plot(traj[:, 1], color=C[3], label="sigma^2 state 1 (true 3.0)")
    ax[1].plot(traj[:, 2] * 3, color=C[2], ls="--", label="3 x A_00 (true 0.97)")
    ax[1].plot(traj[:, 3] * 3, color=C[1], ls="--", label="3 x A_11 (true 0.92)")
    ax[1].set(title="parameter paths over EM iterations", xlabel="iteration")
    ax[1].legend(frameon=False, fontsize=7)
    save(fig, "05_em.png")


def fig_hamilton():
    try:
        from statsmodels.tsa.regime_switching.tests.test_markov_autoregression import rgnp
    except ImportError:
        return
    y = np.asarray(rgnp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = HamiltonMSM(2, 4).fit(y, rng=0)
    p = h.regime_probabilities(y, "smoothed")[:, 0]
    f = h.regime_probabilities(y, "filtered")[:, 0]
    t = 1951.25 + np.arange(4, len(y)) * 0.25 + 0.25
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(t, f, color=C[0], lw=1, label="filtered Pr(recession regime)")
    ax.plot(t, p, color=C[3], lw=1.4, label="smoothed")
    for a, b in [(1953.5, 1954.25), (1957.5, 1958.25), (1960.25, 1961.0), (1969.75, 1970.75), (1973.75, 1975.0),
                 (1980.0, 1980.5), (1981.5, 1982.75)]:
        ax.axvspan(a, b, color="k", alpha=0.08)
    ax.set(title="Hamilton (1989) switching-mean AR(4) on US GNP growth, maximum likelihood fit (NBER recessions shaded)",
           xlabel="year", ylim=(-0.03, 1.03))
    ax.legend(frameon=False)
    save(fig, "07_hamilton.png")


def fig_bayes():
    m = truth_model()
    rng = np.random.default_rng(2)
    X, _ = m.sample(1500, rng)
    b = BayesianGaussianHMM(2, n_iter=1200, burn=300, thin=1, n_chains=3, random_state=5).fit(X)
    D = b.draws
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3))
    for c in range(D["A"].shape[0]):
        ax[0].plot(D["A"][c, :, 1, 1], lw=0.5, color=C[c])
    ax[0].axhline(0.92, color="k", ls=":")
    ax[0].set(title="trace of A_11 (3 chains; true 0.92)", xlabel="draw")
    dur = 1 / (1 - D["A"][:, :, 1, 1].reshape(-1))
    ax[1].hist(dur, bins=50, color=C[3], alpha=0.7)
    ax[1].axvline(1 / (1 - 0.92), color="k", ls=":")
    ax[1].set(title="posterior of expected duration, state 1 (true 12.5)")
    sd1 = np.sqrt(D["covs"][:, :, 1, 0, 0].reshape(-1))
    ax[2].hist(sd1, bins=50, color=C[0], alpha=0.7)
    ax[2].axvline(np.sqrt(3.0), color="k", ls=":")
    ax[2].set(title="posterior of sigma_1 (true 1.73)")
    save(fig, "08_bayes.png")


def fig_fixed_lag():
    m = truth_model()
    rng = np.random.default_rng(11)
    X, s = m.sample(20000, rng)
    lags = [0, 1, 2, 3, 5, 10, 20, 50]
    acc, fa = [], []
    for L in lags:
        p = fixed_lag_smoother(m, X, L)[:, 1]
        acc.append(np.mean((p >= 0.5) == (s == 1)))
        fa.append(np.mean(p[s == 0] >= 0.5))
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(lags, acc, "o-", color=C[0], label="accuracy of the state call")
    ax.plot(lags, 1 - np.asarray(fa), "s--", color=C[3], label="1 - false-alarm rate")
    ax.set(xscale="symlog", xlabel="lag L (days of hindsight)", title="what waiting L days buys: Pr(s_t | x_1..x_{t+L})")
    ax.legend(frameon=False)
    save(fig, "10_fixed_lag.png")


def fig_change():
    rng = np.random.default_rng(3)
    em = GaussianEmission(2, 1, means=[[0.0], [0.0]], covars=[[[0.5]], [[4.0]]])
    a = HiddenMarkovModel(em.copy(), transmat=[[0.99, 0.01], [0.05, 0.95]], startprob=[0.5, 0.5], order_by=None)
    b = HiddenMarkovModel(em.copy(), transmat=[[0.9, 0.1], [0.3, 0.7]], startprob=[0.5, 0.5], order_by=None)
    X = np.vstack([a.sample(1500, rng)[0], b.sample(1500, rng)[0]])
    taus = list(range(300, 2701, 100))
    lrs = [transition_change_test(a, X, t)["lr"] for t in taus]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(taus, lrs, "o-", color=C[4])
    ax.axvline(1500, color="k", ls=":", label="true change")
    ax.set(xlabel="candidate break row tau", ylabel="LR statistic", title="likelihood-ratio scan for a change in A")
    ax.legend(frameon=False)
    save(fig, "11_change.png")


if __name__ == "__main__":
    fig_markov()
    fig_forward_backward()
    fig_viterbi()
    fig_em()
    fig_hamilton()
    fig_bayes()
    fig_fixed_lag()
    fig_change()
