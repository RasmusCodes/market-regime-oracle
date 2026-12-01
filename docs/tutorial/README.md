# The mathematics of hidden market regimes - a tutorial

Each chapter follows the same pattern: the intuition, the derivation step by step, where the from-scratch
implementation lives, how it is checked (against a trusted library or a case with a known answer), what the
assumptions and numerical pitfalls are, and a figure of the intermediate quantities. Figures are produced by
`python scripts/make_tutorial_figures.py`; the interactive versions are in the terminal's **Math lab** tab.

| # | Chapter | Code |
|---|---|---|
| 1 | [Markov chains](01_markov_chains.md) | `regime_oracle/markov.py` |
| 2 | [Hidden Markov models and the forward algorithm](02_forward_algorithm.md) | `hmm/kernels.py` |
| 3 | [The backward algorithm and smoothing](03_backward_smoothing.md) | `hmm/kernels.py` |
| 4 | [Viterbi decoding](04_viterbi.md) | `hmm/kernels.py` |
| 5 | [Baum-Welch: expectation-maximisation](05_baum_welch.md) | `hmm/model.py` |
| 6 | [Emission distributions](06_emissions.md) | `hmm/emissions.py` |
| 7 | [Markov-switching autoregressions](07_markov_switching_ar.md) | `hmm/msar.py` |
| 8 | [Bayesian HMMs and Gibbs sampling](08_bayesian_hmm.md) | `hmm/bayes.py` |
| 9 | [How many regimes? Model selection](09_model_selection.md) | `hmm/selection.py` |
| 10 | [Filtering, smoothing and look-ahead](10_filtering_vs_smoothing.md) | `hmm/online.py`, `data/pit.py` |
| 11 | [Has the transition matrix changed?](11_change_detection.md) | `hmm/changepoint.py` |

Notation used throughout: $K$ states, $T$ observations, $s_t \in \lbrace 1,\dots,K\rbrace$ the hidden state,
$x_t$ the observation, $A_{ij} = \Pr(s_{t+1}=j \mid s_t=i)$, $\pi_i = \Pr(s_1 = i)$,
$b_k(x) = p(x_t = x \mid s_t = k)$ the emission density, $x_{1:t} = (x_1,\dots,x_t)$.
