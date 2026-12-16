# 4. Viterbi decoding

## Intuition

Smoothed probabilities answer a question about *each day separately*. Sometimes one coherent story is wanted: the
single most probable sequence of regimes. The day-by-day argmax of $\gamma_t$ is not that sequence - it can even be
impossible (a jump the transition matrix forbids). Viterbi finds the best whole path with the same dynamic-programming
trick as the forward algorithm, replacing the sum by a maximum.

## Derivation

The goal is $\hat s_{1:T}=\arg\max_{s_{1:T}} p(s_{1:T}\mid x_{1:T}) = \arg\max_{s_{1:T}} p(x_{1:T},s_{1:T})$. Let

$$\delta_t(j)=\max_{s_{1:t-1}}\log p(x_{1:t},s_{1:t-1},s_t=j)$$

be the log probability of the best path that ends in state $j$ at time $t$. The best path into $j$ at $t$ must extend
the best path into some $i$ at $t-1$ (any other continuation could be swapped for a better one - Bellman's principle):

$$\delta_t(j)=\max_i\big[\delta_{t-1}(i)+\log A_{ij}\big]+\log b_j(x_t),\qquad
\psi_t(j)=\arg\max_i\big[\delta_{t-1}(i)+\log A_{ij}\big],$$

with $\delta_1(j)=\log\pi_j+\log b_j(x_1)$. Then $\hat s_T=\arg\max_j\delta_T(j)$ and backtracking
$\hat s_{t-1}=\psi_t(\hat s_t)$ recovers the path. Cost $O(TK^2)$, memory $O(TK)$ for the back-pointers.

## Numerical notes

Working with logs turns products into sums, so no scaling is needed and zero transition probabilities become
$-\infty$ (never chosen). Ties are broken towards the lowest state index; with continuous data they have probability
zero.

## Implementation and checks

`viterbi_reference` (vectorised over the previous state) and `_viterbi_nb` (compiled loops). Both return exactly the
argmax found by enumerating all $K^T$ paths for small problems, and `hmmlearn`'s `predict` path on 3,000 days
(`tests/test_hmm_kernels.py`, `tests/test_compare_libraries.py`).

## Viterbi path or smoothed probabilities?

The Viterbi path is a *joint* estimate (best story), $\arg\max_k\gamma_t(k)$ a *marginal* one (best guess per day,
maximising the expected number of correctly labelled days). In this project the Viterbi path is used for sojourn
times and for comparing regime classifications across estimation windows (experiment E4), where a coherent path is
what is wanted; probabilities are used everywhere else because they carry the uncertainty.

![delta differences and the decoded path](figures/04_viterbi.png)
