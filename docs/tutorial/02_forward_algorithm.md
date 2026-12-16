# 2. Hidden Markov models and the forward algorithm

## Intuition

In markets the regime is never observed; returns, volatility and yields are. A hidden Markov model (HMM) says: a
Markov chain picks the regime, and the regime picks the distribution today's data come from. A calm regime draws small
returns, a crisis regime large ones. The question "which regime is the market in?" becomes Bayesian inference: combine what
the chain predicts from yesterday with how well each regime explains today's data.

## The model

$$s_1\sim\pi,\qquad s_t\mid s_{t-1}=i \sim A_{i\cdot},\qquad x_t\mid s_t=k\sim b_k(\cdot),$$

with $x_t$ independent of everything else given $s_t$. The joint density of data and states is a product along the
path:

$$p(x_{1:T}, s_{1:T}) = \pi_{s_1} b_{s_1}(x_1)\prod_{t=2}^{T} A_{s_{t-1}s_t}\, b_{s_t}(x_t).$$

The likelihood $p(x_{1:T})=\sum_{s_{1:T}} p(x_{1:T},s_{1:T})$ sums over $K^T$ paths - $3^{250}$ for one year of daily
data with three regimes. The forward algorithm computes it in $O(TK^2)$.

## Derivation

Define the forward variable $\alpha_t(j) = p(x_{1:t}, s_t=j)$. Condition on the previous state and use the two
independence assumptions ($s_t$ depends on the past only through $s_{t-1}$; $x_t$ only through $s_t$):

$$
\begin{aligned}
\alpha_t(j) &= \sum_i p(x_{1:t-1}, s_{t-1}=i)\; \Pr(s_t=j\mid s_{t-1}=i)\; p(x_t\mid s_t=j) \\
            &= \Big[\sum_i \alpha_{t-1}(i)A_{ij}\Big]\, b_j(x_t),\qquad \alpha_1(j)=\pi_j b_j(x_1),
\end{aligned}
$$

and $p(x_{1:T})=\sum_j\alpha_T(j)$.

**It is a Bayes filter.** Divide by $p(x_{1:t})$: $\hat\alpha_t(j)=\alpha_t(j)/p(x_{1:t}) = \Pr(s_t=j\mid x_{1:t})$,
the *filtered* probability. The recursion splits into

1. **Predict** (Chapman-Kolmogorov): $\Pr(s_t=j\mid x_{1:t-1}) = \sum_i \hat\alpha_{t-1}(i)A_{ij}$;
2. **Update** (Bayes' rule): $\hat\alpha_t(j)\propto \Pr(s_t=j\mid x_{1:t-1})\, b_j(x_t)$.

The normaliser of the update is the one-step predictive density

$$c_t = \sum_j \Big[\sum_i\hat\alpha_{t-1}(i)A_{ij}\Big] b_j(x_t) = p(x_t\mid x_{1:t-1}),$$

and the chain rule of probability gives the log-likelihood as a sum of these:
$\log p(x_{1:T}) = \sum_t \log c_t$. The same $c_t$ evaluated on data the model was not fitted on is the
out-of-sample predictive score used for model comparison (chapter 9).

## Numerical stability

The unnormalised $\alpha_t$ is a product of $t$ densities and underflows to zero after a few hundred days. Two
remedies, both implemented (`hmm/kernels.py`):

* **Scaling** (Rabiner 1989): carry $\hat\alpha_t$ and $\log c_t$ instead. Each row of
  densities is additionally divided by its maximum before exponentiating, $\tilde b_t(k)=\exp(\log b_k(x_t)-m_t)$ with
  $m_t=\max_k\log b_k(x_t)$, so $\tilde b\in(0,1]$ and the shift is added back: $\log c_t = \log\tilde c_t + m_t$.
  This handles multivariate densities that are huge or tiny.
* **Log space**: $\log\alpha_t(j) = \operatorname{logsumexp}_i(\log\alpha_{t-1}(i)+\log A_{ij}) + \log b_j(x_t)$.
  Exact but slower; used as the fallback when the scaled pass meets an observation that is impossible under every
  reachable state ($\tilde c_t = 0$).

## Implementation and checks

* `forward_reference` - one NumPy statement per equation above (the readable version).
* `_forward_nb` - the same arithmetic compiled with numba (about 100x faster for daily data); used automatically.
* `tests/test_hmm_kernels.py` enumerates all $K^T$ paths for $T=7$ and checks the likelihood, the filtered
  probabilities ($\hat\alpha_t$ equals the marginal of the enumeration on $x_{1:t}$) and the predictive
  probabilities to $10^{-10}$; the compiled, reference and log-space versions agree to $10^{-12}$ on 4,000 days;
  `tests/test_compare_libraries.py` matches `hmmlearn.GaussianHMM.score` to a relative $10^{-11}$.

## Assumptions to keep in mind

* Conditional independence: given the regime, today's data carry no memory of yesterday's. Daily returns violate this
  mildly (volatility clustering *within* a regime); the model compensates by adding states (chapter 9).
* Time-homogeneous $A$: the probability of leaving a regime does not depend on calendar time or on how long the
  regime has lasted (chapter 11 tests the first; E1 the second).

![Forward and backward quantities on a synthetic two-state series](figures/02_forward_backward.png)

![The log normalisers sum to the log-likelihood](figures/02_log_normalisers.png)
