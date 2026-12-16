# 5. Baum-Welch: estimating an HMM by expectation-maximisation

## Intuition

If the regime of every day were known, estimation would be easy: count transitions for $A$, take the mean and variance
of each regime's days for the emissions. The regimes are not known, but the forward-backward pass shows how *probable*
each regime was on each day. EM alternates: (E) compute those probabilities with the current parameters, (M) re-estimate
the parameters as if the probabilities were fractional counts. Each round provably does not lower the likelihood.

## Why it works

Let $\theta$ be all parameters and $q(s)$ any distribution over state paths. For every $q$,

$$\log p(x\mid\theta)=\underbrace{\sum_s q(s)\log\frac{p(x,s\mid\theta)}{q(s)}}_{\mathcal L(q,\theta)}
+\underbrace{\sum_s q(s)\log\frac{q(s)}{p(s\mid x,\theta)}}_{\mathrm{KL}(q\,\|\,p(s\mid x,\theta))\ \ge 0}.$$

* **E-step:** with $\theta^{old}$ fixed, choosing $q(s)=p(s\mid x,\theta^{old})$ makes the KL term zero, so
  $\mathcal L = \log p(x\mid\theta^{old})$.
* **M-step:** maximise $\mathcal L(q,\theta)$ over $\theta$, equivalently maximise
  $Q(\theta,\theta^{old})=\mathbb E_{s\sim p(s\mid x,\theta^{old})}[\log p(x,s\mid\theta)]$. Since KL $\ge 0$,
  $\log p(x\mid\theta^{new})\ge\mathcal L(q,\theta^{new})\ge\mathcal L(q,\theta^{old})=\log p(x\mid\theta^{old})$.

The complete-data log-likelihood is a sum of simple terms, and its expectation only needs the smoothed marginals:

$$Q=\sum_i\gamma_1(i)\log\pi_i+\sum_{t=1}^{T-1}\sum_{i,j}\xi_t(i,j)\log A_{ij}+\sum_{t=1}^{T}\sum_k\gamma_t(k)\log b_k(x_t;\theta_k).$$

## M-step formulas

The three groups of parameters separate.

* **Initial distribution.** Maximise $\sum_i\gamma_1(i)\log\pi_i$ subject to $\sum_i\pi_i=1$: $\pi_i=\gamma_1(i)$.
* **Transitions.** For each row, maximise $\sum_j N_{ij}\log A_{ij}$ with expected counts $N_{ij}=\sum_t\xi_t(i,j)$,
  subject to $\sum_jA_{ij}=1$. Lagrange: $N_{ij}/A_{ij}=\lambda_i$, so
  $$A_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)}\quad(t=1..T-1).$$
  This is chapter 1's $n_{ij}/n_{i\cdot}$ with counts replaced by expectations.
* **Gaussian emissions.** Maximise $\sum_t\gamma_t(k)\log\mathcal N(x_t;\mu_k,\Sigma_k)$:
  $\partial/\partial\mu_k$ gives the weighted mean $\mu_k=\sum_t\gamma_t(k)x_t/\sum_t\gamma_t(k)$; using
  $\partial\log|\Sigma|/\partial\Sigma^{-1}=-\Sigma$ and $\partial\,\mathrm{tr}(\Sigma^{-1}S)/\partial\Sigma^{-1}=S$
  gives the weighted covariance $\Sigma_k=\sum_t\gamma_t(k)(x_t-\mu_k)(x_t-\mu_k)^\top/\sum_t\gamma_t(k)$.

## Priors make it MAP-EM (still monotone)

* **Dirichlet pseudo-counts** $a_{ij}$ on the rows of $A$ (`transmat_prior`, and `sticky` for extra mass on the
  diagonal) add $\sum_{ij}a_{ij}\log A_{ij}$ to the objective; the M-step becomes $A_{ij}\propto N_{ij}+a_{ij}$.
* **Covariance regulariser.** The Gaussian likelihood is unbounded: put one regime on a single day and let its variance
  shrink to zero. A prior $p(\Sigma)\propto\exp(-\tfrac12\mathrm{tr}(\epsilon\Sigma^{-1}))$ turns the update into
  $\Sigma_k=(S_k+\epsilon I)/\sum_t\gamma_t(k)$ (with $S_k$ the weighted scatter), bounded below by roughly $\epsilon$.

Because these are exact maximisers of "log-likelihood + log prior", EM is monotone in that penalised objective; the
test suite asserts it on every model family (`tests/test_hmm_em.py::monotone`).

## Practicalities

* **Local optima.** EM climbs the nearest hill. Fits start from k-means++ clusters (`hmm/kmeans.py`, matching
  scikit-learn's inertia), add jittered restarts and keep the best. In walk-forward use each fit starts from the
  previous month's parameters, with full restarts once a year.
* **Label switching.** Any permutation of the states gives the same likelihood. After fitting, states are ordered by the
  volatility of the first feature, so "state 0" always means the calmest regime.
* **Stopping.** Relative change of the objective below $10^{-7}$-$10^{-8}$, or an iteration cap.
* **Cost.** One iteration is one forward-backward pass, $O(TK^2)$, plus $O(TKd^2)$ for the emissions.

## Checks

On 8,000 simulated days from a known three-state model, EM recovers the means within 0.12, variances within 20% and
the persistence within 0.02, and its decoded path matches the truth on more than 80% of days. On the same data this
implementation's optimum equals `hmmlearn`'s best of five restarts to 0.05 in log-likelihood, and the fitted means agree to 0.005.

![EM monotonicity and parameter paths](figures/05_em.png)
