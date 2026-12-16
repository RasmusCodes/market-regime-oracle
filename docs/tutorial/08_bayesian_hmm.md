# 8. Bayesian HMMs and Gibbs sampling

## Intuition

EM returns one set of parameters. With 30 years of daily data the means of rare crisis regimes rest on a few hundred
days, and the expected duration $1/(1-A_{kk})$ is a very non-linear function of a probability close to one - small
changes in $A_{kk}$ move it a lot. A Bayesian treatment returns a *distribution* over parameters, and through it,
honest uncertainty bands for anything derived from them, including today's regime probabilities.

## Model and priors

$$A_{i\cdot}\sim\mathrm{Dir}(\alpha\mathbf 1+\kappa e_i),\quad \pi\sim\mathrm{Dir}(\alpha_\pi\mathbf 1),\quad
\mu_k\sim\mathcal N(m_0,V_0),\quad \Sigma_k\sim\mathcal{IW}(\nu_0,S_0),$$
$$s\sim\mathrm{Markov}(\pi,A),\qquad x_t\mid s_t=k\sim\mathcal N(\mu_k,\Sigma_k).$$

$\kappa>0$ ("sticky" prior) adds pseudo-observations of staying put. The default prior is centred on the data:
$m_0$ the sample mean, $V_0=4\,\mathrm{Cov}(x)$ (means within about two standard deviations), $\nu_0=d+3$ and
$S_0=(\nu_0-d-1)\mathrm{Cov}(x)$, so the prior mean of each $\Sigma_k$ is the sample covariance but carries the weight of
only a few observations.

## Full conditionals (derived from conjugacy)

Gibbs sampling draws each block from its distribution given everything else.

1. **States given parameters - forward filtering, backward sampling.** Factorise the path posterior backwards:
   $$p(s_{1:T}\mid x)=p(s_T\mid x_{1:T})\prod_{t<T}p(s_t\mid s_{t+1},x_{1:t}),\qquad
   p(s_t=i\mid s_{t+1}=j,x_{1:t})\propto\hat\alpha_t(i)\,A_{ij},$$
   because given $s_{t+1}$ the future data carry no further information about $s_t$. Run the filter, draw $s_T$ from
   $\hat\alpha_T$, then step backwards (`kernels.ffbs`). The draw is exact and costs one forward pass.
2. **Transitions given states.** The likelihood of the path in row $i$ is $\prod_jA_{ij}^{n_{ij}}$ (multinomial), the
   prior Dirichlet: the posterior is $\mathrm{Dir}(\alpha+\kappa e_i+n_{i\cdot})$.
3. **Means given covariances and states.** Combine the prior $\mathcal N(m_0,V_0)$ with $n_k$ observations of known
   covariance $\Sigma_k$ (completing the square in $\mu_k$):
   $$V_n=(V_0^{-1}+n_k\Sigma_k^{-1})^{-1},\qquad m_n=V_n\Big(V_0^{-1}m_0+\Sigma_k^{-1}\sum_{t:s_t=k}x_t\Big).$$
4. **Covariances given means and states.** Inverse-Wishart prior times Gaussian likelihood:
   $$\Sigma_k\sim\mathcal{IW}\Big(\nu_0+n_k,\ S_0+\sum_{t:s_t=k}(x_t-\mu_k)(x_t-\mu_k)^\top\Big).$$
   Sampled with the Bartlett decomposition (`sample_invwishart`): if $S^{-1}=LL^\top$ and $\mathbf A$ is lower
   triangular with $\mathbf A_{ii}=\sqrt{\chi^2_{\nu-i}}$ and standard normal entries below the diagonal, then
   $(L\mathbf A)(L\mathbf A)^\top\sim\mathcal W(\nu,S^{-1})$ and its inverse is $\mathcal{IW}(\nu,S)$. Checked against
   the analytic mean $S/(\nu-d-1)$ and scipy's sampler.

## Label switching

The posterior is invariant to relabelling the states, so a long chain can visit all $K!$ relabelled copies and
averages become meaningless. An identifiability constraint is imposed after every sweep - states sorted by the
variance of the first feature - which works when regimes differ clearly in volatility (they do here; check that the
posteriors of neighbouring variances do not overlap heavily). Alternatives such as post-hoc relabelling (Stephens
2000) are discussed in the report's limitations.

## Diagnostics

* **Split R-hat.** Split each chain in half, compare between-chain and within-chain variance:
  $\hat R=\sqrt{\big(\tfrac{n-1}{n}W+\tfrac1nB\big)/W}$; values above about 1.01-1.05 mean the chains have not mixed.
* **Effective sample size.** $\mathrm{ESS}=CN/(1+2\sum_t\rho_t)$ with the multi-chain autocorrelation $\rho_t$ summed
  with Geyer's initial monotone sequence. On an AR(1) chain with coefficient 0.8 it returns the theoretical
  $n(1-\rho)/(1+\rho)$ within 20% (`tests/test_bayes.py`).

## Parameter uncertainty in real-time probabilities

`filtered_bands` runs the forward filter once per posterior draw and reports quantiles of
$\Pr(s_t=k\mid x_{1:t},\theta^{(m)})$ across draws: the spread is how much today's regime call depends on parameters
that are only known approximately. The report shows these bands for the last two years.

![Gibbs sampler on synthetic data with known parameters](figures/08_bayes.png)
