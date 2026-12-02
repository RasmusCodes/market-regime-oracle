# 6. Emission distributions

The forward-backward machinery only needs the $T\times K$ matrix of log densities $\log b_k(x_t)$. Choosing the
emission family is therefore a modelling decision independent of the inference code (`hmm/emissions.py`).

## Univariate and multivariate Gaussian

$$\log\mathcal N(x;\mu,\Sigma)=-\tfrac12\left[d\log 2\pi+\log|\Sigma|+(x-\mu)^\top\Sigma^{-1}(x-\mu)\right].$$

Never invert $\Sigma$: with the Cholesky factor $\Sigma=LL^\top$, $\log|\Sigma|=2\sum_i\log L_{ii}$ and the quadratic
form is $\|z\|^2$ where $Lz=x-\mu$ is a triangular solve. This is both faster and far more accurate when $\Sigma$ is
nearly singular (strongly correlated features).

**Full or diagonal covariance.** A full matrix lets each regime have its own correlations - the point of a
multi-asset regime model (in the CORE4 model the stock-bond and stock-credit correlations differ by regime). It costs
$d(d+1)/2$ parameters per state instead of $d$.

**Missing values.** A Gaussian's marginal over the observed coordinates $O$ is $\mathcal N(\mu_O,\Sigma_{OO})$, so a
row with missing entries contributes the density of its observed part, and an all-missing row contributes 1 (log 0):
the filter then just propagates the prediction. This is how the live model handles the last trading days, when the
Treasury yield or credit spread has not been published yet. (Fitting uses complete rows.)

## Gaussian mixtures inside a regime

Daily returns within a regime are still fat-tailed. A mixture emission
$b_k(x)=\sum_m w_{km}\mathcal N(x;\mu_{km},\Sigma_{km})$ adds a second latent layer: day $t$ is in regime $k$ *and*
component $m$. The E-step responsibility factorises exactly:

$$r_t(k,m)=\Pr(s_t=k,m_t=m\mid x)=\gamma_t(k)\,\frac{w_{km}\mathcal N(x_t;\mu_{km},\Sigma_{km})}{b_k(x_t)},$$

and the M-step is the weighted-Gaussian update per component plus $w_{km}=\sum_tr_t(k,m)/\sum_t\gamma_t(k)$. Because
this is the exact E-step of the joint latent variable $(s_t,m_t)$, EM stays monotone. Checked against
`hmmlearn.GMMHMM` (identical likelihood at identical parameters, relative $10^{-11}$).

Identifiability warning: a $K$-regime model with $M$ components per regime and a $KM$-regime Gaussian model fit
similar marginal distributions; they differ only in how the dynamics tie components together.

## Parameter counts (for AIC/BIC)

| Emission | Parameters per state |
|---|---|
| Gaussian, full covariance | $d + d(d+1)/2$ |
| Gaussian, diagonal | $2d$ |
| Mixture of $M$ full Gaussians | $(M-1) + M\,(d+d(d+1)/2)$ |
| AR(p) with switching intercept, coefficients and variance | $p + 2$ |

Plus $K(K-1)$ free transition probabilities and $K-1$ initial probabilities.

## Assumptions

Gaussian emissions within a regime are an approximation; with daily returns the HMM uses extra regimes to soak up
fat tails. Chapter 9 shows the consequence: likelihood keeps rising with $K$ because the model is approximating a
continuously varying volatility with a handful of discrete levels.
