# 7. Markov-switching autoregressions

## Intuition

Some series have memory of their own: GDP growth, the yield curve, volatility indices. A Markov-switching
autoregression lets the *dynamics* depend on the regime: a recession regime has a lower mean growth rate (Hamilton
1989), a stressed market may mean-revert faster. Two specifications differ in what switches.

## Switching intercept: MSI(AH)-AR(p)

$$y_t = c_{s_t}+\sum_{l=1}^p\phi_{s_t,l}\,y_{t-l}+\sigma_{s_t}\varepsilon_t,\qquad\varepsilon_t\sim\mathcal N(0,1).$$

Condition on the observed lags $z_t=(1,y_{t-1},\dots,y_{t-p})$: then $y_t\mid s_t=k\sim\mathcal N(\beta_k^\top z_t,\sigma_k^2)$
is just a Gaussian emission whose mean is a regression. The forward-backward pass is unchanged
(`AutoregressiveEmission`, rows $[y_t, y_{t-1},\dots,y_{t-p}]$ from `lag_matrix`), and the M-step maximises
$\sum_t\gamma_t(k)\log\mathcal N(y_t;\beta_k^\top z_t,\sigma_k^2)$ - weighted least squares:

$$\beta_k=\Big(\sum_t\gamma_t(k)z_tz_t^\top\Big)^{-1}\sum_t\gamma_t(k)z_ty_t,\qquad
\sigma_k^2=\frac{\sum_t\gamma_t(k)(y_t-\beta_k^\top z_t)^2+\epsilon}{\sum_t\gamma_t(k)}.$$

If the AR coefficients are shared across regimes, the regression over all $(t,k)$ pairs with weights
$\gamma_t(k)/\sigma_k^2$ is solved jointly, then the variances are updated: an ECM step, still monotone.

## Switching mean: Hamilton's MSM-AR(p)

$$y_t-\mu_{s_t}=\sum_{l=1}^p\phi_l\,(y_{t-l}-\mu_{s_{t-l}})+\sigma\varepsilon_t .$$

Now today's density depends on today's *and the last p* regimes. The trick is to filter on the augmented state
$z_t=(s_t,s_{t-1},\dots,s_{t-p})$, which has $K^{p+1}$ values and is itself a Markov chain: $z_{t-1}$ can only move to
tuples that agree on the overlapping regimes, with probability $P_{s_{t-1}s_t}$; everything else is a structural zero.
The emission for tuple $z$ is
$\mathcal N\big(y_t;\ \mu_{z_0}+\sum_l\phi_l(y_{t-l}-\mu_{z_l}),\ \sigma^2\big)$, and the initial distribution is
the stationary probability of the tuple, $\pi_{z_p}\prod_{l=p}^{1}P_{z_l z_{l-1}}$ (`HamiltonMSM`). Because
$\mu$ and $\phi$ enter the mean jointly, there is no closed-form M-step; the exact likelihood is maximised directly with
L-BFGS over an unconstrained parameterisation (rows of $P$ through a softmax, $\log\sigma^2$), from several starting
points because the surface is multimodal.

## Replication: Hamilton (1989)

On Hamilton's US GNP growth series (1951Q2-1984Q4, two regimes, AR(4)) the maximum likelihood estimate here is
$\mu = (-0.358, 1.163)$, $\phi = (0.014, -0.058, -0.247, -0.213)$, $\sigma = 0.769$, staying probabilities 0.755
(recession) and 0.904 (expansion) - Hamilton's Table I - with log-likelihood $-181.263$, equal to statsmodels'
`MarkovAutoregression`. At statsmodels' parameters this implementation's filter gives its log-likelihood to $10^{-6}$
(`tests/test_compare_libraries.py::test_hamilton_1989_replication`).

## A cautionary tale: the unbounded likelihood

Fit the switching-intercept model with *regime-specific variances* to the same GNP data with statsmodels'
`MarkovRegression` and 20 random starts: it returns log-likelihood $-179.96$ with one regime's variance
$1.9\times10^{-7}$ - a spike on a handful of quarters, not an economic regime. The likelihood computed here at those exact parameters
agrees with statsmodels' to $10^{-12}$, so this is not a coding difference: the likelihood of a model with
switching variances goes to infinity as a regime's variance goes to zero around a few points. The EM here uses the variance
prior of chapter 5 and returns the economically sensible optimum ($-186.14$, variances 0.56 and 1.11) from every one
of 30 restarts. Report the regularisation whenever variances switch.

![Hamilton's recession probabilities](figures/07_hamilton.png)
