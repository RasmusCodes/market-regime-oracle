# 11. Has the transition matrix changed?

## Intuition

An HMM assumes the rules of the game are fixed: the probability of leaving a calm regime is the same in 1995 and in
2025. Market structure, monetary policy and investor behaviour change, so that assumption is tested directly for the
transition probabilities - how often and how persistently the market switches - while holding fixed what each regime
looks like.

## Likelihood-ratio test at a known date

Hold the emission parameters at their fitted values. Under $H_0$ one matrix $A$ governs every transition; under $H_1$
matrix $A^{(1)}$ governs transitions into rows before $\tau$ and $A^{(2)}$ the rest. Both are fitted by EM on the
transition probabilities only, which needs a forward-backward pass with a *time-varying* transition matrix
(`kernels.posterior_time_varying`): the recursions of chapters 2-3 with $A$ replaced by $A^{(m(t))}$, and the
expected counts $\sum_t\xi_t(i,j)$ accumulated separately per segment. The M-step is chapter 5's row normalisation per
segment. Then

$$\mathrm{LR}=2\big(\ell_1-\ell_0\big)\ \overset{a}{\sim}\ \chi^2_{K(K-1)} .$$

The approximation needs the true matrix away from the boundary (no zero entries) and long segments, so a
**parametric bootstrap** is also offered: simulate data from the fitted $H_0$ model, recompute the statistic, and use the share of
simulated statistics above the observed one.

## Unknown break date: the sup-LR scan

Searching over candidate dates $\tau_1,\dots,\tau_m$ and reporting the largest LR inflates the statistic; its null
distribution is not $\chi^2$ (Andrews 1993). `scan_transition_change` therefore calibrates the supremum by bootstrap:
each simulated series is scanned over the same candidates.

## Real-time monitoring

* **Rolling transition estimates.** In a trailing window, expected transition counts $N_{ij}$ from forward-backward
  restricted to the window (entering with the filtered probabilities from before it, so nothing after the window end is
  used) give a Dirichlet posterior $\mathrm{Dir}(1+N_{i\cdot})$ for each row and credible bands for the persistence
  $A_{kk}$ over time (`rolling_transition_estimates`).
* **CUSUM of predictive fit.** Page's CUSUM on standardised drops of the one-step log predictive density,
  $S_t=\max(0,S_{t-1}+z_t-k)$ with an alarm when $S_t>h$: detects that a model has started to explain new data worse
  than its training data, whatever the cause (`cusum_monitor`).

## Checks

On synthetic data whose transition matrix changes half way, the LR test rejects with $p<10^{-6}$; on homogeneous data
it does not, and the bootstrap p-value is well defined; the scan peaks at the true break (figure). The time-varying
recursion with two identical matrices reproduces the constant-matrix likelihood and posteriors to $10^{-12}$.

![LR scan locates a change in the transition matrix](figures/11_change.png)
