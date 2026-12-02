# 9. How many regimes? Model selection

## Information criteria

With $\hat\ell$ the maximised log-likelihood, $p$ free parameters and $n$ observations:

$$\mathrm{AIC}=-2\hat\ell+2p,\qquad \mathrm{BIC}=-2\hat\ell+p\log n,\qquad \mathrm{HQC}=-2\hat\ell+2p\log\log n.$$

AIC estimates the expected out-of-sample Kullback-Leibler loss (it corrects the optimism of an in-sample
likelihood by $p$); BIC approximates $-2\log$ of the marginal likelihood via a Laplace approximation, and penalises
harder as $n$ grows. For a $K$-state Gaussian HMM with $d$ features and full covariances,
$p=(K-1)+K(K-1)+K\big(d+d(d+1)/2\big)$ (`HiddenMarkovModel.n_parameters`).

**Why they are only heuristics here.** Both derivations assume the true model is an interior point of a regular
parameter space. A $K$-state model nests a $(K-1)$-state model only on the boundary (one regime with zero probability,
or two identical regimes) where the parameters are not identified, so the likelihood-ratio statistic between $K-1$
and $K$ states does not follow the textbook $\chi^2$ law, and the penalty terms are approximations.

## Out-of-sample predictive likelihood

The cleaner yardstick is the score the forward filter gives to data the model has not seen:

$$\mathrm{OOS}=\sum_{t\in\text{test}}\log p(x_t\mid x_{1:t-1};\hat\theta_{\text{train}})=\sum_{t\in\text{test}}\log c_t .$$

It is a proper scoring rule (it rewards the model whose predictive density is closest to the truth), needs no
parameter counting, and with walk-forward re-estimation (parameters refitted monthly on past data) it is exactly what a
user of the model would experience. Differences between models are compared with a HAC t-test on the daily
log-score differences.

## What the data say

On the validation period (2005-2012) the walk-forward predictive likelihood of SPY returns improves from one to six
regimes; the improvement from three to six is small per day (0.017 nats) but reliable (t about 3.4). BIC on the
training sample prefers three states for SPY alone and four for the four-feature CORE4 model. The one-standard-error
rule does not stop earlier either. The interpretation, borne out by the fitted states: daily volatility moves
continuously, and an HMM approximates it with more and more discrete levels plus a few short-lived "outlier" states
that model fat tails rather than economic regimes. "How many regimes are there?" has no unique answer; it depends on
whether the goal is prediction (more) or description (fewer). The pre-registration therefore keeps the
prediction-chosen K = 6 as primary and the BIC choices as robustness variants.

## Synthetic check

On a synthetic panel generated from three regimes, both BIC and the out-of-sample likelihood select $K=3$
(`ADV_synthetic` in the results), so the selection machinery itself is not biased towards large $K$.
