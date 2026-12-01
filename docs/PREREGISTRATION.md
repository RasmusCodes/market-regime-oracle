# Pre-registration

This file fixes the hypotheses, data, models, tests and decision rules of the test-period evaluation **before** that
evaluation is run. It is committed and pushed to GitHub before any test-period result exists; the commit timestamp is
the registration time. Results that were not specified here are labelled exploratory in the report.

## 1. What has and has not been looked at

* **Built and tested before registration:** the from-scratch engine (Markov chains, forward/backward, Viterbi,
  Baum-Welch with Gaussian, multivariate Gaussian, Gaussian-mixture and autoregressive emissions, Hamilton and
  switching-intercept Markov-switching AR, Gibbs sampler, online filter, walk-forward estimation, change tests), its
  comparison with hmmlearn and statsmodels, and the data pipeline.
* **Development runs (allowed to inform choices):** training + validation data only. `results/dev/` holds model
  selection (E0) and dry runs of E1-E5 on the validation periods.
* **Not evaluated:** no walk-forward filter, forecast, backtest, crisis-timing statistic or model selection has been
  computed on the test periods (daily: 2013-01-01 onward; long history: 1995-01-01 onward).
* **Disclosed contact with test-period data:** while checking the data pipeline I printed full-sample standard
  deviations of the model inputs (to confirm the fixed scale factors), the four largest daily moves of four inputs
  (dates included 2020, 2024 and 2026), and the last six rows of the panel (November 2026). These are data-quality
  checks, not results; the scale factors were fixed from the training-period standard deviations.
* **Knowledge that cannot be removed:** the analyst knows the broad market history of 2013-2026 (for example the
  2020 crash and the 2022 rate shock) and the published regime-switching literature. Pre-registration constrains
  choices, not knowledge.

## 2. Data and splits

| Panel | Inputs | Train | Validation | Test |
|---|---|---|---|---|
| Daily (SPY sessions) | Yahoo ETF/index closes, FRED (Cboe VIX, Treasury CMT yields, Moody's Baa spread) | 1993-02-01 to 2004-12-31 | 2005-01-01 to 2012-12-31 | 2013-01-01 to the last close in the data (2026-11-25) |
| Long history | Fama-French daily market return and T-bill rate | 1926-07-01 to 1969-12-31 | 1970-01-01 to 1994-12-31 | 1995-01-01 to the last file date (2026-09-30) |

Point-in-time rules (`src/regime_oracle/config/data.yaml`, `data/pit.py`): closing values are known on their date;
Moody's spreads the next business day; weekly releases (Fed H.10, EIA, NFCI) on the following Monday/Wednesday;
changes after a series' last published observation are missing, not zero. All decisions are executed one trading day
after the information date.

Feature sets (fixed scale factors, chosen from training-period standard deviations):

* `EQ1`: SPY daily log return (%).
* `CORE4`: SPY return; VIX log change (%) / 5; 10-year Treasury yield change (bp) / 5; Baa-Treasury spread change (bp) / 2.
* `FF1`: US total market daily log return (%), 1926 onward.

## 3. Models

* Gaussian HMMs with full covariance, fitted by Baum-Welch (`min_covar` 1e-4 MAP regulariser), states ordered by
  equity volatility.
* **State count.** The development rule written before results existed was "K* = argmax of walk-forward
  out-of-sample predictive log-likelihood per day over K = 1..6 on the validation period". It chose **K* = 6 for EQ1,
  CORE4 and FF1** - the edge of the range (the likelihood keeps improving slowly with K; a one-standard-error rule
  gives 6, 5 and 6, `results/dev/E0_one_se.json`). K* = 6 is kept as the **primary** specification. The BIC choices on
  the training sample, **EQ1-G3 and CORE4-G4** (FF1: 6), are pre-registered as robustness variants, as is K = 2.
* **Walk-forward estimation.** Expanding window from the first data row; re-estimation on the first trading day of each
  month (daily panel) or quarter (long history) using only earlier rows; warm start from the previous fit, two EM
  restarts with a full random restart every 12th re-estimation; seed 0. Probabilities are filtered (data up to t).
* **Stress regime.** A state whose annualised equity volatility is at least **25%** (if none, the most volatile state).
  The stress probability is the filtered probability mass on stress states. (Changed from 20% during development:
  in the 2012 validation fit a "normal" state's volatility was 20.0%, so the label would have flipped on rounding.)

## 4. Hypotheses, tests and decision rules (test periods)

Significance level 5% throughout; families corrected with Holm's step-down method where stated.

**H1 - Regimes persist (persistence carries predictive information).** For EQ1-G6, CORE4-G6 and FF1-G6, the
walk-forward one-step predictive log-likelihood of the HMM exceeds that of (a) a 6-component Gaussian mixture without
dynamics (same walk-forward protocol) and (b) a single Gaussian. Test: one-sided HAC t-test (Newey-West, 21 lags) on
daily log-likelihood differences; Holm over the 6 tests. Descriptive: sojourn-time distributions of the decoded paths
against the geometric law a first-order chain implies (chi-square, coefficient of variation).

**H2 - Regime probabilities predict realised volatility.** Primary: the HMM forecasts (EQ1-G6 and CORE4-G6) of the
sum of squared SPY returns over the next h days have lower mean QLIKE than RiskMetrics EWMA (lambda 0.94) at h = 5 and
h = 21 - four tests, Diebold-Mariano with Newey-West max(h, 21) lags and the Harvey-Leybourne-Newbold correction,
one-sided, Holm over the four. (Both models are in the primary family because on the validation period CORE4-G6 did
worse than EWMA and EQ1-G6 about the same; choosing the better one for the test would have been selection on noise.)
Secondary (two-sided, reported without correction): the HMM forecasts (K*, BIC choice, K = 2) against HAR-RV in levels,
log-HAR, GARCH(1,1) and a calibrated VIX forecast at h = 1, 5, 21; HMM-FF1 against EWMA, HAR, log-HAR, GARCH on the long
history; encompassing regressions log RV = a + b log HAR + c log HMM with HAC t-statistics for c. (The level HAR was
added during development: the log-HAR is strongly biased at h = 1, where the target is a single squared return.)

**H3 - Regime-aware allocation improves risk-adjusted returns.** Universe SPY / IEF / cash (daily panel, test period),
one-day implementation lag, 5% no-trade band, costs 5 bp per unit of turnover (base) and 20 bp (high). Strategies:
BH (100% SPY), STATIC (60/40), VOLTGT (60/40 scaled to 10% volatility with EWMA 0.94, no leverage), MOM (12-month
time-series momentum per sleeve, monthly), and three regime strategies driven by CORE4-G6:
R-RISK (SPY 60% - 40% x stress probability, IEF 40%, rest cash), R-VOLTGT (60/40 scaled to 10% volatility with the
HMM's 21-day predictive mixture covariance) and R-MV (mean-variance, risk aversion 5, long-only, no leverage, on the
HMM's 21-day predictive mixture moments). Primary family: net Sharpe ratio (excess of cash, base costs) of each regime
strategy greater than STATIC's; stationary bootstrap (mean block 21 days, 2,000 resamples), one-sided, Holm over the
three. Secondary (reported, no correction): each regime strategy against VOLTGT, BH and MOM; the EQ1-G6 version; high
costs; the long-history equity/cash version (R-RISK = market 100% - 60% x stress probability, R-VOLTGT, R-MV against
BH, STATIC 60% market / 40% cash, VOLTGT and MOM). Maximum drawdown, Calmar ratio and turnover are reported for all.

**H4 - Regime stability across estimation windows (descriptive).** Rolling 10-year and 5-year windows (one-year steps;
10-year windows with five-year steps on the long history): BIC-selected K per window, state volatilities, means and
persistence of the K* model, and the adjusted Rand index between the Viterbi paths of consecutive windows on their
overlap and against a full-sample fit. No significance test.

**H5 - Crisis timing.** Episodes: drawdowns of the total-return index of at least 15% (peak to trough) whose trough
falls in the test period. For each episode and signal - filtered real-time stress probability >= 0.5 (CORE4-G6, EQ1-G6;
FF1-G6 on the long history), 21-day realised volatility >= 25%, VIX >= 30, index below its 200-day average, and the
hindsight (full-sample smoothed) stress probability >= 0.5 as a contrast - record the first day the signal is on
between 126 trading days before the peak and the trough, relative to the peak and to the first -10% day.
Decision rule: the model "identifies crises before they happen" if the real-time signal switches on (from off) no later
than the peak in a majority of episodes. Secondary: AUC of the real-time stress probability for "the index falls 10%
below today's level within 63 trading days" against the AUC of 21-day realised volatility; moving-block bootstrap (63
days, 1,000 resamples), one-sided p for AUC(stress) > AUC(rv21).

## 5. Descriptive analyses run after the tests (not hypothesis tests)

Current regime probabilities and forecasts from a fit on all data; regime profiles and labels (rule table in
`hmm/labeling.py`); asset performance and correlations by regime (smoothed probabilities = description; walk-forward
filtered probabilities = what was knowable); Bayesian Gibbs posterior of CORE4-G4 (4 chains, 1,500 iterations, 500
burn-in, thin 2) with filtered-probability bands; rolling transition matrices and likelihood-ratio tests of a change in
the transition matrix at 2009-07-01 and 2020-03-02 (pre-specified) plus a sup-LR scan over 1 January of 1997-2024 with
49 parametric-bootstrap replications; disagreement of stress probabilities across EQ1-G2/G3/G6, CORE4-G2/G4/G6,
EQ1-GMM2 and EQ1-MSAR2; fixed-lag smoothing trade-off; synthetic-data check of the whole pipeline.

## 6. Reporting commitments

Every test above is reported, including failures. Anything not listed here is labelled exploratory. If code errors
are found after the test run, the corrected and the original numbers are both reported with the fix described.
