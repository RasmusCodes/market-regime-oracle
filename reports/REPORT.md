# Market Regime Oracle - research report

*Data to the close of 25 November 2026 (SPY-based panel) and 30 September 2026 (Fama-French market series). The
hypotheses, models, tests and decision rules were registered in [docs/PREREGISTRATION.md](../docs/PREREGISTRATION.md)
and pushed to GitHub (commit `6224a56`, 2026-12-01 06:01 UTC) before any test-period number was computed. Every
pre-registered test is reported below, including the ones that failed. Nothing here is investment advice.*

## Summary

| Question | Answer on the test period | Key numbers |
|---|---|---|
| **Q1. Do market regimes persist?** | **Yes.** Persistence carries real predictive information. | Six-state HMMs beat the same six-component mixture *without* dynamics by 0.12 (SPY), 0.25 (CORE4) and 0.12 (1926+ market) nats of predictive log-likelihood per day out of sample; HAC t = 8.5-10.9, all Holm p < 1e-16. |
| **Q2. Can regime probabilities predict realised volatility?** | **Partly.** The SPY-only model beats EWMA (pre-registered) and roughly matches HAR and GARCH; the four-input model does not beat EWMA; the VIX is best. | QLIKE gain vs EWMA: -0.100 at 5 days (Holm p = 0.0015), -0.158 at 21 days (p = 0.018) for EQ1-G6; CORE4-G6 -0.043 and -0.109 (Holm p 0.10, 0.07). Regime forecasts add information to HAR in every encompassing regression (t up to 9.8). |
| **Q3. Do regime-aware allocations improve risk-adjusted returns?** | **No** (pre-registered test failed). | Best regime strategy: Sharpe 0.81 vs 0.74 for static 60/40, difference +0.07, bootstrap p = 0.19 (Holm 0.58). Regime mean-variance lost to everything (58x turnover a year). |
| **Q4. How stable are regimes across estimation windows?** | **Moderately.** Volatility regimes recur; the number of regimes and the finer states do not. | Adjusted Rand index between consecutive 10-year windows 0.65 (SPY) and 0.67 (CORE4), 0.45-0.47 for 5-year windows; BIC picks 3-6 states depending on the window. The transition matrix itself changed (sup-LR bootstrap p = 0.02). |
| **Q5. Does the model identify crises before they happen?** | **No - mostly after.** | The real-time signal "anticipated" 2 of 4 test-period drawdowns of 15%+, both through unrelated earlier shocks; median switch-on 31 trading days after the peak on the 1995-2026 long history. Predicting a 10% fall within 63 days, its AUC (0.57) is below 21-day realised volatility (0.64) and the 200-day-average gap (0.69). |

The shortest honest description of what an HMM finds in market data: **a persistent volatility state.** It
predicts tomorrow's distribution clearly better than a model without memory, and its volatility forecasts are
competitive with the standard econometric ones. It does not see crises coming, its regimes are not uniquely defined,
and trading on it did not beat simple risk-managed portfolios after costs in 2013-2026.

After the test (exploratory, sections 10-12): the Gibbs sampler's failure to converge turned out to be two separate
posterior modes, with the registered EM fit of the four-state model in the lower one; wider input sets (dollar, oil
and gold; market breadth) improved nothing; and a daily job keeps an append-only record of live readings from
27 November 2026.

![Real-time vs hindsight stress probability](figures/realtime_vs_hindsight.png)

## 1. Data

| Panel | Series | Span |
|---|---|---|
| Daily (SPY sessions) | SPY, QQQ, IWM, DIA, RSP, sector SPDRs, TLT, IEF, SHY, LQD, HYG, GLD, SLV, USO, DBC, UUP (Yahoo adjusted closes); S&P 500, Nasdaq, Russell 2000 and ICE dollar indices; Cboe VIX, Treasury 3-month to 30-year CMT yields, 3-month bill, Moody's Baa and Aaa spreads, Fed broad dollar index, Brent, NFCI, St. Louis stress index, NBER recessions (FRED) | 1993-01-29 to 2026-11-25 (8,515 sessions) |
| Long history | Fama-French US market return and risk-free rate (Kenneth French data library) | 1926-07-01 to 2026-09-30 (26,338 days) |

Every series carries an availability rule (same day, next business day, weekly release); the daily panel holds, for
each session, only values that were published by then, and changes after a series' last publication are missing
rather than zero (`data/pit.py`). Cross-checks: SPY's daily returns correlate 0.979 with the Fama-French market;
SPY's total return exceeds the S&P 500 price index by 1.77% a year (dividends); IEF moves -0.072% per basis point of
the 10-year yield (duration about 7). Model inputs:

* **EQ1** - SPY daily log return (%).
* **CORE4** - SPY return; VIX log change; 10-year Treasury yield change; Baa-Treasury spread change (known one day
  later), each scaled to unit-ish variance with fixed factors from the training period.
* **FF1** - US total-market daily log return, 1926 onward.

Splits: daily train 1993-2004, validation 2005-2012, **test 2013-01-02 to 2026-11-25**; long history train
1926-1969, validation 1970-1994, **test 1995-01-03 to 2026-09-30**. All test-period results are walk-forward:
parameters re-estimated on the first trading day of each month (quarter for the long history) on all earlier data,
probabilities filtered with data up to each day, decisions executed the next trading day.

## 2. The engine and how it was checked

Everything is implemented from scratch in NumPy (compiled with numba when available, with a line-by-line NumPy
reference): Markov chains, scaled and log-space forward-backward, Viterbi, FFBS, Baum-Welch for Gaussian,
multivariate Gaussian, Gaussian-mixture and autoregressive emissions, Hamilton's switching-mean AR, a Gibbs sampler,
online and fixed-lag filtering, walk-forward estimation, transition-change tests. The mathematics is derived in the
[tutorial](../docs/tutorial/README.md). Checks (90 tests in `tests/`, plus 31 checks of the browser engine in
`web/tests/`):

* Forward, backward, smoothing, pair probabilities and Viterbi equal brute-force enumeration of every state path to
  1e-10; the compiled and reference implementations agree to 1e-12 on 4,000 days.
* Same parameters, same answers as **hmmlearn** (log-likelihood to a relative 1e-11, posteriors to 1e-9, identical
  Viterbi paths, Gaussian-mixture emissions included); fitted optimum equal to hmmlearn's best of five restarts.
* **Hamilton (1989)** replicated: the MLE of the switching-mean AR(4) on US GNP reproduces his Table I
  (mu = -0.358 / 1.163, phi = 0.014, -0.058, -0.247, -0.213, sigma = 0.769, staying probabilities 0.755 / 0.904) and
  statsmodels' log-likelihood (-181.263).
* The browser engine (TypeScript) matches the Python one on 29 reference checks to machine precision; two more
  checks cover its seeded simulation and default starting values.
* **Synthetic panel with known regimes**: both BIC and out-of-sample likelihood choose the true three states; the
  transition matrix is recovered within 0.009 and volatilities within 7%; the real-time filter classifies 91.5% of
  days correctly (96.7% with hindsight smoothing) and detected all 17 crisis spells with a median delay of 2 days.

## 3. How many regimes? (E0)

![Model selection](figures/model_selection.png)

| Feature set | Walk-forward out-of-sample, best K (test period) | BIC (training fit) | AIC |
|---|---|---|---|
| EQ1 (SPY) | 6 (of 1-6) | 4 | 9 |
| CORE4 | 6 | 7 | 10 |
| FF1 (1926+) | 6 | 8 | 10 |

The pre-registered rule (best walk-forward predictive likelihood on the validation period, K = 1-6) chose **K = 6 for
all three feature sets - the edge of the search range** - and the test period confirms it. The gains beyond three or
four states are small per day (0.01-0.03 nats; on the validation period larger than one HAC standard error).
Inspection of the fitted models explains why: several of the
six states are short-lived "outlier" states (staying probabilities 0.07-0.45, about one day) with extreme means,
which model the fat-tailed and skewed shape of daily returns rather than economic regimes, and the remaining states
discretise volatility into more and more levels. "How many regimes?" therefore has no unique answer: it depends on
whether the goal is prediction (more states) or description (fewer). The BIC choices on the training sample (EQ1 3,
CORE4 4) were pre-registered as robustness variants.

## 4. Q1 - Do regimes persist? (E1)

| Model | vs mixture without dynamics, nats/day | HAC t | vs single Gaussian, nats/day | HAC t |
|---|---|---|---|---|
| EQ1-G6 | +0.119 | 8.5 | +0.285 | 5.0 |
| CORE4-G6 | +0.249 | 10.9 | +0.894 | 6.2 |
| FF1-G6 (1995-2026) | +0.119 | 10.0 | +0.249 | 5.4 |

All six pre-registered tests pass (Holm p < 1e-6); so do the robustness variants (K = 2, 3, 4: gains 0.06-0.18 nats a
day over the mixture, t 4.1-10.2). The comparison holds the emission family fixed and only removes the Markov
dependence, so the gain is the value of knowing *yesterday's regime*.

**Do sojourn times look geometric?** A first-order chain implies geometric spell lengths (coefficient of variation
about 1). Decoded spells of most states are consistent with that (chi-square p > 0.05). Exceptions: the CORE4 crash
state (63% volatility, CV 1.54 vs 0.86 under the geometric law, p = 0.004) has clustered short spells plus occasional
long ones, the calm long-history state is not geometric (p < 1e-7), and neither is one of SPY's short-lived states
(p = 0.005). A semi-Markov model with explicit duration distributions is the natural extension.

## 5. Q2 - Do regime probabilities predict realised volatility? (E2)

![QLIKE by model](figures/vol_forecast_qlike.png)

Forecast target: the sum of squared daily SPY returns over the next h days. Loss: QLIKE. Diebold-Mariano tests with
Newey-West max(h, 21) lags. Test period 2013-2026 (about 3,480 forecasts per horizon).

| Mean QLIKE (lower is better) | h = 1 | h = 5 | h = 21 |
|---|---|---|---|
| HMM-EQ1-G6 | **1.529** | 0.458 | 0.393 |
| HMM-CORE4-G6 | 1.590 | 0.516 | 0.442 |
| EWMA (0.94) | 1.621 | 0.559 | 0.551 |
| HAR-RV (levels) | 1.594 | 0.490 | 0.400 |
| GARCH(1,1) | 1.556 | 0.481 | 0.396 |
| VIX (calibrated) | 1.847 | **0.398** | **0.387** |

* **Pre-registered (Holm over four tests):** EQ1-G6 beats EWMA at 5 days (difference -0.100, p = 0.0015) and 21 days
  (-0.158, p = 0.018) - supported. CORE4-G6 does not (Holm p 0.10 and 0.07). On the validation period EQ1-G6 had only
  tied EWMA and CORE4-G6 had lost to it.
* EQ1-G6 also beats HAR (-0.031, p < 0.001) and GARCH (-0.022, p = 0.04) at 5 days; at 21 days it ties both.
* The calibrated VIX forecast is best at 5 and 21 days; implied volatility contains information the backward-looking
  models lack.
* **Encompassing:** in log RV = a + b log HAR + c log HMM, the HMM coefficient is positive and significant for every
  model at 1 and 5 days (t 2.1-9.8) and for most at 21 days - regime probabilities carry information beyond HAR.
* Long history (1995-2026): FF1-G6 beats EWMA at every horizon (p < 0.01) and ties HAR and GARCH.

## 6. Q3 - Do regime-aware allocations improve risk-adjusted returns? (E3)

![Portfolio backtest](figures/portfolio.png)

SPY / IEF / cash, one-day implementation lag, 5% no-trade band, 5 bp per unit of turnover (20 bp stressed), test
period 2013-2026. Regime strategies use CORE4-G6 (primary).

| Strategy | CAGR | Volatility | Sharpe (excess) | Max drawdown | Turnover / yr | Sharpe at 20 bp |
|---|---|---|---|---|---|---|
| BH (100% SPY) | 14.1% | 16.8% | 0.76 | -33.7% | 0.1 | 0.76 |
| STATIC 60/40 | 9.1% | 10.1% | 0.74 | -21.3% | 0.2 | 0.73 |
| VOLTGT (EWMA, 10%) | 7.9% | 8.0% | 0.77 | -16.8% | 1.0 | 0.75 |
| MOM (12-month) | 7.9% | 8.9% | 0.70 | -19.5% | 1.1 | 0.68 |
| **R-RISK** | 8.8% | 8.7% | **0.81** | -21.6% | 2.1 | 0.77 |
| R-VOLTGT | 8.2% | 8.4% | 0.77 | -18.4% | 3.0 | 0.72 |
| R-MV | 4.6% | 9.0% | 0.34 | -20.3% | 58.1 | -0.62 |

**Pre-registered test (Holm over three):** R-RISK vs STATIC +0.070 Sharpe (90% interval -0.05 to 0.22, p = 0.19,
Holm 0.58); R-VOLTGT +0.037 (Holm 0.58); R-MV -0.394 (Holm 0.98). **Not supported.** Secondary: no regime strategy
beats simple volatility targeting (R-RISK +0.036, p = 0.29; R-VOLTGT +0.002, p = 0.50); R-RISK reaches the highest
Sharpe ratio but not the smallest drawdown (VOLTGT's -16.8% is smaller). The robustness versions tell the same
story: R-RISK is ahead of STATIC by +0.05 to +0.09 in Sharpe ratio with EQ1-G6, CORE4-G4 and EQ1-G3 (p 0.13-0.24) and
by +0.03 on the 1995-2026 equity/cash version (p 0.23), and within -0.02 to +0.06 of simple volatility targeting
(p 0.20-0.62) - consistently positive against the static mix, never significant. Regime mean-variance fails
everywhere: estimated regime means flip the weights between corners (15-58x turnover a year), the well-known fragility
of mean-variance to noisy expected returns.

## 7. Q4 - How stable are regimes? (E4) and has the dynamics changed?

![Stability across windows](figures/stability.png)

* **Number of states.** BIC on rolling 10-year windows picks 3 states for SPY in most windows (4-5 since 2015), 3-6
  for CORE4 (6 in most windows after 2008), 2-4 for the long history.
* **Classification agreement** on overlapping years (adjusted Rand index, 1 = identical): 10-year windows 0.65 (SPY),
  0.67 (CORE4); 5-year windows 0.47 and 0.45; long-history 10-year windows (five-year steps) 0.35. Agreement dips
  where a window enters or leaves a crisis (the 1998-2003 windows for SPY).
* **Parameters.** Across 10-year windows the calmest state's volatility ranges from 4% to 11% and the most volatile
  state's from 23% to 79% (SPY) and 32% to 76% (CORE4); on the long history from under 1% (a state that captures
  near-zero returns on thin early trading days) to 108%. Regimes are defined relative to the window they are fitted on.

![Change detection](figures/change_detection.png)

**Transition-matrix change tests** (CORE4-G4, emissions held at the full-sample fit): a break on 1 July 2009 has
LR = 63.5 (12 df, p = 5e-9), on 2 March 2020 LR = 24.5 (p = 0.017); the scan over 1 January of 1997-2024 peaks in
2004 (sup-LR 120.8 against a bootstrap 95% point of 27.4, p = 0.02, the smallest attainable with 49 replications). The
rolling five-year staying probabilities move by 0.1-0.4: the persistence of the crash state ranges from 0.33 to 0.74.
A time-homogeneous HMM is an approximation, which is one reason walk-forward re-estimation matters.

## 8. Q5 - Crises: before or only after? (E5)

![Crisis timing](figures/crisis_timing.png)

Test-period drawdowns of 15% or more (peak to trough): Sep-Dec 2018 (-19%), Feb-Mar 2020 (-34%), Jan-Oct 2022 (-25%),
Feb-Apr 2025 (-19%).

| Signal (CORE4-G6 test) | Turned on by the peak (from off) | Median first day vs peak |
|---|---|---|
| HMM real-time stress >= 0.5 | 2 of 4 | -9 days |
| HMM hindsight (smoothed) | 0 of 4 | +31 |
| 21-day realised vol >= 25% | 0 of 4 | +31 |
| Below 200-day average | 0 of 4 | +13 |
| VIX >= 30 | 1 of 4 | +19 |

The pre-registered criterion (a majority of episodes) is **not met**, and the two "early" calls are not foresight: the
real-time signal was on for a single day on 30 May 2018 (an Italian-bond and volatility spike, 79 trading days before
the September peak) and on 29 November 2021 (the Omicron sell-off, 24 days before the January peak), and was off at
both peaks. In 2020 and 2025 it switched on together with realised volatility and the VIX, 6 and 32
trading days after the peak. On the long history (1995-2026, eight episodes) the real-time signal anticipated 1 of 8
(the 2000 peak, with realised volatility) and otherwise turned on a median 31 days after the peak.

**Prediction.** For "the index falls 10% below today's level within 63 days", the real-time stress probability has an
AUC of 0.57 (CORE4-G6) and 0.61 (EQ1-G6) against 0.64 for 21-day realised volatility, 0.60 for the VIX and 0.69 for
the 200-day-average gap; AUC(stress) - AUC(rv21) = -0.07 (p for "stress better" 0.94). On the long history the two
are equal (0.689 vs 0.684). The model recognises crises at about the same time as realised volatility does.

## 9. The current regime (25 November 2026)

![Today's probabilities](figures/today.png)

| Model | Stress probability | Most likely regime |
|---|---|---|
| CORE4-G6 (primary) | 1% | "Normal / transitional" (19% volatility), 45% |
| CORE4-G4 (BIC) | 1% (real-time model: 4%) | "Low-volatility expansion" (11%), 40% |
| EQ1-G6 | 21% | 23%-volatility state, 79% |
| EQ1-G3 (BIC) | 71% | 46%-volatility state, 71% |

The models disagree. November 2026 brought large SPY moves (-3.7% on the 20th, +4.6% on the 23rd), which the SPY-only
models read as a turbulent regime; the four-input models, which also see the VIX, the 10-year yield and the credit
spread, put most weight on normal and expansion states. (The 10-year yield for the last day was not yet published and
is marginalised out.) Across eight specifications in the test period, all agreed on "stress or not" on 66% of days;
each agreed with the majority call on 82-95% of days. Labels are produced by a rule table applied *after* estimation
(`hmm/labeling.py`); the six-state models contain one-day "outlier" states whose labels should not be read literally.

## 10. Bayesian parameter uncertainty

A Gibbs sampler (FFBS for the states, conjugate updates for transitions, means and covariances; 4 chains x 1,500
sweeps, 500 burn-in) on CORE4-G4:

* **The pre-registered run did not converge.** Split R-hat is 3.4, 4.6 and 1.6 for three of the four states (target
  below 1.01-1.05); only the 21%-volatility "recovery" state is identified consistently (staying probability 0.948,
  90% interval 0.939-0.959; expected stay 20 days, 16-24; R-hat 1.00).
* **Exploratory follow-up:** relabelling each draw against the EM solution (instead of ordering by volatility) gives
  the same R-hat (3.4, 5.3, 1.5), so the problem is not label switching but **multimodality** - chains started from
  different points settle in different posterior modes for the two calm states (10.6% and 11.3% volatility) and the
  crash state, and do not cross in 1,500 sweeps.
* Consequence: a single EM fit understates the uncertainty about these states, and today's posterior band for the
  recovery state's probability is wide (5-95%: 0.24-0.85, against 0.30 from the EM fit).

**Second follow-up (exploratory, December 2026): the EM fit is a local optimum.** The sampler now records the exact
log posterior of every kept draw, and chains are grouped into modes by pairwise split R-hat (below 1.1 = same mode).
Sixteen chains x 3,000 sweeps (1,000 burn-in, every second draw kept): chain 0 starts at the EM fit, chains 1-7 at
over-dispersed points around it, chains 8-15 at eight further EM fits from independent k-means starts
(`research.advanced.bayesian_modes`, `results/final/ADV_bayes_modes.json`).

| Mode | Chains | Mean log posterior | Split R-hat / min ESS | Equity volatility of the four states | Expected stays (days) | Stress today (5-95%) |
|---|---|---|---|---|---|---|
| A | 6 (all from dispersed starts) | -48,202.8 | 1.011 / 663 | 8.2%, 17.7%, 19.3%, 52.5% | 8.8, 3.3, 19.9, 3.4 | 2.2-5.0% |
| B | 10 (the EM start, one dispersed start, all eight EM restarts) | -48,281.7 (79 lower) | 1.004 / 1,871 | 10.6%, 11.4%, 21.1%, 53.6% | 26.6, 28.5, 19.8, 2.7 | 0.5-1.1% |

* **Within a mode the sampler converges** (split R-hat 1.00-1.01); between modes the smallest pairwise R-hat is 9.8,
  so no chain crossed in 3,000 sweeps. The "non-convergence" of the registered run was two well-separated modes.
* **Mode A fits better.** EM started from mode A's posterior mean converges in 14 iterations to a log-likelihood of
  -48,077.8, against -48,158.2 for the registered fit: 80 units higher with the same 71 parameters. Mode B is the
  registered solution: EM from its posterior mean returns to it, and all eight independent EM restarts converge to it
  (log-likelihoods within 0.0004 of each other). So restarting EM, the usual remedy, never finds the better optimum here; local
  stochastic moves from near the EM fit do. A consistency check: draws in mode B sit on average 34.5 units of log
  posterior below the EM point, close to the 35.5 (= parameters / 2) expected for a well-identified mode.
* **What differs:** mode A replaces the two calm 11% states of the registered fit with one calmer 8% state and splits
  the 18-21% range into a short-lived (3-day) and a persistent (20-day) state - more of the short "outlier state"
  structure already seen in the six-state models (section 3).
* **Today's reading does not depend on it:** both modes say "not stressed" (2-5% and 0.5-1%). The pooled band over all
  chains (0.6-4.4%) mixes the modes by how many chains happened to land in each, which is not a posterior weight; a
  proper weighting needs a marginal likelihood per mode, which was not computed.
* **What it does not change:** the pre-registered tests used the registered estimation procedure, and their results
  stand as results *of that procedure*. Whether better optimisation (mode A-type fits) would forecast better out of
  sample was not tested.

## 11. Exploratory: more inputs (dollar, oil, gold; market breadth)

The registered models use one or four inputs. Two wider input sets, run after the registered results were known
and therefore **exploratory** (no correction for the 32 tests that involve the new inputs; a nominal p < 0.05 or two
is expected by chance):

* **MACRO7** - CORE4 plus the dollar index, the oil ETF and the gold ETF (defined before registration but never fitted;
  data from April 2006).
* **BREADTH6** - CORE4 plus equal-weight minus cap-weight S&P 500 return (RSP - SPY) and the log cross-sectional
  standard deviation of the nine sector SPDR returns (defined in December 2026; data from May 2003; scales fixed from
  pre-2013 standard deviations).

Same protocol as the registered models: walk-forward on the test period 2013-01-02 to 2026-11-25, monthly refits on
all earlier data, compared with CORE4 at the same number of states (`research.run_explore`,
`results/final/EXP_features.json`). The CORE4 rows reproduce the registered numbers. Note that the wider sets start
with less training history (7 and 10 years at the first refit, against 20 for CORE4).

| Model | QLIKE, 5 days | QLIKE, 21 days | R-RISK minus STATIC, Sharpe (p) | Crisis AUC (10% fall within 63 days) | Turned on before the peak |
|---|---|---|---|---|---|
| EWMA | 0.559 | 0.551 | | | |
| 21-day realised volatility | | | | 0.638 | 0 of 4 |
| CORE4-G4 | 0.576 | 0.492 | +0.09 (0.12) | 0.581 | 1 of 4 |
| MACRO7-G4 | 0.613 | 0.538 | +0.04 (0.29) | 0.560 | 2 of 4 |
| BREADTH6-G4 | 0.583 | 0.487 | +0.01 (0.39) | 0.559 | 1 of 4 |
| CORE4-G6 | 0.516 | 0.442 | +0.07 (0.18) | 0.569 | 2 of 4 |
| MACRO7-G6 | 0.604 | 0.538 | -0.00 (0.44) | 0.477 | 3 of 4 |
| BREADTH6-G6 | 0.562 | 0.463 | -0.03 (0.60) | 0.663 | 3 of 4 |

* **Volatility: worse, not better.** MACRO7 forecasts worse than CORE4 at the same K (six-state: Diebold-Mariano
  +5.6 at 5 days and +4.1 at 21 days, p < 0.001; four-state: p = 0.03 at 5 days). BREADTH6-G6 is worse than
  CORE4-G6 at 5 days (DM +3.1, p = 0.002) and level at 21 days; BREADTH6-G4 ties CORE4-G4. None of the four beats
  EWMA (all p > 0.16). This repeats section 5, where the SPY-only model forecast volatility better than the
  four-input one.
* **Allocation: no gain.** The regime risk-switch's small edge over the static mix shrinks with the wider inputs (all
  p >= 0.29); regime mean-variance still loses 0.57-0.92 of Sharpe ratio to the static mix.
* **Crises.** BREADTH6-G6 has the highest crisis AUC of any regime model in this study (0.663, 90% interval
  0.55-0.76) and the only one above realised volatility, but the difference is not significant (+0.025, one-sided
  p = 0.27). It and MACRO7-G6 switched on before the peak in 3 of 4 drawdowns, partly because they are on more
  often: their average stress probability is 10.6% and 7.5%, against 3.5% for CORE4-G6, and MACRO7-G6's AUC (0.48)
  is no better than chance.
* All four agree with CORE4 at the same K on "stress or not" on 91-97% of days.

Adding the dollar, oil and gold or the breadth inputs fixes none of the failed hypotheses.

## 12. Live readings after the registered sample

Every number in sections 3-11 uses data to 25 November 2026 (30 September for the long history); the registered
samples are frozen in code (`REGISTERED_END` in `research/specs.py`). After that date a daily job
(`regime-oracle live refresh`, registered by `scripts/install_live_task.ps1` for 23:45 UTC) fetches new data into a
separate store, refits on the same monthly schedule as the walk-forward, filters each new day with the current fit,
and appends one row per model and day to `results/live/ledger.csv`. A recorded row is never rewritten (first write
wins), and each row carries the time it was recorded, the fit date, missing inputs and the code commit. The rows for
27 November to 7 December were computed on 8 December from the data available on each date. Of the nine closes from
8 to 18 December, seven were recorded within 16 hours; 9 December (no run that evening) and 16 December (a failed
download) were recorded the next evening, 27-31 hours after the close. Rows recorded before the label revision
(section 13) keep the old duplicate labels "(1)"/"(2)". The terminal reads the latest reading from
`results/live/live.json`. These readings are a running out-of-sample record, not part of the pre-registered tests.

## 13. What changed during development and what failed

* **State count at the boundary.** The pre-specified selection rule picked K = 6, the edge of its range; kept as
  primary, with the BIC choices as pre-registered robustness variants.
* **Stress threshold** changed from 20% to 25% annualised volatility during development, because a validation-period
  "normal" state sat at exactly 20.0%.
* **Volatility baselines.** A level HAR was added next to the log-HAR, which is badly biased at h = 1 (the target is a
  single squared return); a bug that labelled every Diebold-Mariano test as h = 21 was fixed before registration.
* **After registration** a bookkeeping error was found: the recorded EM objective added the variance regulariser of
  the unfitted template instead of the current model. It changed neither estimates nor stopping (for every research
  model that term was zero, so stopping and restart choice used the log-likelihood, as now documented); fixed.
* **Labels revised after the test** (December 2026): states whose rule-table labels coincided were numbered "(1)",
  "(2)"; they now carry their equity volatility ("Low-volatility expansion (8% vol)") and, for states that last under
  three days on average, their typical spell ("(3-day spells)"). Labels are applied after estimation and changed no
  estimate or test.
* **Failed hypotheses:** Q3 (regime allocation), Q5 (anticipation), half of Q2 (CORE4 vs EWMA); the Gibbs sampler's
  convergence on CORE4-G4 (explained afterwards as two posterior modes, section 10); regime mean-variance in every
  configuration; wider input sets (section 11).

## 14. Limitations

* One test period per panel; 2013-2026 contains four large drawdowns, so crisis statistics rest on few episodes.
* The analyst knew the broad history of 2013-2026; the pre-registration constrains choices, not knowledge.
* Gaussian emissions within regimes; daily returns force extra short-lived states (semi-Markov durations, Student-t
  or GARCH-within-regime emissions are natural extensions).
* Point-in-time rules are conservative approximations of publication times (no ALFRED vintages for daily series).
* Costs are proportional estimates; ETF borrowing, taxes and market impact at size are not modelled.
* Data are vendor data (Yahoo, Cboe via FRED, Moody's, Fama-French) used for research and not redistributed.

## 15. Reproduce

```bash
python scripts/fetch_data.py                             # data and panels (about 2 minutes)
python -m regime_oracle.research.run --phase dev         # development on train/validation
python -m regime_oracle.research.run --phase final       # the pre-registered test (hours on a laptop)
python -m regime_oracle.research.run_advanced            # sections 9-10 (--only bayes_modes: the 16-chain run)
python -m regime_oracle.research.run_explore             # section 11 (about 12 minutes)
python scripts/make_report_figures.py
regime-oracle export && regime-oracle web                # standardised exports and the terminal bundle
regime-oracle live refresh                               # section 12: extend the live ledger to the last close
```

Results: `results/dev/`, `results/final/` (JSON with provenance headers), `results/exports/` (standardised JSON/CSV),
`results/manifests/` (quant-research-os run manifests).
