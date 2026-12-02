# Market Regime Oracle

Hidden market regimes with Markov chains, hidden Markov models and Bayesian inference - implemented from scratch in
NumPy, checked against hmmlearn and statsmodels, run on point-in-time market data, and tested with pre-registered
out-of-sample experiments.

**Interactive terminal:** [rasmuscodes.github.io/projects/market-regime-oracle/](https://rasmuscodes.github.io/projects/market-regime-oracle/)
- today's regime probabilities from four models, a state-count slider (2-10 regimes), a replay of what the model knew
in real time against what it says with hindsight, the regime-aware portfolios with a live cost slider, every
pre-registered test, and a math lab that runs the forward-backward, Viterbi and Baum-Welch algorithms in the browser.

## What it found (test period 2013-2026; 1995-2026 for the 1926+ market series)

The hypotheses and decision rules were pushed to GitHub ([pre-registration](docs/PREREGISTRATION.md), commit
`6224a56`) before any test-period number existed. Full results: [reports/REPORT.md](reports/REPORT.md).

| Question | Answer |
|---|---|
| Do regimes persist? | **Yes.** A six-state HMM beats the same mixture without dynamics by 0.12-0.25 nats of predictive log-likelihood per day (t 8.5-10.9). |
| Do regime probabilities predict realised volatility? | **Partly.** The SPY-only HMM beats EWMA at 5 and 21 days (Holm p 0.002 and 0.02) and matches HAR and GARCH; the four-input model does not beat EWMA; the VIX is best. |
| Do regime-aware allocations improve risk-adjusted returns? | **No.** Best regime strategy Sharpe 0.81 vs 0.74 for 60/40 (p = 0.19, Holm 0.58); no gain over simple volatility targeting; regime mean-variance fails after costs. |
| Are regimes stable across estimation windows? | **Moderately.** Adjusted Rand index 0.65-0.67 between consecutive 10-year windows; the number of regimes and the transition matrix change over time (sup-LR bootstrap p = 0.02). |
| Does the model see crises coming? | **No.** It recognises them about when realised volatility does; as a predictor of a 10% fall it is no better than realised volatility or a 200-day moving average. |

Out-of-sample likelihood keeps improving up to six states for daily data: what an HMM finds in returns is largely a
discretised, persistent volatility state plus short-lived states for fat tails - useful for forecasting risk, not for
timing crises. On the last day in the data (25 November 2026) the models disagree: the four-input models put the
stress probability near 1%, the SPY-only models at 21-71%.

## What is implemented

* **Math engine** (`regime_oracle.markov`, `regime_oracle.hmm`): Markov chains (estimation, three stationary-law
  solvers, durations, first-passage times, homogeneity and order tests); HMM forward (scaled and log-space), backward,
  smoothing, pair probabilities, Viterbi, forward-filtering backward-sampling; Baum-Welch with Gaussian, multivariate
  Gaussian, Gaussian-mixture and autoregressive emissions; Hamilton's switching-mean AR (augmented state, MLE);
  Bayesian Gibbs sampler with R-hat and ESS; online filtering, fixed-lag smoothing, walk-forward estimation; AIC, BIC,
  out-of-sample likelihood; transition-matrix change tests (LR, sup-LR with bootstrap, rolling Dirichlet, CUSUM);
  rule-based regime labelling. Compiled with numba, with a line-by-line NumPy reference.
* **Checks**: brute-force path enumeration, identical answers to hmmlearn (1e-11) and statsmodels, a replication of
  Hamilton (1989), a synthetic panel with known regimes, and a JavaScript port that matches Python on 29 checks.
* **Data** (`regime_oracle.data`): Yahoo, FRED and Kenneth French sources configured in YAML, a provenance manifest,
  availability rules for point-in-time panels ([docs/DATA.md](docs/DATA.md)).
* **Research** (`regime_oracle.research`): walk-forward model runs, volatility forecasts against EWMA/HAR/GARCH/VIX,
  backtests with costs, turnover and a no-trade band against buy-and-hold, 60/40, volatility targeting and momentum,
  stability across windows, crisis timing, Bayesian uncertainty, model disagreement.
* **Tutorial** ([docs/tutorial](docs/tutorial/README.md)): eleven chapters deriving every algorithm, with figures of
  intermediate quantities.
* **Interfaces** ([docs/API.md](docs/API.md)): Python, a `regime-oracle` command line, an optional FastAPI service with
  an online-filter endpoint, standardised JSON/CSV exports with schemas, `rts.yaml` and quant-research-os run
  manifests.

## Layout

```
src/regime_oracle/   markov.py, hmm/, data/, research/, export/, api.py, cli.py, config/data.yaml
tests/               pytest suite (synthetic data; no market data needed)
scripts/             fetch_data.py, figure and golden-value generators
docs/                PREREGISTRATION.md, tutorial/, DATA.md, API.md, ARCHITECTURE.md
reports/             REPORT.md and figures
results/             dev/ and final/ experiment outputs, exports/, manifests/
schemas/             JSON Schemas of the exported documents
web/                 the terminal (vanilla JS, Plotly), js/hmm.js engine, test/ parity checks
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .
pytest -q                                                   # 73 tests, synthetic data only
python scripts/fetch_data.py                                # download and build the panels
python -m regime_oracle.research.run --phase dev            # development (train -> validation)
python -m regime_oracle.research.run --phase final          # the pre-registered test (hours)
python -m regime_oracle.research.run_advanced               # current regime, Bayes, disagreement, change tests
regime-oracle export && regime-oracle web                   # exports and the terminal's data bundle
python -m http.server -d web 8887                           # open http://127.0.0.1:8887/
```

## What is and isn't in this repository

In: all code, tests, the tutorial, the report and its figures, experiment outputs (model parameters, probabilities,
statistics, strategy performance), exports and the terminal with its derived-data bundle. Not in: market data. Yahoo
prices, Cboe's VIX, Moody's spreads and the Fama-French returns are downloaded by the scripts for research and never
redistributed row by row; `export.web.assert_policy` checks the terminal bundle. Backtests are historical simulations
with estimated costs and nothing here is investment advice.

## License

MIT (c) 2026 RasmusCodes
