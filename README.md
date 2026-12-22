# Market Regime Oracle

Hidden market regimes with Markov chains, hidden Markov models and Bayesian inference - implemented from scratch in
NumPy, checked against hmmlearn and statsmodels, run on point-in-time market data, and tested with pre-registered
out-of-sample experiments.

**Interactive terminal:** [rasmuscodes.github.io/projects/market-regime-oracle/](https://rasmuscodes.github.io/projects/market-regime-oracle/)
- the latest regime probabilities from four models (updated each weekday after the close), a state-count slider (2-10
regimes), a replay of what the model knew in real time against what it says with hindsight, the regime-aware
portfolios with a live cost slider, every pre-registered test, and a math lab that runs the forward-backward, Viterbi
and Baum-Welch algorithms in the browser.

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
timing crises. On the last day of the registered sample (25 November 2026) the models disagree: the four-input models
put the stress probability near 1%, the SPY-only models at 21-71%. Since then a daily job has continued the same
walk-forward and recorded every new reading in an append-only ledger ([results/live/ledger.csv](results/live/ledger.csv)).

Follow-ups after the test, labelled exploratory in the report (sections 10-12): the Gibbs sampler's failure to converge
for the four-state model is two separate posterior modes, and the registered EM fit sits in the lower one; adding the
dollar, oil and gold (MACRO7) or market breadth (BREADTH6) changes none of the answers above.

## What is implemented

* **Math engine** (`regime_oracle.markov`, `regime_oracle.hmm`): Markov chains (estimation, three stationary-law
  solvers, durations, first-passage times, homogeneity and order tests); HMM forward (scaled and log-space), backward,
  smoothing, pair probabilities, Viterbi, forward-filtering backward-sampling; Baum-Welch with Gaussian, multivariate
  Gaussian, Gaussian-mixture and autoregressive emissions; Hamilton's switching-mean AR (augmented state, MLE);
  Bayesian Gibbs sampler with R-hat and ESS; online filtering, fixed-lag smoothing, walk-forward estimation; AIC, BIC,
  out-of-sample likelihood; transition-matrix change tests (LR, sup-LR with bootstrap, rolling Dirichlet, CUSUM);
  rule-based regime labelling. Compiled with numba, with a line-by-line NumPy reference.
* **Checks**: brute-force path enumeration, identical answers to hmmlearn (1e-11) and statsmodels, a replication of
  Hamilton (1989), a synthetic panel with known regimes, and a TypeScript port that matches Python on 29 reference checks.
* **Data** (`regime_oracle.data`): Yahoo, FRED and Kenneth French sources configured in YAML, a provenance manifest,
  availability rules for point-in-time panels ([docs/DATA.md](docs/DATA.md)).
* **Research** (`regime_oracle.research`): walk-forward model runs, volatility forecasts against EWMA/HAR/GARCH/VIX,
  backtests with costs, turnover and a no-trade band against buy-and-hold, 60/40, volatility targeting and momentum,
  stability across windows, crisis timing, Bayesian uncertainty, model disagreement; exploratory follow-ups
  (posterior modes of the Gibbs sampler, wider input sets).
* **Live record** (`regime_oracle.live`): after each weekday close the four primary models take the new data, refit on
  the first trading day of each month exactly as in the test, and append one row per model to
  `results/live/ledger.csv` (first write wins: a reading is never revised). The terminal reads the newest `live.json`.
* **Tutorial** ([docs/tutorial](docs/tutorial/README.md)): eleven chapters deriving every algorithm, with figures of
  intermediate quantities.
* **Interfaces** ([docs/API.md](docs/API.md)): Python, a `regime-oracle` command line, an optional FastAPI service with
  an online-filter endpoint, standardised JSON/CSV exports with schemas, `quant-terminal.yaml` and quant-research-os run
  manifests, and SQL over all of it with DuckDB (`regime-oracle sql`).

## Layout

```
src/regime_oracle/   markov.py, hmm/, data/, research/, export/, api.py, cli.py, config/data.yaml
tests/               pytest suite (synthetic data; no market data needed)
scripts/             fetch_data.py, figure and golden-value generators
docs/                PREREGISTRATION.md, tutorial/, DATA.md, API.md, ARCHITECTURE.md
reports/             REPORT.md and figures
results/             dev/ and final/ experiment outputs, exports/, manifests/, live/ (the weekday ledger)
schemas/             JSON Schemas of the exported documents
web/                 the terminal: React + TypeScript in src/ (engine port src/engine/hmm.ts), parity tests in
                     tests/, data bundles in data/; scripts/build_web.py builds it into web/dist
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .
pytest -q                                                   # 90 tests, synthetic data only
python scripts/fetch_data.py                                # download and build the panels
python -m regime_oracle.research.run --phase dev            # development (train -> validation)
python -m regime_oracle.research.run --phase final          # the pre-registered test (hours)
python -m regime_oracle.research.run_advanced               # current regime, Bayes, disagreement, change tests
regime-oracle export && regime-oracle web                   # exports and the terminal's data bundles
pip install mini-racer==0.14.1                              # the TypeScript compiler runs in V8: no Node needed
python scripts/build_web.py --test                          # type check, 31 engine checks, build web/dist
python -m http.server -d web/dist 8887                      # open http://127.0.0.1:8887/
regime-oracle live init && regime-oracle live refresh       # continue the walk-forward to the latest close
regime-oracle sql --list                                    # DuckDB views (pip install duckdb)
```

The daily job on Windows: `scripts/install_live_task.ps1` registers a scheduled task ("regime-oracle live refresh",
every day at 23:45 UTC, which is 18:45 in New York in winter and stays fixed when the machine changes time zone) that
runs `regime-oracle live refresh --commit --push`; it commits only the live files, and only when local `main` matches
`origin/main`. A run after a day without a US session records no reading and is committed as a data refresh. Remove
the task with `powershell -ExecutionPolicy Bypass -File scripts\install_live_task.ps1 -Remove`.

FRED's public CSV endpoint has refused some scripted downloads (HTTP 403) since December 2026. The job retries a
refused series after a pause and once more at the end of the run; a series that still fails keeps its previous file,
so its newest values are missing and the filter marginalises them out. With a free
[FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) in the environment variable `FRED_API_KEY`, the job
uses the official FRED API instead. The key is read from the environment only; every stored URL and error message
shows `api_key=REDACTED`.

## Design choices

* **The terminal is React + TypeScript, built without Node.** `scripts/build_web.py` runs the official TypeScript
  compiler (5.6.3) inside V8 through [mini-racer](https://pypi.org/project/mini-racer/), type-checks in strict mode,
  bundles the modules, and loads the published UMD builds of React 18 and the cartesian Plotly bundle, each pinned by
  sha512 in `web/vendor.lock.json`. One Python environment builds and tests everything; CI repeats the type check with
  Node and npm (`npm run typecheck`) to show the two toolchains agree. The data comes in three files - the core bundle
  first, the state-count sweep and the backtests only when their tabs are opened - so the first load is about 0.8 MB
  compressed instead of 2.4 MB.
* **Files are the store; DuckDB is the query layer.** The research reads and writes Parquet, CSV and JSON, and those
  files are what is committed and versioned. `regime_oracle.sql` puts DuckDB views over them (exports, the live
  ledger, local panels) instead of keeping a database that would have to be kept in sync with the files.

## What is and isn't in this repository

In: all code, tests, the tutorial, the report and its figures, experiment outputs (model parameters, probabilities,
statistics, strategy performance), exports, the live ledger and the terminal with its derived-data bundles. Not in:
market data. Yahoo prices, Cboe's VIX, Moody's spreads and the Fama-French returns are downloaded by the scripts for
research and never redistributed row by row; `export.web.assert_policy` checks every terminal bundle and `live.json`.
Backtests are historical simulations with estimated costs and nothing here is investment advice.

## License

MIT (c) 2026 RasmusCodes
