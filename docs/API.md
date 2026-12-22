# Interfaces: Python, command line, HTTP, files

## Python

```python
from regime_oracle.hmm import gaussian_hmm, OnlineRegimeFilter, walk_forward
m = gaussian_hmm(3, 1, n_init=4).fit(X)          # Baum-Welch; states ordered by volatility
m.predict_proba(X, "filtered")                    # Pr(s_t | x_1..x_t)   - real time
m.predict_proba(X, "smoothed")                    # Pr(s_t | x_1..x_T)   - hindsight
path, logp = m.decode(X)                          # Viterbi
f = OnlineRegimeFilter(m); f.update(x_new)        # streaming update, NaN inputs marginalised
```

Main modules: `regime_oracle.markov`, `regime_oracle.hmm` (model, emissions, kernels, msar, bayes, online,
selection, changepoint, labeling), `regime_oracle.data`, `regime_oracle.research`, `regime_oracle.export`.

## Command line

```
regime-oracle data fetch | build
regime-oracle research --phase dev|final [--only E0 E1 ...]
regime-oracle advanced [--only current ksweep bayes bayes_pivot disagreement change fixed_lag synthetic]
regime-oracle export            # standardised files below
regime-oracle web               # web/data/bundle.json (+ bundle_ksweep.json, bundle_portfolio.json) for the terminal
regime-oracle current [--spec CORE4-G6]
regime-oracle live init         # once: seed the live state from the registered walk-forward
regime-oracle live refresh [--no-fetch] [--commit] [--push] [--log FILE]
regime-oracle sql "SELECT ..." [--format table|csv|json] | --list
regime-oracle serve [--port 8820]
```

`live refresh` fetches the new closes into `data/live`, continues the walk-forward of the four primary models (refit on
the first trading day of each month, as in the test), appends to `results/live/ledger.csv` and rewrites
`results/live/live.json`, `web/data/live.json` and `results/exports/regime_state_latest.json`. With `--commit` it
commits only those files, and only when local `main` matches `origin/main`.

`sql` needs DuckDB (`pip install "regime-oracle[sql]"`). Views: `ledger`, `live_realtime`, `regime_history`,
`experiments`, `crisis_timing`, `portfolio_summary`, `model_selection`, `volatility_forecast_losses`, and, when the
local files exist, `portfolio_returns`, `panel_daily`, `panel_french`, `panel_daily_live`. From Python:
`regime_oracle.sql.connect()` returns a DuckDB connection with those views; `regime_oracle.sql.query(sql)` returns a
DataFrame. Example:

```sql
SELECT as_of, spec_id, stress, CAST(string_split(probabilities, ';') AS DOUBLE[]) AS p
FROM ledger WHERE spec_id = 'CORE4-G6' ORDER BY as_of DESC LIMIT 5;
```

## HTTP API (`regime-oracle serve`, FastAPI; schema at `/openapi.json`)

| Method and path | Returns |
|---|---|
| `GET /health` | status and export time |
| `GET /v1/meta` | versions, available model ids, data provenance |
| `GET /v1/regime/current` | `regime-oracle.regime-state/1` document for the latest reading (live after 25 November 2026) |
| `GET /v1/regime/registered` | the same document at the end of the registered sample (25 November 2026) |
| `GET /v1/regime/history?spec_id=CORE4-G6&kind=realtime|smoothed|live&start=&end=&limit=` | probability rows (`live`: after the registered sample) |
| `GET /v1/live` | `regime-oracle.live/1`: the latest live readings, recent history and ledger summary |
| `GET /v1/live/ledger?spec_id=&start=&end=` | ledger rows, one per model and day, as first recorded |
| `GET /v1/experiments?question=Q2&primary_only=true` | `regime-oracle.experiments/1` rows |
| `GET /v1/models/{spec_id}` | fitted parameters (`regime-oracle.model/1`) |
| `POST /v1/filter` | online regime update: body `{"spec_id": "CORE4-G6", "observations": [[...], ...], "prior": null}`; returns filtered and next-day probabilities per row, the log predictive density, and the 21-day-ahead state forecast |

The API reads `results/exports/` and `results/live/`; it needs neither the market data store nor the research
pipeline.

## Files (written by `regime-oracle export`)

Every JSON file carries `generated_at` (UTC), `package_version`, `model_version`, `code_commit`, and an experiment id;
data provenance (source, licence class, availability rule, fetch time, SHA-256 of the raw file) is attached where data
enter.

| File | Content | Schema |
|---|---|---|
| `results/exports/regime_state_latest.json` | the latest probabilities for the four pre-registered models, forecasts, transition matrices, labels (rewritten by `live refresh`) | `schemas/regime-state.schema.json` |
| `results/exports/regime_state_registered.json` | the same at the end of the registered sample | `schemas/regime-state.schema.json` |
| `results/exports/regime_history_<spec>_realtime.csv` | walk-forward filtered probabilities, stress probability, refit id (test period) | columns: date, spec_id, kind, p_0..p_{K-1}, stress, fit_id, model_version, experiment_id |
| `results/exports/regime_history_<spec>_smoothed.csv` | hindsight smoothed probabilities, full sample | same columns without fit_id |
| `results/exports/experiments.json` / `.csv` | one row per pre-registered test with estimate, statistic, p-value and verdict | `schemas/experiments.schema.json` |
| `results/exports/model_selection.csv`, `volatility_forecast_losses.csv`, `portfolio_summary.csv`, `crisis_timing.csv` | result tables | header row |
| `results/exports/models/<spec>.json` | fitted parameters used by `POST /v1/filter` | `regime-oracle.model/1` |
| `results/exports/index.json` | list of exported files and provenance | |
| `results/final/*.json`, `results/dev/*.json` | full experiment outputs with provenance headers | |
| `results/live/ledger.csv` | append-only live readings (written by `live refresh`; first write wins) | columns: recorded_at, as_of, spec_id, n_states, stress, probabilities (';'-separated), most_likely_state, most_likely_label, fit_date, inputs_missing, model_version, code_commit |
| `results/live/realtime_<spec>.csv`, `live.json` | live filtered probabilities and the document the terminal reads | `regime-oracle.live/1` |
| `web/data/bundle.json`, `bundle_ksweep.json`, `bundle_portfolio.json` | derived-only data for the terminal (written by `regime-oracle web`, checked by `export.web.assert_policy`); the last two load when their tabs open | |

## Platform integration

* **Quant terminal**: `quant-terminal.yaml` at the repository root (name, category, summary, data sources, outputs) and
  `results/terminal_experiments.json` (the SDK's experiment format, primary tests only).
* **quant-research-os**: `results/manifests/<experiment>.json` follow `qros.run-manifest/1` (experiment, model
  version, code commit, command to re-run, periods, input datasets with SHA-256 and licence, metrics, artifacts with
  hashes) and can be ingested with `qros ingest`.
* Neither platform is needed to run this project.
