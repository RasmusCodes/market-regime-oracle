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
regime-oracle web               # web/data/bundle.json for the terminal
regime-oracle current [--spec CORE4-G6]
regime-oracle serve [--port 8820]
```

## HTTP API (`regime-oracle serve`, FastAPI; schema at `/openapi.json`)

| Method and path | Returns |
|---|---|
| `GET /health` | status and export time |
| `GET /v1/meta` | versions, available model ids, data provenance |
| `GET /v1/regime/current` | `regime-oracle.regime-state/1` document |
| `GET /v1/regime/history?spec_id=CORE4-G6&kind=realtime|smoothed&start=&end=&limit=` | probability rows |
| `GET /v1/experiments?question=Q2&primary_only=true` | `regime-oracle.experiments/1` rows |
| `GET /v1/models/{spec_id}` | fitted parameters (`regime-oracle.model/1`) |
| `POST /v1/filter` | online regime update: body `{"spec_id": "CORE4-G6", "observations": [[...], ...], "prior": null}`; returns filtered and next-day probabilities per row, the log predictive density, and the 21-day-ahead state forecast |

The API reads `results/exports/`; it needs neither the market data store nor the research pipeline.

## Files (written by `regime-oracle export`)

Every JSON file carries `generated_at` (UTC), `package_version`, `model_version`, `code_commit`, and an experiment id;
data provenance (source, licence class, availability rule, fetch time, SHA-256 of the raw file) is attached where data
enter.

| File | Content | Schema |
|---|---|---|
| `results/exports/regime_state_latest.json` | today's probabilities for the four pre-registered models, forecasts, transition matrices, labels | `schemas/regime-state.schema.json` |
| `results/exports/regime_history_<spec>_realtime.csv` | walk-forward filtered probabilities, stress probability, refit id (test period) | columns: date, spec_id, kind, p_0..p_{K-1}, stress, fit_id, model_version, experiment_id |
| `results/exports/regime_history_<spec>_smoothed.csv` | hindsight smoothed probabilities, full sample | same columns without fit_id |
| `results/exports/experiments.json` / `.csv` | one row per pre-registered test with estimate, statistic, p-value and verdict | `schemas/experiments.schema.json` |
| `results/exports/model_selection.csv`, `volatility_forecast_losses.csv`, `portfolio_summary.csv`, `crisis_timing.csv` | result tables | header row |
| `results/exports/models/<spec>.json` | fitted parameters used by `POST /v1/filter` | `regime-oracle.model/1` |
| `results/exports/index.json` | list of exported files and provenance | |
| `results/final/*.json`, `results/dev/*.json` | full experiment outputs with provenance headers | |

## Platform integration

* **RTS quant terminal**: `rts.yaml` at the repository root (name, category, summary, data sources, outputs) and
  `results/rts_experiments.json` (the SDK's experiment format, primary tests only).
* **quant-research-os**: `results/manifests/<experiment>.json` follow `qros.run-manifest/1` (experiment, model
  version, code commit, command to re-run, periods, input datasets with SHA-256 and licence, metrics, artifacts with
  hashes) and can be ingested with `qros ingest`.
* Neither platform is needed to run this project.
