# Architecture

```
config/data.yaml ──> data.sources (Yahoo, FRED, French) ──> data.store (raw CSV + manifest)
                                                              │
                                       data.pit (availability rules, as-of join)
                                                              │
                                       data.panel (point-in-time daily panel, feature sets)
                                                              │
        hmm.kernels  <── hmm.model (Baum-Welch) <── hmm.emissions (Gaussian / mixture / AR)
        (forward, backward, Viterbi, FFBS;           hmm.msar (Hamilton MSM), hmm.bayes (Gibbs)
         numba + NumPy reference)                    hmm.online (filter, fixed lag, walk-forward)
                                                     hmm.selection, hmm.changepoint, hmm.labeling
                                                              │
        research.specs ──> research.walkforward (monthly re-estimation, cache) ──> research.run (E0-E5)
                           research.volforecast, research.portfolio, research.crisis, research.stability,
                           research.stats (HAC, Diebold-Mariano, stationary bootstrap, Holm, ARI, AUC)
                           research.run_advanced (current state, K sweep, Bayes, disagreement, change)
                                                              │
        export.platform (exports, schemas, quant-terminal.yaml, qros manifests) ── api (FastAPI)
        export.web (derived-only bundles) ──> web/ (React + TypeScript terminal, Plotly, src/engine/hmm.ts port)
        sql (DuckDB views over exports, ledger, local panels)
                                                              │
        live (daily continuation: data/live store ──> same refit rule ──> results/live/ledger.csv, live.json)
```

Design choices:

* **One inference core.** Every model - Gaussian, mixture, autoregressive, augmented Hamilton chain, time-varying
  transitions - reduces to a matrix of log emission densities fed to the same recursions, so correctness checks on
  the kernels cover every model.
* **Two implementations of the recursions.** Readable NumPy (`*_reference`, mirrors the tutorial) and numba-compiled
  loops with identical arithmetic; tests require agreement to 1e-12 and CI runs the suite with numba disabled too.
* **Look-ahead is structural, not a convention.** Data enter through availability rules; parameters through
  `walk_forward`, which only sees rows before each refit (tested by rewriting the future and checking the past is
  unchanged); decisions execute one day later.
* **Results carry provenance.** Each experiment JSON has a header with versions, data fetch times and periods; walk-
  forward runs are cached under a key that hashes the spec, the data and the model version.
* **The live record cannot rewrite the test.** `live` keeps its own data store (`data/live`), starts from the
  registered run's last refit, refits only on the first trading day of a month, and appends to the ledger with first
  write wins; the registered results in `results/final` are never touched.
* **A Python-only build for the web terminal.** `scripts/build_web.py` type-checks and transpiles the TypeScript with
  the official compiler running in V8 (mini-racer), bundles the modules into one `js/app.js`, and ships the published
  UMD builds of React and the cartesian Plotly bundle, each pinned by sha512 in `web/vendor.lock.json`; CI repeats the
  type check with Node. The page keeps the site's contract (`#mro-terminal`, `data-base`, design tokens with
  standalone fallbacks) and loads the state-count sweep and the backtests only when their tabs open.
* **Files are the store.** Parquet, CSV and JSON are what the research writes and git versions; DuckDB is a query
  layer over them, not a second copy.
