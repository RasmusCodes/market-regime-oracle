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
        export.platform (exports, schemas, rts.yaml, qros manifests) ── api (FastAPI)
        export.web (derived-only bundle) ──> web/ (vanilla JS terminal, Plotly, js/hmm.js engine port)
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
* **No build step for the web terminal**, as on the rest of rasmuscodes.github.io: ES modules, a vendored Plotly
  bundle, site design tokens with standalone fallbacks.
