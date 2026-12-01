# Market Regime Oracle

Hidden market regimes with Markov chains, hidden Markov models and Bayesian inference - implemented from scratch in
NumPy, checked against hmmlearn and statsmodels, run on point-in-time market data, and tested with pre-registered,
out-of-sample experiments.

**Status: pre-registration published.** The engine, the data pipeline and the development runs (training and
validation periods only) are complete. The hypotheses, models, tests and decision rules of the test-period evaluation
are fixed in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) and were pushed here before any test-period number
was computed. Results, the research report, the mathematical tutorial and the interactive terminal follow in later
commits.

## What is implemented

* `regime_oracle.markov` - Markov chains: estimation, stationary distributions (three methods), n-step transitions,
  durations, first-passage times, spectral gap, Anderson-Goodman homogeneity and Markov-order tests.
* `regime_oracle.hmm` - HMMs: scaled and log-space forward-backward, Viterbi, forward-filtering backward-sampling,
  Baum-Welch with Gaussian, multivariate Gaussian, Gaussian-mixture and autoregressive emissions, Hamilton's
  switching-mean AR, Gibbs sampling with conjugate priors, online filtering, fixed-lag smoothing, walk-forward
  estimation, model selection, transition-matrix change tests, regime labelling. Compiled with numba when available,
  with a line-by-line NumPy reference implementation.
* `regime_oracle.data` - Yahoo, FRED and Ken French sources with a provenance manifest and explicit
  availability rules (point-in-time panel).
* `regime_oracle.research` - the experiments (state-count selection, persistence, volatility forecasting,
  regime-aware allocation with costs, stability, crisis timing).

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .
pytest -q                                              # synthetic data only
python scripts/fetch_data.py                           # download and build the point-in-time panels
python -m regime_oracle.research.run --phase dev       # training -> validation
```

No market data is stored in this repository (vendor terms); the scripts download it.

MIT (c) 2026 RasmusCodes
