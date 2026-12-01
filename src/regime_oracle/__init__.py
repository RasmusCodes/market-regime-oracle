"""Market Regime Oracle.

Hidden-regime models for financial markets, written from scratch in NumPy:

* :mod:`regime_oracle.markov` - discrete-time Markov chains (estimation, stationary laws, durations, tests)
* :mod:`regime_oracle.hmm` - hidden Markov models: forward, backward, Viterbi, Baum-Welch, Gaussian /
  multivariate Gaussian / Gaussian-mixture / autoregressive emissions, Markov-switching AR, Bayesian Gibbs
  sampling, online filtering, walk-forward estimation, model selection and change detection
* :mod:`regime_oracle.data` - configurable, point-in-time market data (Yahoo, FRED, US Treasury, Ken French)
* :mod:`regime_oracle.research` - the pre-registered experiments and the portfolio backtests
* :mod:`regime_oracle.export` - standardized JSON/CSV results, schemas and platform manifests
"""
__version__ = "1.0.0"
MODEL_VERSION = "regime-oracle-1.0.0"
