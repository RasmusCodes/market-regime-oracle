"""Hidden Markov models from scratch (see docs/tutorial for the derivations)."""
from .bayes import (BayesianGaussianHMM, GaussianHMMPrior, effective_sample_size, group_chains, sample_invwishart,
                    split_rhat)
from .changepoint import (cusum_monitor, rolling_transition_estimates, scan_transition_change,
                          transition_change_test)
from .emissions import AutoregressiveEmission, GaussianEmission, GaussianMixtureEmission, mvn_logpdf
from .kernels import HAVE_NUMBA, ffbs, forward, posterior, viterbi
from .kmeans import kmeans
from .labeling import label_regimes, profile_regimes
from .model import HiddenMarkovModel
from .msar import HamiltonMSM, MarkovSwitchingAR, lag_matrix, simulate_msi_ar
from .online import OnlineRegimeFilter, align_states, fixed_lag_smoother, walk_forward
from .selection import compare_state_counts, information_criteria


def gaussian_hmm(n_states: int, n_features: int = 1, covariance_type: str = "full", **kw) -> HiddenMarkovModel:
    """Shortcut: K-state Gaussian HMM."""
    min_covar = kw.pop("min_covar", 1e-6)
    return HiddenMarkovModel(GaussianEmission(n_states, n_features, covariance_type, min_covar), **kw)


def gmm_hmm(n_states: int, n_features: int = 1, n_mix: int = 2, covariance_type: str = "full", **kw) -> HiddenMarkovModel:
    """Shortcut: K-state HMM with Gaussian-mixture emissions."""
    min_covar = kw.pop("min_covar", 1e-6)
    return HiddenMarkovModel(GaussianMixtureEmission(n_states, n_features, n_mix, covariance_type, min_covar), **kw)


__all__ = [
    "HiddenMarkovModel", "GaussianEmission", "GaussianMixtureEmission", "AutoregressiveEmission", "gaussian_hmm",
    "gmm_hmm", "MarkovSwitchingAR", "HamiltonMSM", "lag_matrix", "simulate_msi_ar", "BayesianGaussianHMM",
    "GaussianHMMPrior", "sample_invwishart", "split_rhat", "effective_sample_size", "group_chains", "OnlineRegimeFilter",
    "fixed_lag_smoother", "walk_forward", "align_states", "compare_state_counts", "information_criteria",
    "transition_change_test", "scan_transition_change", "rolling_transition_estimates", "cusum_monitor",
    "profile_regimes", "label_regimes", "kmeans", "forward", "posterior", "viterbi", "ffbs", "mvn_logpdf",
    "HAVE_NUMBA",
]
