"""Model specifications, sample splits and the definition of a "stress" regime used by every experiment.

All choices here were fixed before the test periods were evaluated (docs/PREREGISTRATION.md).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..hmm import (AutoregressiveEmission, GaussianEmission, GaussianMixtureEmission, HiddenMarkovModel, lag_matrix)

__all__ = ["ModelSpec", "SPLITS", "REGISTERED_END", "STRESS_VOL_ANN", "split_of", "SPEC_LIBRARY", "get_spec"]

# chronological splits: train (estimation + development), validation (development), test (sealed until the
# pre-registration was committed)
SPLITS = {
    "daily": {"train": ("1993-02-01", "2004-12-31"), "validation": ("2005-01-01", "2012-12-31"),
              "test": ("2013-01-01", "2099-12-31")},
    "french": {"train": ("1926-07-01", "1969-12-31"), "validation": ("1970-01-01", "1994-12-31"),
               "test": ("1995-01-01", "2099-12-31")},
}

# Last observation of the registered test samples (the data snapshot fetched on 2026-11-27). The experiment runner
# never sees later rows, so re-fetching data cannot move a registered number; readings after these dates come from
# regime_oracle.live, which continues the same walk-forward protocol on a separate data store.
REGISTERED_END = {"daily": "2026-11-25", "french": "2026-09-30"}

STRESS_VOL_ANN = 25.0       # a regime is "stress" if its annualised equity volatility is at least 25%
# (fixed during development: 20% sat on top of a "normal" regime's volatility in the 2012 CORE4 fit, 20.0%)


def split_of(panel_kind: str, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    a, b = SPLITS[panel_kind][name]
    return pd.Timestamp(a), pd.Timestamp(b)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    features: str                  # feature set (regime_oracle.data.panel.FEATURE_SETS)
    family: str = "gaussian"       # gaussian | iid | gmm | msar
    K: int = 2
    cov: str = "full"
    n_mix: int = 2
    ar_order: int = 1
    sticky: float = 0.0

    @property
    def panel_kind(self) -> str:
        return "french" if self.features == "FF1" else "daily"

    def to_dict(self) -> dict:
        return asdict(self)

    def make(self, n_init: int = 3, seed: int = 0, max_iter: int = 300, tol: float = 1e-7) -> HiddenMarkovModel:
        d = {"EQ1": 1, "FF1": 1, "CORE4": 4, "MACRO7": 7, "BREADTH6": 6}[self.features]
        kw = dict(n_init=n_init, random_state=seed, max_iter=max_iter, tol=tol, sticky=self.sticky)
        if self.family in ("gaussian", "iid"):
            em = GaussianEmission(self.K, d, self.cov, min_covar=1e-4)
            return HiddenMarkovModel(em, iid=self.family == "iid", **kw)
        if self.family == "gmm":
            return HiddenMarkovModel(GaussianMixtureEmission(self.K, d, self.n_mix, self.cov, min_covar=1e-4), **kw)
        if self.family == "msar":
            em = AutoregressiveEmission(self.K, self.ar_order, switching_ar=True, switching_variance=True, min_var=1e-4)
            return HiddenMarkovModel(em, order_by=None, **kw)
        raise ValueError(self.family)

    def design(self, X: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex]:
        """Model input rows and their dates (MS-AR uses [y_t, y_{t-1}, ...] of the first feature)."""
        if self.family == "msar":
            D = lag_matrix(X.iloc[:, 0].to_numpy(float), self.ar_order)
            return D, X.index[self.ar_order:]
        return X.to_numpy(float), X.index

    def equity_moments(self, model: HiddenMarkovModel) -> tuple[np.ndarray, np.ndarray]:
        """Per-state mean and standard deviation of the first feature (daily equity return, %)."""
        if self.family == "msar":
            m, v = model.emission.regime_moments()
            return m, np.sqrt(np.maximum(v, 0.0))
        means, covs = model.emission.moments()
        return means[:, 0], np.sqrt(covs[:, 0, 0])

    def canonical_order(self, model: HiddenMarkovModel) -> np.ndarray:
        """Relabel states by ascending equity volatility (all families) and return the permutation."""
        _, sd = self.equity_moments(model)
        perm = np.argsort(sd, kind="stable")
        model.permute(perm)
        return perm

    def stress_mask(self, model: HiddenMarkovModel) -> np.ndarray:
        _, sd = self.equity_moments(model)
        ann = sd * np.sqrt(252.0)
        mask = ann >= STRESS_VOL_ANN
        if not mask.any():
            mask[int(np.argmax(ann))] = True
        return mask


def _lib():
    out = {}
    for K in range(1, 11):
        out[f"EQ1-G{K}"] = ModelSpec(f"EQ1-G{K}", "EQ1", "gaussian", K)
        out[f"CORE4-G{K}"] = ModelSpec(f"CORE4-G{K}", "CORE4", "gaussian", K)
        out[f"FF1-G{K}"] = ModelSpec(f"FF1-G{K}", "FF1", "gaussian", K)
        out[f"MACRO7-G{K}"] = ModelSpec(f"MACRO7-G{K}", "MACRO7", "gaussian", K)
        out[f"BREADTH6-G{K}"] = ModelSpec(f"BREADTH6-G{K}", "BREADTH6", "gaussian", K)      # exploratory
        out[f"EQ1-IID{K}"] = ModelSpec(f"EQ1-IID{K}", "EQ1", "iid", K)
        out[f"CORE4-IID{K}"] = ModelSpec(f"CORE4-IID{K}", "CORE4", "iid", K)
        out[f"FF1-IID{K}"] = ModelSpec(f"FF1-IID{K}", "FF1", "iid", K)
    for K in (2, 3):
        out[f"EQ1-GMM{K}"] = ModelSpec(f"EQ1-GMM{K}", "EQ1", "gmm", K, n_mix=2)
        out[f"EQ1-MSAR{K}"] = ModelSpec(f"EQ1-MSAR{K}", "EQ1", "msar", K, ar_order=1)
    return out


SPEC_LIBRARY = _lib()


def get_spec(spec_id: str) -> ModelSpec:
    return SPEC_LIBRARY[spec_id]
