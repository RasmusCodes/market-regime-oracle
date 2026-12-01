"""Walk-forward regime inference for a model spec: monthly (or quarterly) expanding-window re-estimation, real-time
filtered probabilities, per-fit parameters, and the derived real-time quantities the experiments use
(stress probability, volatility forecasts, predictive asset moments). Results are cached on disk.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import MODEL_VERSION
from ..data import feature_matrix
from ..hmm import walk_forward
from .specs import ModelSpec

__all__ = ["refit_positions", "WFRun", "run_walkforward", "horizon_state_weights", "variance_forecast"]


def refit_positions(dates: pd.DatetimeIndex, start, end, freq: str = "M") -> list[int]:
    """Row positions of the first trading day of each month ("M") or quarter ("Q") within [start, end]."""
    d = pd.Series(np.arange(len(dates)), index=dates)
    d = d[(d.index >= pd.Timestamp(start)) & (d.index <= pd.Timestamp(end))]
    key = d.index.to_period("M" if freq == "M" else "Q")
    first = d.groupby(key).first()
    return first.to_numpy().astype(int).tolist()


class WFRun:
    """Container: ``frame`` (one row per evaluated day) and ``fits`` (one dict per re-estimation)."""

    def __init__(self, spec: ModelSpec, frame: pd.DataFrame, fits: list[dict], meta: dict):
        self.spec, self.frame, self.fits, self.meta = spec, frame, fits, meta

    @property
    def K(self) -> int:
        return self.spec.K

    def filtered(self) -> np.ndarray:
        return self.frame[[f"filt_{k}" for k in range(self.K)]].to_numpy()

    def predicted(self) -> np.ndarray:
        return self.frame[[f"pred_{k}" for k in range(self.K)]].to_numpy()

    def fit_of_row(self) -> np.ndarray:
        return self.frame["fit_id"].to_numpy().astype(int)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_parquet(path.with_suffix(".parquet"))
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump({"spec": self.spec.to_dict(), "fits": self.fits, "meta": self.meta}, f)

    @classmethod
    def load(cls, path: Path) -> "WFRun":
        frame = pd.read_parquet(path.with_suffix(".parquet"))
        with open(path.with_suffix(".json"), encoding="utf-8") as f:
            d = json.load(f)
        return cls(ModelSpec(**d["spec"]), frame, d["fits"], d["meta"])


def _cache_key(spec: ModelSpec, start, end, freq, window, n_init, seed, data_sig) -> str:
    s = json.dumps([spec.to_dict(), str(start), str(end), freq, window, n_init, seed, data_sig, MODEL_VERSION],
                   sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def _data_signature(X: pd.DataFrame) -> str:
    arr = np.ascontiguousarray(np.nan_to_num(X.to_numpy(float), nan=-999.0))
    return hashlib.sha256(arr.tobytes() + str(X.index[0]).encode() + str(X.index[-1]).encode()).hexdigest()[:16]


def run_walkforward(spec: ModelSpec, panel: pd.DataFrame, eval_start, eval_end, freq: str = "M",
                    window: int | None = None, n_init: int = 2, seed: int = 0, assets: pd.DataFrame | None = None,
                    cache_dir: Path | None = None, verbose: bool = False) -> WFRun:
    """Re-fit ``spec`` at the first trading day of every month in [eval_start, eval_end] on all rows before it
    (or the last ``window`` rows) and filter forward. ``assets`` (daily simple returns, fractions) adds, per fit,
    the regime-conditional means/covariances of those assets estimated on the training window with smoothed
    probabilities (training data only)."""
    X = feature_matrix(panel, spec.features, end=eval_end)
    D, dates = spec.design(X)
    data_sig = _data_signature(X)
    if assets is not None:      # runs carrying asset moments are cached separately from plain runs
        data_sig = [data_sig, list(assets.columns), _data_signature(assets.reindex(X.index))]
    key = _cache_key(spec, eval_start, eval_end, freq, window, n_init, seed, data_sig)
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"wf_{spec.id}_{key}"
        if path.with_suffix(".json").exists():
            return WFRun.load(path)
    pos = refit_positions(dates, eval_start, eval_end, freq)
    res = walk_forward(D, lambda: spec.make(n_init=n_init, seed=seed), pos, window=window, min_train=500,
                       warm_start=True, keep_models=True, verbose=verbose, post_fit=spec.canonical_order)
    K = spec.K
    idx = dates[res.positions]
    frame = pd.DataFrame(index=idx)
    frame.index.name = "date"
    for k in range(K):
        frame[f"filt_{k}"] = res.filtered[:, k]
    for k in range(K):
        frame[f"pred_{k}"] = res.predicted[:, k]
    frame["logc"] = res.logc
    frame["fit_id"] = res.fit_id
    fits = []
    stress = np.zeros(len(frame))
    stress_pred = np.zeros(len(frame))
    for f in res.fits:
        model = f["model"]
        mu, sd = spec.equity_moments(model)
        mask = spec.stress_mask(model)
        rows = res.fit_id == f["refit"]
        stress[rows] = res.filtered[rows][:, mask].sum(axis=1)
        stress_pred[rows] = res.predicted[rows][:, mask].sum(axis=1)
        item = {"fit_id": f["refit"], "date": str(dates[f["position"]].date()),
                "train_start": str(dates[f["train_start"]].date()), "train_end": str(dates[f["train_end"] - 1].date()),
                "loglik": f["loglik"], "n_iter": f["n_iter"], "converged": f["converged"],
                "transmat": model.transmat_.tolist(), "eq_mean": mu.tolist(), "eq_sd": sd.tolist(),
                "stress_mask": mask.tolist(), "params": model.to_dict()}
        if assets is not None:
            tr_rows = slice(f["train_start"], f["train_end"])
            Dtr = D[tr_rows]
            ok = ~np.isnan(Dtr).any(axis=1)
            g = np.full((len(Dtr), K), np.nan)
            g[ok] = model.predict_proba(Dtr[ok], "smoothed")
            A_ = assets.reindex(dates[tr_rows]).to_numpy(float)
            means, covs = [], []
            for k in range(K):
                w = g[:, k]
                use = ~np.isnan(w) & ~np.isnan(A_).any(axis=1)
                ww = w[use] / max(w[use].sum(), 1e-12)
                m = ww @ A_[use]
                Dv = A_[use] - m
                means.append(m.tolist())
                covs.append(((ww[:, None] * Dv).T @ Dv).tolist())
            item["asset_names"] = list(assets.columns)
            item["asset_means"] = means
            item["asset_covs"] = covs
        fits.append(item)
    frame["stress_filt"] = stress
    frame["stress_pred"] = stress_pred
    meta = {"spec_id": spec.id, "eval_start": str(pd.Timestamp(eval_start).date()),
            "eval_end": str(min(pd.Timestamp(eval_end), dates[-1]).date()), "freq": freq, "window": window,
            "n_init": n_init, "seed": seed, "model_version": MODEL_VERSION, "n_fits": len(fits),
            "data_first": str(dates[0].date()), "data_last": str(dates[-1].date()), "cache_key": key}
    run = WFRun(spec, frame, fits, meta)
    if path is not None:
        run.save(path)
    return run


def horizon_state_weights(p_t: np.ndarray, A: np.ndarray, h: int) -> np.ndarray:
    """Average over j = 1..h of Pr(s_{t+j} | F_t) = p_t A^j."""
    out = np.zeros_like(p_t, dtype=float)
    q = np.asarray(p_t, float)
    for _ in range(h):
        q = q @ A
        out += q
    return out / h


def variance_forecast(run: WFRun, h: int) -> pd.Series:
    """Model-implied forecast of the sum of squared daily equity returns over t+1..t+h (in %^2), made at t:
    sum_j sum_k Pr(s_{t+j} = k | F_t) (sigma_k^2 + mu_k^2)."""
    filt = run.filtered()
    fid = run.fit_of_row()
    out = np.empty(len(filt))
    for f in run.fits:
        rows = fid == f["fit_id"]
        if not rows.any():
            continue
        A = np.asarray(f["transmat"])
        m2 = np.asarray(f["eq_sd"]) ** 2 + np.asarray(f["eq_mean"]) ** 2
        S = np.zeros_like(A)
        Aj = np.eye(len(A))
        for _ in range(h):
            Aj = Aj @ A
            S += Aj
        out[rows] = filt[rows] @ S @ m2
    return pd.Series(out, index=run.frame.index, name=f"hmm_var_h{h}")
