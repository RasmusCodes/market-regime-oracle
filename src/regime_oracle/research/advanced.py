"""Descriptive and advanced analyses (run after the pre-registered tests; no hypothesis tests decide anything here):

* current_state      today's regime probabilities, transition matrix, durations, regime profiles and labels,
                     asset performance and correlations by regime (smoothed = description; real-time = what the
                     walk-forward filter knew)
* bayesian           Gibbs posterior of the main model, credible intervals, filtered-probability bands
* bayesian_modes     exploratory: 16 longer chains grouped into posterior modes by log posterior and R-hat
* disagreement       stress probabilities of alternative specifications side by side
* change_detection   rolling transition matrices, LR tests at pre-specified dates, sup-LR scan with bootstrap
* fixed_lag          how much a few days of hindsight change the regime call (real data and synthetic truth)
* synthetic_check    the whole pipeline on a synthetic panel whose regimes are known
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import feature_matrix, synthetic_panel
from ..data.synthetic import SYNTHETIC_TRUTH
from ..hmm import (BayesianGaussianHMM, GaussianEmission, HiddenMarkovModel, OnlineRegimeFilter, fixed_lag_smoother,
                   label_regimes, profile_regimes, rolling_transition_estimates, scan_transition_change,
                   transition_change_test, walk_forward)
from .specs import get_spec
from .stats import adjusted_rand_index

__all__ = ["ASSET_UNIVERSE", "current_state", "bayesian", "bayesian_modes", "disagreement", "change_detection",
           "fixed_lag", "synthetic_check"]

ASSET_UNIVERSE = ["SPY", "QQQ", "IWM", "DIA", "RSP", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
                  "XLRE", "XLC", "TLT", "IEF", "SHY", "LQD", "HYG", "GLD", "SLV", "USO", "DBC", "UUP"]
CORR_ASSETS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "LQD", "HYG", "GLD", "USO", "UUP"]
DESCRIPTORS = {"equity": "SPY_ret", "vix": "VIX_dlog", "y10": "UST10Y_bp", "credit": "BAA10Y_bp",
               "usd": "DXY_dlog", "oil": "USO_ret", "gold": "GLD_ret"}


def _weighted_asset_stats(R: pd.DataFrame, w: np.ndarray) -> dict:
    out = {}
    for c in R.columns:
        x = R[c].to_numpy(float)
        ok = ~np.isnan(x) & ~np.isnan(w)
        if ok.sum() < 60 or w[ok].sum() < 20:
            continue
        ww = w[ok] / w[ok].sum()
        m = float(ww @ x[ok])
        v = float(ww @ (x[ok] - m) ** 2)
        out[c] = {"mean_ann_pct": m * 252, "vol_ann_pct": np.sqrt(v * 252), "sharpe_like": m * 252 / np.sqrt(v * 252)
                  if v > 0 else None, "hit_rate": float(ww @ (x[ok] > 0)), "eff_days": float(w[ok].sum())}
    return out


def _weighted_corr(R: pd.DataFrame, w: np.ndarray) -> list:
    X = R.to_numpy(float)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(w)
    if ok.sum() < 60:
        return []
    ww = w[ok] / w[ok].sum()
    Xo = X[ok]
    m = ww @ Xo
    D = Xo - m
    C = (ww[:, None] * D).T @ D
    s = np.sqrt(np.diag(C))
    return (C / np.outer(s, s)).round(4).tolist()


def current_state(panel: pd.DataFrame, spec_id: str, wf_run=None, n_init: int = 6) -> dict:
    """Fit ``spec_id`` on every complete row; return today's filtered probabilities and the regime description."""
    spec = get_spec(spec_id)
    X = feature_matrix(panel, spec.features)
    Xc = X.dropna()
    m = spec.make(n_init=n_init, seed=0, max_iter=500).fit(Xc.to_numpy(float))
    K = spec.K
    # filter over ALL rows (the last rows may have unpublished inputs: their NaNs are marginalised out)
    fw = m.forward(X.to_numpy(float))
    smooth = pd.DataFrame(m.predict_proba(Xc.to_numpy(float), "smoothed"), index=Xc.index)
    filt = pd.DataFrame(fw.filtered, index=X.index)
    mu, sd = spec.equity_moments(m)
    mask = spec.stress_mask(m)
    desc = pd.DataFrame({k: panel[v] for k, v in DESCRIPTORS.items() if v in panel}).reindex(Xc.index)
    prof = profile_regimes(smooth.to_numpy(), desc, m.transmat_)
    labels = label_regimes(prof)
    R = pd.DataFrame({a: panel[f"{a}_ret"] for a in ASSET_UNIVERSE if f"{a}_ret" in panel}).reindex(Xc.index)
    perf_smoothed = {k: _weighted_asset_stats(R, smooth[k].to_numpy()) for k in range(K)}
    corr = {k: _weighted_corr(R[CORR_ASSETS], smooth[k].to_numpy()) for k in range(K)}
    # real-time view: next-day asset returns weighted by the walk-forward filtered probability of each regime
    perf_rt = {}
    if wf_run is not None:
        F = wf_run.frame[[f"filt_{k}" for k in range(K)]]
        Rn = pd.DataFrame({a: panel[f"{a}_ret"] for a in ASSET_UNIVERSE if f"{a}_ret" in panel}).shift(-1).reindex(F.index)
        perf_rt = {k: _weighted_asset_stats(Rn, F[f"filt_{k}"].to_numpy()) for k in range(K)}
    last = X.index[-1]
    missing_today = [c for c in X.columns if np.isnan(X.loc[last, c])]
    of = OnlineRegimeFilter(m)
    for row in X.to_numpy(float):
        of.update(row)
    horizons = {h: (fw.filtered[-1] @ np.linalg.matrix_power(m.transmat_, h)).tolist() for h in (1, 5, 21, 63)}
    return {
        "spec": spec.to_dict(), "as_of": str(last.date()), "inputs_missing_on_last_day": missing_today,
        "probabilities_today": fw.filtered[-1].tolist(), "stress_probability_today": float(fw.filtered[-1][mask].sum()),
        "forecast_state_probabilities": {str(h): v for h, v in horizons.items()},
        "transmat": m.transmat_.tolist(), "stationary": m.stationary().tolist(),
        "expected_duration_days": m.expected_durations().tolist(), "stress_mask": mask.tolist(),
        "equity_mean_ann_pct": (mu * 252).tolist(), "equity_vol_ann_pct": (sd * np.sqrt(252)).tolist(),
        "profiles": prof, "labels": labels, "asset_performance_smoothed": perf_smoothed,
        "asset_performance_realtime_next_day": perf_rt, "correlations_smoothed": {"assets": CORR_ASSETS, **corr},
        "loglik": m.fit_info_.loglik, "n_obs": int(len(Xc)), "model": m.to_dict(),
        "series": {"dates": [str(d.date()) for d in X.index], "filtered_fullsample_params": filt.round(5).to_numpy().tolist(),
                   "smoothed_dates": [str(d.date()) for d in Xc.index], "smoothed": smooth.round(5).to_numpy().tolist()},
        "_model_obj": m,
    }


def bayesian(panel: pd.DataFrame, spec_id: str, n_iter: int = 1500, burn: int = 500, thin: int = 2,
             n_chains: int = 4, last_days: int = 504, seed: int = 11, relabel: str = "variance") -> dict:
    spec = get_spec(spec_id)
    X = feature_matrix(panel, spec.features)
    Xc = X.dropna()
    b = BayesianGaussianHMM(spec.K, n_iter=n_iter, burn=burn, thin=thin, n_chains=n_chains, random_state=seed,
                            relabel=relabel)
    b.fit(Xc.to_numpy(float))
    summ = b.summary()
    tail = X.iloc[-last_days:]
    bands = b.filtered_bands(X.to_numpy(float), n_draws=200, rng=seed)
    q = {k: v[-last_days:].round(5).tolist() for k, v in bands["quantiles"].items()}
    em_dur = b.em_fit_.expected_durations().tolist()
    return {"spec": spec.to_dict(), "n_draws": int(b.draws["A"].shape[0] * b.draws["A"].shape[1]),
            "settings": {"n_iter": n_iter, "burn": burn, "thin": thin, "n_chains": n_chains, "seed": seed,
                         "relabel": relabel, "prior": b.prior.to_dict()},
            "summary": summ, "em_expected_durations": em_dur,
            "filtered_bands": {"dates": [str(d.date()) for d in tail.index], **q},
            "today_quantiles": {k: v[-1] for k, v in q.items()}}


def bayesian_modes(panel: pd.DataFrame, spec_id: str, n_iter: int = 3000, burn: int = 1000, thin: int = 2,
                   n_chains: int = 16, em_starts: int = 8, seed: int = 11, rhat_max: float = 1.1,
                   n_band_draws: int = 200) -> dict:
    """Exploratory follow-up to :func:`bayesian`: more and longer chains, half of them started at other EM local
    optima; every draw scored by its log posterior; chains grouped into modes (:func:`group_chains`); convergence
    and today's stress probability within each mode. Chains 0-3 repeat the registered run's chains (same seeds),
    run for longer."""
    from ..hmm import effective_sample_size, group_chains, split_rhat
    from .specs import STRESS_VOL_ANN
    spec = get_spec(spec_id)
    X = feature_matrix(panel, spec.features)
    Xc = X.dropna()
    Xv = Xc.to_numpy(float)
    b = BayesianGaussianHMM(spec.K, n_iter=n_iter, burn=burn, thin=thin, n_chains=n_chains, random_state=seed,
                            relabel="variance", em_starts=em_starts)
    b.fit(Xv)
    K, D = spec.K, b.draws
    scal = b.scalar_draws()
    lp = D["logpost"]
    C, S = lp.shape
    groups = group_chains(scal, lp, rhat_max)
    mode_of = {c: gi for gi, g in enumerate(groups) for c in g}
    vol = np.sqrt(D["covs"][..., 0, 0]) * np.sqrt(252.0)                 # (C, S, K) annualised equity vol, %
    dur = 1.0 / np.maximum(1.0 - np.diagonal(D["A"], axis1=2, axis2=3), 1e-12)
    pair = np.ones((C, C))
    for i in range(C):
        for j in range(i + 1, C):
            pair[i, j] = pair[j, i] = max(split_rhat(v[[i, j]]) for v in scal.values())
    # reference points: the EM solutions the chains started from (log posterior at a point estimate, which sits
    # above typical draws: draws average about n_params / 2 nats below the peak of their mode)
    n_params = K * (K - 1) + (K - 1) + K * Xv.shape[1] + K * Xv.shape[1] * (Xv.shape[1] + 1) // 2

    def em_point(m):
        mu, cv = m.emission.moments()
        return {"loglik": float(m.score(Xv)), "logpost": b.log_posterior(Xv, m.transmat_, m.startprob_, mu, cv),
                "equity_vol_ann_pct": (np.sqrt(cv[:, 0, 0]) * np.sqrt(252.0)).round(2).tolist(),
                "expected_duration_days": np.round(m.expected_durations(), 2).tolist()}

    chains = [{"chain": c, "start": b.start_kind_[c], "mode": mode_of[c], "logpost_mean": float(lp[c].mean()),
               "logpost_sd": float(lp[c].std(ddof=1)), "equity_vol_ann_pct": vol[c].mean(axis=0).round(2).tolist(),
               "expected_duration_days_median": np.median(dur[c], axis=0).round(2).tolist()} for c in range(C)]
    best = float(lp[groups[0]].mean())
    modes, today = [], {}
    for gi, g in enumerate(groups):
        rows = []
        for name, v in scal.items():
            sub = v[g]
            flat = sub.reshape(-1)
            rows.append({"param": name, "mean": float(flat.mean()), "q05": float(np.quantile(flat, 0.05)),
                         "q95": float(np.quantile(flat, 0.95)), "rhat": split_rhat(sub),
                         "ess": effective_sample_size(sub)})
        # EM started at the mode's posterior mean: the nearest local maximum of the likelihood
        A_m = D["A"][g].mean(axis=(0, 1))
        A_m /= A_m.sum(axis=1, keepdims=True)
        start = HiddenMarkovModel(GaussianEmission(K, Xv.shape[1], "full", means=D["means"][g].mean(axis=(0, 1)),
                                                   covars=D["covs"][g].mean(axis=(0, 1))),
                                  transmat=A_m, startprob=np.full(K, 1.0 / K), order_by=None)
        pol = spec.make(n_init=1, seed=0, max_iter=1000).fit(Xv, init_from=start)
        spec.canonical_order(pol)
        polished = {**em_point(pol), "n_iter": int(pol.fit_info_.n_iter), "converged": bool(pol.fit_info_.converged)}
        bands = b.filtered_bands(X.to_numpy(float), n_draws=min(n_band_draws, len(g) * S), rng=seed + gi, chains=g,
                                 return_draws=True)
        stress = np.array([bands["probs"][n, -1][vol[c, s] >= STRESS_VOL_ANN].sum()
                           for n, (c, s) in enumerate(bands["index"])])
        modes.append({"mode": gi, "chains": g, "starts": [b.start_kind_[c] for c in g], "n_draws": len(g) * S,
                      "logpost_mean": float(lp[g].mean()), "logpost_max": float(lp[g].max()),
                      "gap_to_best": float(lp[g].mean() - best),
                      "rhat_max": float(np.nanmax([r["rhat"] for r in rows])),
                      "ess_min": float(np.nanmin([r["ess"] for r in rows])),
                      "equity_vol_ann_pct": vol[g].mean(axis=(0, 1)).round(2).tolist(),
                      "expected_duration_days_median": np.median(dur[g], axis=(0, 1)).round(2).tolist(),
                      "stress_today": {"q05": float(np.quantile(stress, 0.05)), "q50": float(np.median(stress)),
                                       "q95": float(np.quantile(stress, 0.95))},
                      "state_probs_today": {k: np.round(v[-1], 4).tolist() for k, v in bands["quantiles"].items()},
                      "em_from_mode": polished, "summary": rows})
    pooled = b.filtered_bands(X.to_numpy(float), n_draws=n_band_draws, rng=seed, return_draws=True)
    ps = np.array([pooled["probs"][n, -1][vol[c, s] >= STRESS_VOL_ANN].sum() for n, (c, s) in enumerate(pooled["index"])])
    return {"spec": spec.to_dict(), "as_of": str(X.index[-1].date()), "n_obs": int(len(Xv)),
            "settings": {"n_iter": n_iter, "burn": burn, "thin": thin, "n_chains": n_chains, "em_starts": em_starts,
                         "seed": seed, "relabel": "variance", "rhat_max_for_grouping": rhat_max,
                         "prior": b.prior.to_dict()},
            "n_params": int(n_params), "chains": chains, "modes": modes,
            "pairwise_rhat_max": np.round(pair, 3).tolist(),
            "em_main": em_point(b.em_fit_), "em_restarts": [em_point(m) for m in b.alt_em_fits_],
            "stress_today_pooled": {"q05": float(np.quantile(ps, 0.05)), "q50": float(np.median(ps)),
                                    "q95": float(np.quantile(ps, 0.95))},
            "stress_vol_ann": STRESS_VOL_ANN}


def disagreement(runs: dict) -> dict:
    """runs: name -> WFRun. Stress probabilities aligned on common dates; dispersion and vote agreement."""
    S = pd.DataFrame({n: r.frame["stress_filt"] for n, r in runs.items()}).dropna()
    votes = (S >= 0.5).astype(int)
    share = votes.mean(axis=1)
    unanimous = ((share == 0) | (share == 1)).mean()
    corr = S.corr().round(3)
    return {"models": list(S.columns), "dates": [str(d.date()) for d in S.index],
            "stress": {c: S[c].round(4).tolist() for c in S.columns},
            "mean": S.mean(axis=1).round(4).tolist(), "sd": S.std(axis=1).round(4).tolist(),
            "share_unanimous": float(unanimous), "share_split_days": float(1 - unanimous),
            "pairwise_corr": corr.to_numpy().tolist(),
            "agreement_with_majority": {c: float(((votes[c] == (share >= 0.5).astype(int))).mean()) for c in S.columns}}


def change_detection(panel: pd.DataFrame, model, spec_id: str, n_boot: int = 49, seed: int = 5) -> dict:
    spec = get_spec(spec_id)
    X = feature_matrix(panel, spec.features).dropna()
    Xv = X.to_numpy(float)
    roll = rolling_transition_estimates(model, Xv, window=1260, step=21)
    dates = X.index
    out = {"rolling": {"dates": [str(dates[i].date()) for i in roll["end_rows"]],
                       "persistence": roll["A"][:, np.arange(spec.K), np.arange(spec.K)].round(5).tolist(),
                       "lo": roll["lo"][:, np.arange(spec.K), np.arange(spec.K)].round(5).tolist(),
                       "hi": roll["hi"][:, np.arange(spec.K), np.arange(spec.K)].round(5).tolist(),
                       "window_days": 1260}}
    pre = {}
    for d in ("2009-07-01", "2020-03-02"):
        tau = int(np.searchsorted(dates.values, np.datetime64(d)))
        r = transition_change_test(model, Xv, tau)
        pre[d] = {k: r[k] for k in ("lr", "df", "p_chi2", "A_before", "A_after")}
    out["prespecified_breaks"] = pre
    cands = [int(np.searchsorted(dates.values, np.datetime64(f"{y}-01-02"))) for y in range(1997, 2025)]
    scan = scan_transition_change(model, Xv, cands, n_boot=n_boot, rng=seed)
    out["scan"] = {"dates": [str(dates[c].date()) for c in scan["candidates"]], "lr": scan["lr"],
                   "sup_lr": scan["sup_lr"], "argmax": str(dates[scan["argmax"]].date()), "p_boot": scan.get("p_boot"),
                   "boot_sup_quantiles": scan.get("boot_sup_quantiles"), "n_boot": n_boot}
    return out


def fixed_lag(panel: pd.DataFrame, model, spec_id: str, lags=(0, 1, 2, 5, 10, 21, 63)) -> dict:
    spec = get_spec(spec_id)
    X = feature_matrix(panel, spec.features).dropna().to_numpy(float)
    mask = spec.stress_mask(model)
    sm = model.predict_proba(X, "smoothed")[:, mask].sum(axis=1)
    rows = []
    for L in lags:
        fl = fixed_lag_smoother(model, X, L)[:, mask].sum(axis=1)
        rows.append({"lag": L, "mean_abs_diff_vs_smoothed": float(np.abs(fl - sm).mean()),
                     "call_agreement_vs_smoothed": float(np.mean((fl >= 0.5) == (sm >= 0.5)))})
    # synthetic truth
    P, states = synthetic_panel(6000, seed=3)
    Xs = P[["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"]].to_numpy() * np.array([1.0, 0.2, 0.2, 0.5])
    ms = get_spec("CORE4-G3").make(n_init=4, seed=0).fit(Xs)
    truth = states == 2
    syn = []
    for L in lags:
        p = fixed_lag_smoother(ms, Xs, L)[:, 2]
        syn.append({"lag": L, "accuracy_crisis_state": float(np.mean((p >= 0.5) == truth)),
                    "recall_crisis": float(np.mean(p[truth] >= 0.5)), "false_alarm": float(np.mean(p[~truth] >= 0.5))})
    return {"real": rows, "synthetic": syn}


def synthetic_check(n_days: int = 6000, seed: int = 3) -> dict:
    """Run the model on a panel with known regimes: state-count selection, parameter recovery, real-time accuracy
    and detection delay of crisis spells."""
    P, states = synthetic_panel(n_days, seed=seed)
    X = P[["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"]].to_numpy() * np.array([1.0, 0.2, 0.2, 0.5])
    half = n_days // 2
    sel = []
    for K in range(1, 6):
        m = get_spec(f"CORE4-G{K}").make(n_init=4, seed=0).fit(X[:half])
        ic = m.information_criteria(X[:half])
        tot, terms = m.oos_loglik(X[:half], X[half:])
        sel.append({"K": K, "bic": ic["bic"], "aic": ic["aic"], "oos_ll_per_day": tot / len(terms)})
    m3 = get_spec("CORE4-G3").make(n_init=4, seed=0).fit(X)
    A_err = float(np.abs(m3.transmat_ - np.asarray(SYNTHETIC_TRUTH["transmat"])).max())
    vol_hat = np.sqrt(m3.emission.covars[:, 0, 0])
    pos = list(range(1500, n_days, 21))
    wf = walk_forward(X, lambda: get_spec("CORE4-G3").make(n_init=2, seed=0), pos, min_train=500,
                      post_fit=get_spec("CORE4-G3").canonical_order)
    tr = states[wf.positions]
    filt_call = wf.filtered.argmax(axis=1)
    smooth_call = m3.predict_proba(X, "smoothed").argmax(axis=1)[wf.positions]
    # detection delay: for each true crisis spell (state 2, >= 5 days), days until filtered P(crisis) >= 0.5
    crisis = (tr == 2).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, crisis]) == 1)
    delays = []
    for s in starts:
        e = s
        while e < len(crisis) and crisis[e]:
            e += 1
        if e - s < 5:
            continue
        hit = np.flatnonzero(wf.filtered[s:e, 2] >= 0.5)
        delays.append(int(hit[0]) if len(hit) else None)
    found = [d for d in delays if d is not None]
    return {"truth": SYNTHETIC_TRUTH, "selection": sel,
            "selected_by_bic": int(min(sel, key=lambda r: r["bic"])["K"]),
            "selected_by_oos": int(max(sel, key=lambda r: r["oos_ll_per_day"])["K"]),
            "max_abs_error_transmat": A_err, "vol_true": [v[0] for v in SYNTHETIC_TRUTH["vols"]],
            "vol_estimated": vol_hat.tolist(), "accuracy_filtered_realtime": float(np.mean(filt_call == tr)),
            "accuracy_smoothed_fullsample": float(np.mean(smooth_call == tr)),
            "ari_filtered": adjusted_rand_index(filt_call, tr), "crisis_spells": len(delays),
            "crisis_spells_detected": len(found), "median_detection_delay_days": float(np.median(found)) if found else None,
            "detection_delays": delays}
