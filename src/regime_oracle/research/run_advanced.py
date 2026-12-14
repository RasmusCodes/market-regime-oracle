"""Descriptive analyses after the pre-registered tests: ``python -m regime_oracle.research.run_advanced``.

Writes results/final/ADV_*.json:
  ADV_current        today's regime state for the main and robustness specs (fits on all data)
  ADV_ksweep         full-sample fits of EQ1 and CORE4 for K = 2..10 (weekly probabilities, profiles) for the terminal
  ADV_bayes          Gibbs posterior of CORE4 at its BIC state count, filtered-probability bands
  ADV_bayes_modes    exploratory: 16 longer chains of the same model grouped into posterior modes
  ADV_disagreement   real-time stress probabilities of alternative specifications on the test period
  ADV_change         rolling transition matrices and change tests
  ADV_fixed_lag      hindsight vs delay trade-off
  ADV_synthetic      whole pipeline on a synthetic panel with known regimes
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ..data import feature_matrix
from ..hmm import label_regimes, profile_regimes
from . import advanced
from .run import Ctx
from .specs import get_spec


def _weekly_index(index: pd.DatetimeIndex) -> np.ndarray:
    """Row positions of the last trading day of each week."""
    s = pd.Series(np.arange(len(index)), index=index)
    return s.groupby(index.to_period("W-FRI")).last().to_numpy()


def ksweep(ctx: Ctx, Ks=range(2, 11)) -> dict:
    out = {"specs": {}}
    P = ctx.daily
    desc = pd.DataFrame({k: P[v] for k, v in advanced.DESCRIPTORS.items() if v in P})
    for fs in ("EQ1", "CORE4"):
        X = feature_matrix(P, fs).dropna()
        wk = _weekly_index(X.index)
        block = {"dates_weekly": [str(d.date()) for d in X.index[wk]], "fits": {}}
        for K in Ks:
            t0 = time.perf_counter()
            spec = get_spec(f"{fs}-G{K}")
            m = spec.make(n_init=4, seed=0, max_iter=500).fit(X.to_numpy(float))
            sm = m.predict_proba(X.to_numpy(float), "smoothed")
            fl = m.predict_proba(X.to_numpy(float), "filtered")
            path, _ = m.decode(X.to_numpy(float))
            mu, sd = spec.equity_moments(m)
            prof = profile_regimes(sm, desc.reindex(X.index), m.transmat_)
            ic = m.information_criteria(X.to_numpy(float))
            block["fits"][str(K)] = {
                "loglik": ic["loglik"], "aic": ic["aic"], "bic": ic["bic"], "n_params": ic["n_params"],
                "transmat": np.round(m.transmat_, 6).tolist(), "stationary": np.round(m.stationary(), 6).tolist(),
                "expected_duration_days": np.round(m.expected_durations(), 3).tolist(),
                "equity_mean_ann_pct": np.round(mu * 252, 3).tolist(),
                "equity_vol_ann_pct": np.round(sd * np.sqrt(252), 3).tolist(),
                "stress_mask": spec.stress_mask(m).tolist(), "profiles": prof, "labels": label_regimes(prof),
                "smoothed_weekly_milli": np.rint(sm[wk] * 1000).astype(int).tolist(),
                "filtered_weekly_milli": np.rint(fl[wk] * 1000).astype(int).tolist(),
                "viterbi_weekly": path[wk].tolist(),
            }
            # complete sojourn lengths per state (decoded path), for the duration panel
            change = np.flatnonzero(np.diff(path) != 0) + 1
            starts, ends = np.r_[0, change], np.r_[change, len(path)]
            soj = {str(k): [] for k in range(K)}
            for i, (a, b) in enumerate(zip(starts, ends)):
                if 0 < i < len(starts) - 1:
                    soj[str(int(path[a]))].append(int(b - a))
            block["fits"][str(K)]["sojourns"] = soj
            ctx.log(f"ksweep {fs} K={K} ({time.perf_counter() - t0:.1f}s)")
        out["specs"][fs] = block
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    ctx = Ctx("final", log=log)
    want = lambda n: not a.only or n in a.only  # noqa: E731
    Ks, Kb = ctx.selected, ctx.robust
    main_spec = f"CORE4-G{Ks.get('CORE4', 6)}"
    bic_spec = f"CORE4-G{Kb.get('CORE4', 4)}"
    models = {}
    if want("current"):
        res = {}
        for sid in (main_spec, bic_spec, f"EQ1-G{Ks.get('EQ1', 6)}", f"EQ1-G{Kb.get('EQ1', 3)}"):
            run = ctx.wf(sid)
            r = advanced.current_state(ctx.daily, sid, wf_run=run)
            models[sid] = r.pop("_model_obj")
            r["realtime_last"] = {"date": str(run.frame.index[-1].date()),
                                  "filtered": run.frame[[f"filt_{k}" for k in range(get_spec(sid).K)]].iloc[-1].tolist(),
                                  "stress": float(run.frame["stress_filt"].iloc[-1])}
            res[sid] = r
            log(f"current {sid}: as of {r['as_of']} stress {r['stress_probability_today']:.3f}")
        ctx.save("ADV_current", {**ctx.header("ADV_current"), "states": res})
    if want("ksweep"):
        ctx.save("ADV_ksweep", {**ctx.header("ADV_ksweep"), **ksweep(ctx)})
    if want("bayes"):
        res = advanced.bayesian(ctx.daily, bic_spec)
        ctx.save("ADV_bayes", {**ctx.header("ADV_bayes"), **res})
        log("bayes done")
    if want("bayes_pivot"):
        # exploratory follow-up (not pre-registered): the variance-ordering constraint could not tell apart two calm
        # states with similar volatility; relabel each draw against the EM solution instead
        res = advanced.bayesian(ctx.daily, bic_spec, relabel="pivot")
        ctx.save("ADV_bayes_pivot", {**ctx.header("ADV_bayes_pivot", {"exploratory": True}), **res})
        log("bayes (pivot relabelling) done")
    if want("bayes_modes"):
        # exploratory follow-up (not pre-registered): the registered chains settled in different posterior modes;
        # run 16 longer chains (half started at other EM optima), score every draw, compare modes
        res = advanced.bayesian_modes(ctx.daily, bic_spec)
        ctx.save("ADV_bayes_modes", {**ctx.header("ADV_bayes_modes", {"exploratory": True}), **res})
        log("bayes modes done: " + ", ".join(f"mode {m['mode']} chains {m['chains']} gap {m['gap_to_best']:.1f} "
                                             f"R-hat {m['rhat_max']:.2f}" for m in res["modes"]))
    if want("disagreement"):
        ids = [f"EQ1-G2", f"EQ1-G{Kb.get('EQ1', 3)}", f"EQ1-G{Ks.get('EQ1', 6)}", "CORE4-G2", bic_spec, main_spec,
               "EQ1-GMM2", "EQ1-MSAR2"]
        runs = {}
        for sid in dict.fromkeys(ids):
            runs[sid] = ctx.wf(sid)
            log(f"walk-forward {sid} ready")
        ctx.save("ADV_disagreement", {**ctx.header("ADV_disagreement"), **advanced.disagreement(runs)})
    if want("change") or want("fixed_lag"):
        spec = get_spec(bic_spec)
        m = models.get(bic_spec) or spec.make(n_init=4, seed=0, max_iter=500).fit(
            feature_matrix(ctx.daily, spec.features).dropna().to_numpy(float))
        if want("change"):
            ctx.save("ADV_change", {**ctx.header("ADV_change", {"spec": bic_spec}),
                                    **advanced.change_detection(ctx.daily, m, bic_spec)})
            log("change detection done")
        if want("fixed_lag"):
            ctx.save("ADV_fixed_lag", {**ctx.header("ADV_fixed_lag", {"spec": bic_spec}),
                                       **advanced.fixed_lag(ctx.daily, m, bic_spec)})
            log("fixed lag done")
    if want("synthetic"):
        ctx.save("ADV_synthetic", {**ctx.header("ADV_synthetic"), **advanced.synthetic_check()})
        log("synthetic done")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
