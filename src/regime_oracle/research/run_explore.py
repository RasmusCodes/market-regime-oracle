"""Exploratory feature-set comparison (not pre-registered): ``python -m regime_oracle.research.run_explore``.

Added in December 2026, after the registered test results were known. It asks whether more inputs fix what failed
for CORE4:

  MACRO7    CORE4 + dollar index, oil and gold returns (defined in the code before registration, never run)
  BREADTH6  CORE4 + equal- minus cap-weighted S&P 500 return (RSP - SPY) and the log cross-sectional sd of the nine
            sector SPDR returns (added now; scales from pre-2013 standard deviations)

Same protocol as the registered walk-forward: monthly refits on all earlier complete rows from each feature set's
first complete day, real-time filtered probabilities, the registered test period 2013-01-01 to 2026-11-25, and
K = 4 and 6 (CORE4's BIC and primary choices; no new model selection). Each model is compared with CORE4 at the same
K on the pre-registered metrics, on the days where every model has a value:

  volatility   QLIKE of the h = 5 and 21 day variance forecasts vs EWMA and vs CORE4 (Diebold-Mariano, two-sided)
  allocation   net Sharpe (5 bp costs) of R-RISK, R-VOLTGT and R-MV vs static 60/40 (block bootstrap)
  crisis       AUC of the real-time stress probability for a 10% fall within 63 days, its difference from 21-day
               realised volatility, and switch-on before the peak of 15%+ drawdowns

Writes results/final/EXP_features.json. Nothing here changes a registered verdict.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import crisis, stats, volforecast
from .run import Ctx, _portfolio_block
from .specs import get_spec
from .walkforward import variance_forecast

SPECS = ["CORE4-G4", "MACRO7-G4", "BREADTH6-G4", "CORE4-G6", "MACRO7-G6", "BREADTH6-G6"]
NOTE = ("Exploratory, not pre-registered: run in December 2026 after the registered test results were known. "
        "MACRO7 was defined before registration but never run; BREADTH6 was added afterwards (scales from pre-2013 "
        "data). K = 4 and 6 are CORE4's choices; no model selection on these feature sets.")


def _base(sid: str) -> str:
    return f"CORE4-G{get_spec(sid).K}"


def volatility(ctx: Ctx, runs: dict, hs=(5, 21)) -> dict:
    c = ctx.cfg["daily"]
    r = ctx.daily["SPY_ret"].rename("r").loc[:c["eval_end"]].dropna()
    losses, tests = [], []
    for h in hs:
        cols = [volforecast.realized_forward(r, h).rename("rv"), volforecast.ewma_forecast(r, h).rename("EWMA")]
        cols += [variance_forecast(run, h).reindex(r.index).rename(sid) for sid, run in runs.items()]
        df = pd.concat(cols, axis=1).loc[c["eval_start"]:c["eval_end"]].dropna()
        df = df[(df > 0).all(axis=1)]
        L = {n: stats.qlike(df["rv"].to_numpy(), df[n].to_numpy()) for n in df.columns if n != "rv"}
        for n, l in L.items():
            losses.append({"h": h, "model": n, "qlike": float(l.mean()), "n": int(len(df)),
                           "start": str(df.index[0].date()), "end": str(df.index[-1].date())})
        for sid in runs:
            for bench in ("EWMA", _base(sid)):
                if bench == sid:
                    continue
                t = stats.diebold_mariano(L[sid], L[bench], h=max(h, 21), alternative="two-sided")
                t["hac_lags"] = t.pop("h")
                tests.append({"h": h, "model": sid, "benchmark": bench, **t, "model_better": bool(t["mean_diff"] < 0)})
        ctx.log(f"volatility h={h}: {len(df)} days")
    return {"losses": losses, "tests": tests}


def allocation(ctx: Ctx, runs: dict, n_boot: int = 2000) -> dict:
    P = ctx.daily
    rets = pd.DataFrame({"SPY": np.expm1(P["SPY_ret"] / 100.0), "IEF": np.expm1(P["IEF_ret"] / 100.0),
                         "CASH": P["cash_ret"] / 100.0}).dropna()
    rng = np.random.default_rng(20261212)
    out = {}
    for sid, run in runs.items():
        b = _portfolio_block(ctx, "daily", run, rets, "SPY", "IEF", 0.6, 0.4, get_spec(sid).features)
        R, tests = b["returns"], []
        for rn in ("R-RISK", "R-VOLTGT", "R-MV"):
            ra, rb = R[rn], R["STATIC"]
            cs = rets["CASH"].reindex(ra.index).fillna(0.0).to_numpy()
            t = stats.sharpe_diff_bootstrap(ra.to_numpy() - cs, rb.to_numpy() - cs, n_boot=n_boot, rng=rng)
            tests.append({"strategy": rn, "benchmark": "STATIC", **t})
        out[sid] = {"summary": {k.split("|")[0]: v for k, v in b["summary"].items() if k.endswith("|base")},
                    "tests": tests}
        ctx.log(f"allocation {sid} done")
    return out


def crisis_timing(ctx: Ctx, runs: dict) -> dict:
    c = ctx.cfg["daily"]
    r = ctx.daily["SPY_ret"].loc[:c["eval_end"]].dropna()
    idx = np.exp(r.cumsum() / 100.0)
    rv21 = np.sqrt(252.0 / 21.0 * (r ** 2).rolling(21).sum())
    y = crisis.forward_drawdown_label(idx).loc[c["eval_start"]:c["eval_end"]]
    S = pd.DataFrame({sid: run.frame["stress_filt"] for sid, run in runs.items()}).reindex(y.index)
    common = S.dropna().index.intersection(rv21.dropna().index)
    y = y.reindex(common)
    lo = pd.Timestamp(c["eval_start"]) - pd.Timedelta(days=365)
    pos = pd.Series(np.arange(len(idx)), index=idx.index)
    eps = []
    for e in crisis.drawdown_episodes(idx.loc[lo:]):
        if e["trough"] >= pd.Timestamp(c["eval_start"]):
            eps.append({**e, "peak_pos": int(pos[e["peak"]]), "b10_pos": int(pos[e["breach_10"]]),
                        "trough_pos": int(pos[e["trough"]])})
    out = {"n_days": int(len(common)), "base_rate": float(y.mean()), "models": {}}
    for sid in runs:
        s_full = runs[sid].frame["stress_filt"].reindex(idx.index)
        timing = crisis.signal_timing(eps, {"hmm": s_full >= 0.5}, idx.index)
        out["models"][sid] = {
            "auc": crisis.auc_block_bootstrap(S[sid].reindex(common), y, rng=1),
            "auc_vs_rv21": crisis.auc_diff_block_bootstrap(S[sid].reindex(common), rv21.reindex(common), y, rng=2),
            "anticipation": crisis.anticipation_count(timing, "hmm")}
    out["auc_rv21"] = crisis.auc_block_bootstrap(rv21.reindex(common), y, rng=1)
    return out


def agreement(runs: dict) -> dict:
    """Real-time stress probabilities against CORE4 at the same K: correlation and the share of days on which the
    0.5 call agrees."""
    out = {}
    for sid, run in runs.items():
        base = _base(sid)
        if base == sid or base not in runs:
            continue
        a = pd.concat([run.frame["stress_filt"], runs[base].frame["stress_filt"]], axis=1).dropna()
        out[sid] = {"vs": base, "corr": float(a.corr().iloc[0, 1]),
                    "same_call_share": float(((a.iloc[:, 0] >= 0.5) == (a.iloc[:, 1] >= 0.5)).mean()),
                    "mean_stress": float(a.iloc[:, 0].mean()), "mean_stress_base": float(a.iloc[:, 1].mean()),
                    "n": int(len(a))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="*", default=SPECS)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    ctx = Ctx("final", log=log)
    runs = {}
    for sid in a.specs:
        runs[sid] = ctx.wf(sid, assets=True)
        f = runs[sid].frame
        log(f"walk-forward {sid}: {len(f)} rows {f.index[0].date()}..{f.index[-1].date()}")
    fits = {sid: {"data_first": run.meta.get("data_first"), "n_fits": run.meta.get("n_fits"),
                  "n_rows": int(len(run.frame))} for sid, run in runs.items()}
    res = {**ctx.header("EXP_features", {"exploratory": True, "note": NOTE}), "specs": a.specs, "fits": fits,
           "volatility": volatility(ctx, runs), "allocation": allocation(ctx, runs),
           "crisis": crisis_timing(ctx, runs), "agreement": agreement(runs)}
    ctx.save("EXP_features", res)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
