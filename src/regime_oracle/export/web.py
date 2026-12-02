"""Build the terminal's data bundle (web/data/bundle.json) from results/ - derived analytics only.

Policy (same as the other public demos): no row-level vendor data (prices, returns, index levels, VIX, Moody's
spreads). The bundle carries model outputs (probabilities, fitted parameters, regime statistics), experiment results
and strategy performance paths. :func:`assert_policy` scans the bundle's keys and refuses forbidden series names.
Probabilities are stored as integers in thousandths to keep the file small.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import MODEL_VERSION, __version__
from ..data import DataStore
from ..data.store import project_root
from .platform import provenance

__all__ = ["build_bundle", "assert_policy"]

FORBIDDEN_KEYS = {"price", "prices", "close", "adjclose", "returns_raw", "SPY_ret", "VIX", "BAA10Y", "level", "levels"}


def _load(p: Path):
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _milli(a) -> list:
    return np.rint(np.asarray(a, float) * 1000).astype(int).tolist()


def _r(x, nd=4):
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, nd)
    return x


def assert_policy(obj, path="") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise ValueError(f"forbidden key in web bundle: {path}/{k}")
            assert_policy(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj[:3]:
            assert_policy(v, path)


def _weekly_positions(index: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(np.arange(len(index)), index=index)
    return s.groupby(index.to_period("W-FRI")).last().to_numpy()


def _realtime_block(run) -> dict:
    f = run.frame
    K = run.K
    return {"dates": [str(d.date()) for d in f.index],
            "probs": [_milli(f[f"filt_{k}"]) for k in range(K)],
            "stress": _milli(f["stress_filt"]), "fit_id": f["fit_id"].astype(int).tolist(),
            "fits": [{"date": x["date"], "eq_vol_ann": _r([v * np.sqrt(252) for v in x["eq_sd"]], 2),
                      "eq_mean_ann": _r([v * 252 for v in x["eq_mean"]], 2),
                      "persistence": _r([x["transmat"][k][k] for k in range(K)], 5), "stress_mask": x["stress_mask"]}
                     for x in run.fits]}


def build_bundle(root: Path | None = None, out: Path | None = None) -> dict:
    root = root or project_root()
    res = root / "results"
    final, dev = res / "final", res / "dev"
    out = out or root / "web" / "data" / "bundle.json"
    B: dict = {"meta": {"generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                        "package_version": __version__, "model_version": MODEL_VERSION,
                        "repository": "https://github.com/RasmusCodes/market-regime-oracle",
                        "preregistration": {"file": "docs/PREREGISTRATION.md", "commit": "6224a56",
                                            "pushed_at": "2026-12-01T06:01:49Z"},
                        "disclaimer": "Research output, not investment advice. Backtests are historical simulations "
                                      "with estimated costs."}}
    sel = _load(dev / "E0_selected.json") or {}
    B["meta"]["selected"] = sel.get("selected")
    B["meta"]["bic_choice"] = {k: v.get("by_bic") for k, v in (sel.get("detail") or {}).items()}
    cur = _load(final / "ADV_current.json")
    if cur:
        B["meta"]["as_of"] = next(iter(cur["states"].values()))["as_of"]
        B["current"] = {}
        for sid, st in cur["states"].items():
            B["current"][sid] = _r({k: st[k] for k in ("as_of", "probabilities_today", "stress_probability_today",
                                                       "forecast_state_probabilities", "transmat", "stationary",
                                                       "expected_duration_days", "stress_mask", "equity_mean_ann_pct",
                                                       "equity_vol_ann_pct", "inputs_missing_on_last_day", "labels",
                                                       "profiles", "asset_performance_smoothed",
                                                       "asset_performance_realtime_next_day", "correlations_smoothed",
                                                       "realtime_last")}, 4)
    ks = _load(final / "ADV_ksweep.json")
    if ks:
        B["ksweep"] = {}
        for fs, blk in ks["specs"].items():
            fits = {}
            for K, f in blk["fits"].items():
                fits[K] = {"aic": f["aic"], "bic": f["bic"], "loglik": f["loglik"], "n_params": f["n_params"],
                           "transmat": _r(f["transmat"], 5), "stationary": _r(f["stationary"], 5),
                           "duration": _r(f["expected_duration_days"], 2), "vol": _r(f["equity_vol_ann_pct"], 2),
                           "mean": _r(f["equity_mean_ann_pct"], 2), "stress_mask": f["stress_mask"],
                           "labels": [l["label"] for l in f["labels"]], "rules": [l["rule"] for l in f["labels"]],
                           "weight": [_r(p["weight"], 4) for p in f["profiles"]],
                           "profiles": _r(f["profiles"], 3),
                           # state-major: one array per state (the terminal stacks them by volatility band)
                           "smoothed": np.asarray(f["smoothed_weekly_milli"]).T.tolist(),
                           "filtered": np.asarray(f["filtered_weekly_milli"]).T.tolist(),
                           "viterbi": f["viterbi_weekly"], "sojourns": f["sojourns"]}
            B["ksweep"][fs] = {"dates": blk["dates_weekly"], "fits": fits}
    # real-time walk-forward probabilities (test period)
    try:
        from ..research.run import Ctx
        ctx = Ctx("final", log=lambda m: None)
        B["realtime"] = {}
        ids = dict.fromkeys([f"CORE4-G{ctx.selected['CORE4']}", f"EQ1-G{ctx.selected['EQ1']}",
                             f"CORE4-G{ctx.robust['CORE4']}", f"EQ1-G{ctx.robust['EQ1']}"])
        for sid in ids:
            B["realtime"][sid] = _realtime_block(ctx.wf(sid))
        fr = ctx.wf(f"FF1-G{ctx.selected['FF1']}")
        wk = _weekly_positions(fr.frame.index)
        sub = fr.frame.iloc[wk]
        B["realtime_ff1"] = {"spec": fr.spec.id, "dates": [str(d.date()) for d in sub.index],
                             "stress": _milli(sub["stress_filt"])}
    except Exception as e:  # noqa: BLE001
        B["realtime_error"] = str(e)
    # experiments
    e0f, e0d = _load(final / "E0_model_selection.json"), _load(dev / "E0_model_selection.json")
    keep = ("feature_set", "K", "loglik", "n_params", "aic", "bic", "hqc", "oos_fixed_ll_per_day", "oos_wf_ll_per_day",
            "n_eval", "oos_wf_n")
    B["model_selection"] = {"rule": (e0d or {}).get("rule"),
                            "dev": [_r({k: r.get(k) for k in keep}, 5) for r in (e0d or {}).get("table", [])],
                            "final": [_r({k: r.get(k) for k in keep}, 5) for r in (e0f or {}).get("table", [])]}
    e1 = _load(final / "E1_persistence.json")
    if e1:
        B["E1"] = _r({"tests": e1["tests"], "sojourns": e1["sojourns"]}, 5)
    e2 = _load(final / "E2_volatility.json")
    if e2:
        B["E2"] = _r({"losses": e2["losses"], "tests": e2["tests"], "primary": e2.get("primary"),
                      "encompassing": e2["encompassing"], "primary_models": e2.get("primary_models")}, 5)
    e3 = _load(final / "E3_portfolio.json")
    if e3:
        blocks = {}
        for b, blk in e3["blocks"].items():
            blocks[b] = {"summary": _r(blk["summary"], 5), "wealth_weekly": blk.get("wealth_weekly")}
            p = final / f"E3_returns_{b}.parquet"
            if p.exists():
                R = pd.read_parquet(p)
                base = [c for c in R.columns if "|" not in c]
                wk = R[base].groupby(R.index.to_period("W-FRI"))
                blocks[b]["weekly_net"] = {c: _r(((1 + R[c]).groupby(R.index.to_period("W-FRI")).prod() - 1).tolist(), 6)
                                           for c in base}
                blocks[b]["weeks"] = [str(p_.end_time.date()) for p_ in wk.size().index]
        B["E3"] = {"blocks": blocks, "tests": _r(e3["tests"], 5), "primary_block": e3.get("primary_block"),
                   "costs_bps": e3.get("costs_bps"), "band": e3.get("band")}
    e4 = _load(final / "E4_stability.json")
    if e4:
        B["E4"] = _r({"windows": e4["windows"], "ari": e4["ari"]}, 4)
    e5 = _load(final / "E5_crisis.json")
    if e5:
        B["E5"] = _r({k: e5.get(k) for k in ("episodes", "timing", "auc", "auc_vs_rv21", "anticipation")}, 4)
    for name in ("bayes", "bayes_pivot", "disagreement", "change", "fixed_lag", "synthetic"):
        d = _load(final / f"ADV_{name}.json")
        if not d:
            continue
        d = {k: v for k, v in d.items() if k not in ("data_fetched_at",)}
        if name == "disagreement":
            idx = pd.DatetimeIndex(pd.to_datetime(d["dates"]))
            wk = _weekly_positions(idx)
            d = {"models": d["models"], "dates": [d["dates"][i] for i in wk],
                 "stress": {m: _milli(np.asarray(v)[wk]) for m, v in d["stress"].items()},
                 "mean": _milli(np.asarray(d["mean"])[wk]), "sd": _milli(np.asarray(d["sd"])[wk]),
                 "share_unanimous": d["share_unanimous"], "pairwise_corr": d["pairwise_corr"],
                 "agreement_with_majority": d["agreement_with_majority"]}
        if name in ("bayes", "bayes_pivot"):
            fb = d["filtered_bands"]
            d["filtered_bands"] = {"dates": fb["dates"], **{q: [_milli(np.asarray(fb[q])[:, k]) for k in
                                                               range(np.asarray(fb[q]).shape[1])]
                                                           for q in fb if q.startswith("q")}}
        B[f"adv_{name}"] = _r(d, 5)
    # data provenance
    store = DataStore()
    B["data"] = {"provenance": provenance(store, ids=("SPY", "QQQ", "IWM", "IEF", "TLT", "GLD", "USO", "DXY", "VIX",
                                                      "UST3M", "UST10Y", "TBILL3M", "BAA10Y", "FF_MKT", "FF_RF")),
                 "rules": {"same_day": "known at the close of its date", "next_day": "published the next business day",
                           "weekly_mon": "weekly release on the following Monday",
                           "weekly_wed": "weekly release on the following Wednesday"}}
    assert_policy(B)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(B, separators=(",", ":"), allow_nan=False)
    out.write_text(text, encoding="utf-8")
    return {"path": str(out), "bytes": len(text), "sections": list(B)}


if __name__ == "__main__":
    print(json.dumps(build_bundle(), indent=1))
