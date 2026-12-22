"""Standardised outputs for the wider research platform (quant terminal, quant-research-os) and for humans.

Writes (all derived analytics; no vendor rows):
  results/exports/regime_state_latest.json       schema regime-oracle.regime-state/1
  results/exports/regime_history_<spec>.csv      real-time (walk-forward) and hindsight (smoothed) probabilities
  results/exports/experiments.json / .csv        schema regime-oracle.experiments/1 (one row per test)
  results/exports/*.csv                          model selection, volatility losses, portfolio summaries, crisis timing
  results/terminal_experiments.json                   Quant terminal SDK format (quant-terminal/sdk/terminal_sdk.py)
  results/manifests/<experiment>.json            quant-research-os run manifests (qros.run-manifest/1)
  quant-terminal.yaml                                       project manifest read by the quant terminal
Every file carries generated_at, package and model versions, experiment ids and data provenance.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .. import MODEL_VERSION, __version__
from ..data import DataStore, load_config
from ..data.store import project_root

__all__ = ["export_all", "experiment_rows"]

SCHEMA_STATE = "regime-oracle.regime-state/1"
SCHEMA_EXPERIMENTS = "regime-oracle.experiments/1"
REPO = "https://github.com/RasmusCodes/market-regime-oracle"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")


def provenance(store: DataStore, ids=("SPY", "VIX", "UST10Y", "BAA10Y", "FF_MKT", "FF_RF", "IEF", "TBILL3M")) -> list[dict]:
    man = store.manifest()
    cfg = load_config()["series"]
    out = []
    for sid in ids:
        if sid in man:
            m = man[sid]
            out.append({"series": sid, "source": m["source"], "symbol": m["symbol"], "license": m.get("license"),
                        "availability_rule": m.get("lag"), "first": m.get("first"), "last": m.get("last"),
                        "fetched_at": m.get("fetched_at"), "sha256": m.get("sha256"), "name": cfg.get(sid, {}).get("name")})
    return out


def experiment_rows(final: Path) -> list[dict]:
    """One row per pre-registered test with its verdict (the standardised experiment table)."""
    rows = []
    e1 = _load(final / "E1_persistence.json")
    if e1:
        for t in e1["tests"]:
            p = t.get("p_holm", t["p_one_sided"])
            rows.append({"experiment_id": f"E1-{t['feature_set']}-G{t['K']}-vs-{t['benchmark']}", "question": "Q1 persistence",
                         "primary": t.get("primary", False), "metric": "mean daily predictive log-likelihood gain",
                         "estimate": t["mean_ll_gain_per_day"], "t_stat": t["t_hac"], "p_value": p,
                         "verdict": "supported" if p < 0.05 else "not supported", "period": "test", "oos": True})
    e2 = _load(final / "E2_volatility.json")
    if e2:
        prim = {(p["model"], p["h"]): p for p in e2.get("primary", [])}
        for t in e2["tests"]:
            key = (t["model"], t["h"])
            is_prim = key in prim and t["benchmark"] == "EWMA" and t["panel"] == "daily"
            p = prim[key]["p_holm"] if is_prim else t["p"]
            better = t["mean_diff"] < 0
            rows.append({"experiment_id": f"E2-{t['panel']}-{t['model']}-vs-{t['benchmark']}-h{t['h']}",
                         "question": "Q2 volatility forecasting", "primary": is_prim, "metric": "QLIKE difference (HMM - benchmark)",
                         "estimate": t["mean_diff"], "t_stat": t["dm"], "p_value": p,
                         "verdict": ("HMM better" if better else "HMM worse") + (" (significant)" if p < 0.05 else " (not significant)"),
                         "period": "test", "oos": True})
    e3 = _load(final / "E3_portfolio.json")
    if e3:
        for t in e3["tests"]:
            is_prim = "p_holm_primary" in t
            p = t.get("p_holm_primary", t["p"])
            rows.append({"experiment_id": f"E3-{t['block']}-{t['strategy']}-vs-{t['benchmark']}",
                         "question": "Q3 regime-aware allocation", "primary": is_prim,
                         "metric": "net Sharpe difference (excess of cash, base costs)", "estimate": t["diff"],
                         "t_stat": None, "p_value": p, "verdict": "supported" if (p < 0.05 and t["diff"] > 0) else "not supported",
                         "period": "test", "oos": True})
    e5 = _load(final / "E5_crisis.json")
    if e5:
        for key, rows_a in e5.get("anticipation", {}).items():
            for a in rows_a:
                if a["signal"] != "hmm_filtered_realtime":
                    continue
                maj = a["anticipated"] > a["episodes"] / 2 if a["episodes"] else False
                rows.append({"experiment_id": f"E5-{key}-anticipation", "question": "Q5 crisis timing",
                             "primary": True, "metric": "episodes where the real-time signal turned on by the peak",
                             "estimate": a["anticipated"], "t_stat": None, "p_value": None,
                             "verdict": f"anticipated {a['anticipated']} of {a['episodes']} episodes" + (" (majority)" if maj else " (not a majority)"),
                             "period": "test", "oos": True})
        for key, d in e5.get("auc_vs_rv21", {}).items():
            rows.append({"experiment_id": f"E5-{key}-auc-vs-rv21", "question": "Q5 crisis timing", "primary": False,
                         "metric": "AUC(stress) - AUC(rv21), forward 10% drawdown in 63 days", "estimate": d["auc_diff"],
                         "t_stat": None, "p_value": d["p_one_sided"],
                         "verdict": "stress better" if (d["p_one_sided"] < 0.05) else "no significant difference",
                         "period": "test", "oos": True})
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def _yaml_list(vals) -> str:
    return "[" + ", ".join(json.dumps(v) for v in vals) + "]"


def export_all(root: Path | None = None) -> dict:
    root = root or project_root()
    res = root / "results"
    final, exports = res / "final", res / "exports"
    store = DataStore()
    gen = _now()
    commit = _git_commit(root)
    prov = provenance(store)
    meta = {"generated_at": gen, "package_version": __version__, "model_version": MODEL_VERSION, "code_commit": commit,
            "repository": REPO}
    written = []
    # ---- regime state
    cur = _load(final / "ADV_current.json")
    if cur:
        sel = _load(res / "dev" / "E0_selected.json")["selected"]
        main = f"CORE4-G{sel['CORE4']}"
        states = {}
        for sid, st in cur["states"].items():
            labels = {l["state"]: l["label"] for l in st["labels"]}
            states[sid] = {
                "spec_id": sid, "as_of": st["as_of"], "n_states": len(st["probabilities_today"]),
                "kind": "filtered probabilities at the last close, parameters fitted on all data to that date",
                "probabilities": [{"state": k, "label": labels.get(k), "probability": p,
                                   "equity_vol_ann_pct": st["equity_vol_ann_pct"][k],
                                   "equity_mean_ann_pct": st["equity_mean_ann_pct"][k],
                                   "expected_duration_days": st["expected_duration_days"][k],
                                   "is_stress": st["stress_mask"][k]} for k, p in enumerate(st["probabilities_today"])],
                "stress_probability": st["stress_probability_today"],
                "forecast_state_probabilities": st["forecast_state_probabilities"], "transmat": st["transmat"],
                "inputs_missing_on_last_day": st["inputs_missing_on_last_day"],
                "realtime_walkforward_last": st.get("realtime_last")}
        state = {"schema": SCHEMA_STATE, **meta, "experiment_id": "ADV_current-final", "main_spec": main,
                 "as_of": cur["states"][main]["as_of"], "states": states, "data_provenance": prov,
                 "disclaimer": "Descriptive model output, not investment advice. Probabilities are model estimates."}
        # the last day of the registered test; regime_state_latest.json is the live reading once
        # `regime-oracle live refresh` has run (regime_oracle.live), else this same file
        _dump(exports / "regime_state_registered.json", state)
        written.append("regime_state_registered.json")
        if not (res / "live" / "live.json").exists():
            _dump(exports / "regime_state_latest.json", state)
        written.append("regime_state_latest.json")
        # model parameters for the API's online filter
        for sid, st in cur["states"].items():
            _dump(exports / "models" / f"{sid}.json", {"schema": "regime-oracle.model/1", **meta, "spec_id": sid,
                                                       "fitted_through": st["as_of"], "model": st["model"]})
        # history CSVs: hindsight (smoothed, full sample)
        for sid, st in cur["states"].items():
            ser = st["series"]
            rows = []
            for d, p in zip(ser["smoothed_dates"], ser["smoothed"]):
                rows.append({"date": d, "spec_id": sid, "kind": "smoothed_fullsample", **{f"p_{k}": v for k, v in enumerate(p)},
                             "stress": float(np.sum(np.asarray(p)[np.asarray(st["stress_mask"])])),
                             "model_version": MODEL_VERSION, "experiment_id": "ADV_current-final"})
            _write_csv(exports / f"regime_history_{sid}_smoothed.csv", rows)
            written.append(f"regime_history_{sid}_smoothed.csv")
    # real-time walk-forward histories (test period) from the cache via the runner
    try:
        from ..research.run import Ctx
        ctx = Ctx("final", log=lambda m: None)
        for sid in dict.fromkeys([f"CORE4-G{ctx.selected['CORE4']}", f"EQ1-G{ctx.selected['EQ1']}",
                                  f"CORE4-G{ctx.robust['CORE4']}", f"FF1-G{ctx.selected['FF1']}"]):
            run = ctx.wf(sid)
            f = run.frame
            K = run.K
            df = pd.DataFrame({"date": [str(d.date()) for d in f.index], "spec_id": sid, "kind": "filtered_realtime_walkforward"})
            for k in range(K):
                df[f"p_{k}"] = f[f"filt_{k}"].round(6).to_numpy()
            df["stress"] = f["stress_filt"].round(6).to_numpy()
            df["fit_id"] = f["fit_id"].to_numpy()
            df["model_version"] = MODEL_VERSION
            df["experiment_id"] = f"walkforward-{sid}-final"
            df.to_csv(exports / f"regime_history_{sid}_realtime.csv", index=False, lineterminator="\n")
            written.append(f"regime_history_{sid}_realtime.csv")
    except Exception as e:  # noqa: BLE001 - exports of the other files still proceed
        written.append(f"realtime histories skipped: {e}")
    # ---- experiments
    rows = experiment_rows(final)
    if rows:
        _dump(exports / "experiments.json", {"schema": SCHEMA_EXPERIMENTS, **meta, "phase": "final",
                                             "preregistration": "docs/PREREGISTRATION.md", "rows": rows})
        _write_csv(exports / "experiments.csv", rows)
        written += ["experiments.json", "experiments.csv"]
    e0 = res / "final" / "E0_model_selection.csv"
    if e0.exists():
        (exports / "model_selection.csv").write_bytes(e0.read_bytes())
    e2 = res / "final" / "E2_losses.csv"
    if e2.exists():
        (exports / "volatility_forecast_losses.csv").write_bytes(e2.read_bytes())
    e3 = _load(final / "E3_portfolio.json")
    if e3:
        prow = []
        for b, blk in e3["blocks"].items():
            for name, s in blk["summary"].items():
                strat, cost = name.split("|")
                prow.append({"block": b, "strategy": strat, "costs": cost, **{k: v for k, v in s.items() if not isinstance(v, dict)}})
        _write_csv(exports / "portfolio_summary.csv", prow)
        written.append("portfolio_summary.csv")
    e5 = _load(final / "E5_crisis.json")
    if e5:
        trow = [{"block": k, **r} for k, rows_ in e5["timing"].items() for r in rows_]
        _write_csv(exports / "crisis_timing.csv", trow)
        written.append("crisis_timing.csv")
    # ---- Quant terminal: quant-terminal.yaml + results/terminal_experiments.json
    qt = ["# Quant terminal manifest (see quant-terminal/sdk/terminal_sdk.py). Written by regime_oracle.export.",
           'name: "Market Regime Oracle"', 'category: "quant_trading"',
           "summary: " + json.dumps("Hidden Markov regime models from scratch (forward-backward, Viterbi, Baum-Welch, "
                                    "Markov-switching AR, Gibbs sampling) on point-in-time market data; pre-registered "
                                    "tests of persistence, volatility forecasting, regime-aware allocation, stability "
                                    "and crisis timing."),
           "data_sources: " + _yaml_list(["Yahoo Finance (ETFs, indices)", "FRED (VIX, Treasury yields, Moody's spreads)",
                                          "Kenneth French data library"]),
           "outputs: " + _yaml_list(["results/exports/regime_state_latest.json", "results/exports/experiments.json",
                                     "results/exports/regime_history_*.csv", "results/terminal_experiments.json",
                                     "results/manifests/*.json"]),
           'repository: "' + REPO + '"', 'demo: "https://rasmuscodes.github.io/projects/market-regime-oracle/"']
    (root / "quant-terminal.yaml").write_text("\n".join(qt) + "\n", encoding="utf-8", newline="\n")
    sdk_rows = []
    for r in rows:
        if not r["primary"]:
            continue
        m = {k: v for k, v in (("estimate", r["estimate"]), ("t_stat", r["t_stat"]), ("p_value", r["p_value"]))
             if v is not None}
        sdk_rows.append({"name": r["experiment_id"], "metrics": m, "logged": gen, "oos": True, "costs":
                         "stated" if r["question"].startswith("Q3") else None, "result_kind": "pre-registered test",
                         "period": "test", "hypothesis": r["question"], "verdict": r["verdict"],
                         "dataset": "Yahoo/FRED/French point-in-time panel"})
    _dump(res / "terminal_experiments.json", sdk_rows)
    written.append("terminal_experiments.json")
    # ---- quant-research-os run manifests
    data_entries = [{"dataset": p["series"], "role": "input", "sha256": p["sha256"], "source": p["source"],
                     "license": p["license"], "licensed": p["license"] != "open", "knowledge_time": p["fetched_at"],
                     "kind": "raw download"} for p in prov if p.get("sha256")]
    for exp in ("E0_model_selection", "E1_persistence", "E2_volatility", "E3_portfolio", "E4_stability", "E5_crisis"):
        d = _load(final / f"{exp}.json")
        if d is None:
            continue
        metrics = {}
        if exp == "E3_portfolio":
            pb = d.get("primary_block")
            for name, s in d["blocks"].get(pb, {}).get("summary", {}).items():
                if name.endswith("|base"):
                    metrics[f"sharpe_excess_{name.split('|')[0]}"] = s["sharpe_excess"]
        mf = {"schema": "qros.run-manifest/1", "project": "market-regime-oracle",
              "experiment": {"name": exp, "family": f"market-regime-oracle/{exp.split('_')[0]}", "model": "hmm",
                             "model_version": MODEL_VERSION, "tags": ["regimes", "hmm", "pre-registered"],
                             "hypothesis": {"title": exp, "statement": "see docs/PREREGISTRATION.md",
                                            "registered_at_claimed": "commit of docs/PREREGISTRATION.md", "register": False}},
              "code": {"repo": REPO, "language": "python", "commit": commit, "entry_point": "regime_oracle.research.run",
                       "command": ["python", "-m", "regime_oracle.research.run", "--phase", "final", "--only", exp.split("_")[0]]},
              "params": {"periods": d.get("periods"), "stress_vol_ann": d.get("stress_vol_ann")}, "seed": 0,
              "periods": {"train": ["1993-02-01", "2012-12-31"], "test": ["2013-01-01", d.get("data_last_date", {}).get("daily")]},
              "periods_per_year": 252, "data": data_entries,
              "results": {"metrics": metrics or {"n_rows": float(len(experiment_rows(final)))},
                          "meta": {"result_file": f"results/final/{exp}.json"}},
              "artifacts": [{"name": exp, "path": f"../final/{exp}.json", "sha256": _sha256(final / f"{exp}.json"),
                             "kind": "result"}],
              "started_at": d.get("generated_at"), "finished_at": d.get("generated_at")}
        _dump(res / "manifests" / f"{exp}.json", mf)
        written.append(f"manifests/{exp}.json")
    _dump(exports / "index.json", {"schema": "regime-oracle.export-index/1", **meta, "files": written,
                                   "data_provenance": prov})
    return {"written": written, **meta}


if __name__ == "__main__":
    print(json.dumps(export_all(), indent=1))
