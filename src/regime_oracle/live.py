"""Live regime readings after the registered test sample.

The pre-registered walk-forward (results/final) ends at the last close of the sealed test sample,
:data:`regime_oracle.research.specs.REGISTERED_END` (25 November 2026). The live system continues the same protocol
one close at a time, so every reading is what the model could have known at that close:

* each specification is re-estimated at the first trading day of every month on all complete rows before it
  (expanding window, warm start from the previous month, full random restarts every 12th refit), exactly as
  :func:`regime_oracle.research.walkforward.run_walkforward` does;
* the forward filter runs from the first row through the latest close with the current month's parameters;
* inputs not yet published at the last close (a Treasury yield, the next-day credit spread) are marginalised out.

Data are fetched into their own store (``data/live``; env ``REGIME_ORACLE_LIVE_DATA``), so the registered snapshot
in ``data/`` never changes.

Files in results/live/ (derived analytics only, no vendor rows):
  state.json           the chain of monthly fits per specification (parameters, dates, labels), seeded from the last
                       registered walk-forward fit
  ledger.csv           append-only: one row per (close, specification), written the first time that close was
                       computed, with the time it was recorded - the audit trail of real-time calls
  realtime_<spec>.csv  every live close recomputed with the current data
  live.json            compact file for the web terminal (schema regime-oracle.live/1)
  last_run.json        status of the latest run
plus results/exports/regime_state_latest.json (schema regime-oracle.regime-state/1) and web/data/live.json (the
terminal's local copy; the published terminal reads results/live/live.json from GitHub).

Command line: ``regime-oracle live init`` and ``regime-oracle live refresh [--no-fetch] [--commit] [--push]``.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import MODEL_VERSION, __version__
from .data import DataStore, build_daily_panel, feature_matrix, fetch_all, load_config
from .data.store import project_root
from .hmm import HiddenMarkovModel, label_regimes, profile_regimes
from .research.specs import REGISTERED_END, get_spec
from .research.walkforward import refit_positions

__all__ = ["LIVE_SCHEMA", "RAW_URL", "live_dir", "live_store", "live_specs", "init_state", "load_state",
           "update_specs", "refresh", "commit_and_push"]

LIVE_SCHEMA = "regime-oracle.live/1"
STATE_SCHEMA = "regime-oracle.live-state/1"
REPO = "https://github.com/RasmusCodes/market-regime-oracle"
RAW_URL = "https://raw.githubusercontent.com/RasmusCodes/market-regime-oracle/main/results/live/live.json"
N_INIT = 2                  # as the registered walk-forward (research.run.Ctx.wf)
FULL_RESTART_EVERY = 12
HORIZONS = (1, 5, 21, 63)
DESCRIPTORS = {"equity": "SPY_ret", "vix": "VIX_dlog", "y10": "UST10Y_bp", "credit": "BAA10Y_bp",
               "usd": "DXY_dlog", "oil": "USO_ret", "gold": "GLD_ret"}
LEDGER_FIELDS = ["recorded_at", "as_of", "spec_id", "n_states", "stress", "probabilities", "most_likely_state",
                 "most_likely_label", "fit_date", "inputs_missing", "model_version", "code_commit"]
LIVE_FILES = ["results/live/state.json", "results/live/ledger.csv", "results/live/live.json",
              "results/live/last_run.json", "results/exports/regime_state_latest.json", "web/data/live.json"]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def _git(root: Path, *args, timeout: int = 120) -> subprocess.CompletedProcess:
    # no console window when the scheduled task runs under pythonw.exe
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=timeout,
                          creationflags=flags)


def _commit_of(root: Path) -> str | None:
    try:
        return _git(root, "rev-parse", "HEAD", timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def live_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "results" / "live"


def live_store(root: Path | None = None) -> DataStore:
    env = os.environ.get("REGIME_ORACLE_LIVE_DATA")
    return DataStore(Path(env) if env else (root or project_root()) / "data" / "live")


def live_specs(root: Path | None = None) -> list[str]:
    """The four specifications shown as "today" in the terminal: K* and the BIC choice for CORE4 and EQ1."""
    p = (root or project_root()) / "results" / "dev" / "E0_selected.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    sel = d["selected"]
    bic = {fs: v["by_bic"] for fs, v in d.get("detail", {}).items()}
    return list(dict.fromkeys([f"CORE4-G{sel['CORE4']}", f"CORE4-G{bic['CORE4']}", f"EQ1-G{sel['EQ1']}",
                               f"EQ1-G{bic['EQ1']}"]))


# ------------------------------------------------------------------------------------------------------ state

def init_state(root: Path | None = None, specs: list[str] | None = None) -> dict:
    """Seed results/live/state.json with the last fit of each registered walk-forward run (needs results/cache)."""
    from .research.run import Ctx
    root = root or project_root()
    ctx = Ctx("final", log=lambda m: None)
    state = {"schema": STATE_SCHEMA, "registered_end": REGISTERED_END["daily"], "created_at": _now(), "specs": {}}
    for sid in specs or live_specs(root):
        run = ctx.wf(sid)
        f = run.fits[-1]
        state["specs"][sid] = {
            "fits": [{"refit_index": int(f["fit_id"]), "date": f["date"], "train_start": f["train_start"],
                      "train_end": f["train_end"], "loglik": f["loglik"], "n_iter": f["n_iter"],
                      "converged": f["converged"], "params": f["params"],
                      "source": "registered walk-forward (results/final), last refit"}],
            "registered_last": {"date": str(run.frame.index[-1].date()),
                                "stress": float(run.frame["stress_filt"].iloc[-1]),
                                "filtered": [float(run.frame[f"filt_{k}"].iloc[-1]) for k in range(run.K)]}}
    _dump(live_dir(root) / "state.json", state)
    return state


def load_state(root: Path | None = None) -> dict:
    p = live_dir(root) / "state.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `regime-oracle live init` once (needs the registered "
                                "walk-forward cache in results/cache)")
    return json.loads(p.read_text(encoding="utf-8"))


def _describe(spec, model: HiddenMarkovModel, panel: pd.DataFrame, D: np.ndarray, dates: pd.DatetimeIndex,
              train_end: int) -> dict:
    """Labels and profiles of a fit, from smoothed probabilities on its own training rows."""
    Dtr = D[:train_end]
    ok = ~np.isnan(Dtr).any(axis=1)
    sm = model.predict_proba(Dtr[ok], "smoothed")
    desc = pd.DataFrame({k: panel[v] for k, v in DESCRIPTORS.items() if v in panel}).reindex(dates[:train_end][ok])
    lab = label_regimes(profile_regimes(sm, desc, model.transmat_))
    mu, sd = spec.equity_moments(model)
    return {"labels": [x["label"] for x in lab], "rules": [x["rule"] for x in lab],
            "equity_mean_ann_pct": np.round(mu * 252, 3).tolist(),
            "equity_vol_ann_pct": np.round(sd * np.sqrt(252), 3).tolist(),
            "stress_mask": [bool(v) for v in spec.stress_mask(model)]}


def update_specs(panel: pd.DataFrame, state: dict, log=print) -> dict:
    """Advance every specification in ``state`` to the panel's last row: monthly refits after the last fit, then
    real-time filtering of every row after the registered end. Returns {spec_id: result}; ``state`` is updated in
    place (new fits appended, labels stored with each fit)."""
    reg_end = pd.Timestamp(state["registered_end"])
    out = {}
    for sid, st in state["specs"].items():
        spec = get_spec(sid)
        X = feature_matrix(panel, spec.features)
        D, dates = spec.design(X)
        fits = st["fits"]
        # ---- monthly refits after the last fit's month (same rules as research.walkforward.run_walkforward)
        next_month = (pd.Timestamp(fits[-1]["date"]) + pd.offsets.MonthBegin(1)).normalize()
        for p in refit_positions(dates, next_month, dates[-1], "M"):
            prev = HiddenMarkovModel.from_dict(fits[-1]["params"])
            r = int(fits[-1]["refit_index"]) + 1
            model = spec.make(n_init=N_INIT, seed=0)
            full = r % FULL_RESTART_EVERY == 0
            if not full:
                model.n_init = 1
            train = D[:p]
            train = train[~np.isnan(train).any(axis=1)]
            model.fit(train, init_from=prev)
            spec.canonical_order(model)
            info = model.fit_info_
            fits.append({"refit_index": r, "date": str(dates[p].date()), "train_start": str(dates[0].date()),
                         "train_end": str(dates[p - 1].date()), "loglik": info.loglik, "n_iter": info.n_iter,
                         "converged": bool(info.converged), "full_restarts": bool(full), "params": model.to_dict(),
                         "source": "live refit", "fitted_at": _now()})
            log(f"{sid}: refit {r} at {dates[p].date()} (log-lik {info.loglik:.1f}, {info.n_iter} iterations)")
        pos = [int(np.searchsorted(dates.values, np.datetime64(f["date"]))) for f in fits]
        for f, p in zip(fits, pos):
            if "labels" not in f:
                f.update(_describe(spec, HiddenMarkovModel.from_dict(f["params"]), panel, D, dates, p))
        # ---- real-time filtering of the live rows, segment by segment
        live_rows = np.flatnonzero(dates > reg_end)
        rows = []
        for i, f in enumerate(fits):
            a, b = pos[i], (pos[i + 1] if i + 1 < len(fits) else len(dates))
            seg = live_rows[(live_rows >= a) & (live_rows < b)]
            if not len(seg):
                continue
            fw = HiddenMarkovModel.from_dict(f["params"]).forward(D[:b])
            mask = np.asarray(f["stress_mask"], bool)
            for t in seg:
                k = int(np.argmax(fw.filtered[t]))
                rows.append({"date": dates[t], "filtered": fw.filtered[t], "stress": float(fw.filtered[t][mask].sum()),
                             "fit_date": f["date"], "state": k, "label": f["labels"][k],
                             "missing": [c for c, v in zip(X.columns, D[t]) if np.isnan(v)]})
        m = HiddenMarkovModel.from_dict(fits[-1]["params"])
        A = np.asarray(m.transmat_)
        res = {"K": spec.K, "rows": rows, "fit": fits[-1], "transmat": A, "stationary": m.stationary(),
               "durations": m.expected_durations(), "columns": list(X.columns)}
        if rows:
            p_T = rows[-1]["filtered"]
            res["forecast"] = {str(h): (p_T @ np.linalg.matrix_power(A, h)).tolist() for h in HORIZONS}
        out[sid] = res
    return out


# ------------------------------------------------------------------------------------------------------ outputs

def _read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _append_ledger(path: Path, results: dict, recorded_at: str, commit: str | None) -> int:
    """Append rows for (as_of, spec) pairs never recorded before; earlier rows are never rewritten."""
    seen = {(r["as_of"], r["spec_id"]) for r in _read_ledger(path)}
    new = []
    for sid, res in results.items():
        for r in res["rows"]:
            d = str(r["date"].date())
            if (d, sid) in seen:
                continue
            new.append({"recorded_at": recorded_at, "as_of": d, "spec_id": sid, "n_states": res["K"],
                        "stress": f"{r['stress']:.6f}", "probabilities": ";".join(f"{x:.6f}" for x in r["filtered"]),
                        "most_likely_state": r["state"], "most_likely_label": r["label"], "fit_date": r["fit_date"],
                        "inputs_missing": ";".join(r["missing"]), "model_version": MODEL_VERSION,
                        "code_commit": commit or ""})
    if not new:
        return 0
    new.sort(key=lambda r: (r["as_of"], r["spec_id"]))
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS, lineterminator="\n")
        if not exists:
            w.writeheader()
        w.writerows(new)
    return len(new)


def _milli(a) -> list:
    return np.rint(np.asarray(a, float) * 1000).astype(int).tolist()


def _r(x, nd=4):
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _live_json(results: dict, state: dict, main: str, ledger: list[dict], meta: dict) -> dict:
    dates = sorted({r["date"] for res in results.values() for r in res["rows"]})
    first_rec: dict = {}
    for row in ledger:
        if row["spec_id"] == main:
            first_rec.setdefault(row["as_of"], row["recorded_at"])
    specs, hist = {}, {}
    for sid, res in results.items():
        if not res["rows"]:
            continue
        last, f = res["rows"][-1], res["fit"]
        specs[sid] = _r({
            "as_of": str(last["date"].date()), "n_states": res["K"], "probabilities": last["filtered"].tolist(),
            "stress_probability": last["stress"], "stress_mask": f["stress_mask"], "labels": f["labels"],
            "rules": f["rules"], "equity_vol_ann_pct": f["equity_vol_ann_pct"],
            "equity_mean_ann_pct": f["equity_mean_ann_pct"], "expected_duration_days": res["durations"].tolist(),
            "stationary": res["stationary"].tolist(), "transmat": res["transmat"].tolist(),
            "forecast_state_probabilities": res.get("forecast", {}), "inputs_missing_on_last_day": last["missing"],
            "inputs": res["columns"],
            "fit": {"date": f["date"], "train_start": f["train_start"], "train_end": f["train_end"],
                    "refit_index": f["refit_index"], "source": f["source"], "full_restarts": f.get("full_restarts")},
            "registered_last": state["specs"][sid].get("registered_last")}, 5)
        by_date = {r["date"]: r for r in res["rows"]}
        hist[sid] = {"stress": [(_milli([by_date[d]["stress"]])[0] if d in by_date else None) for d in dates],
                     "probs": [(_milli(by_date[d]["filtered"]) if d in by_date else None) for d in dates],
                     "fit_date": [(by_date[d]["fit_date"] if d in by_date else None) for d in dates]}
    as_of = max(s["as_of"] for s in specs.values()) if specs else None
    return {"schema": LIVE_SCHEMA, **meta, "as_of": as_of, "registered_end": state["registered_end"],
            "main_spec": main, "source": RAW_URL,
            "protocol": "Re-estimated on the first trading day of every month on all earlier data (warm start, full "
                        "restarts every 12th refit); filtered probabilities at each close with the inputs published "
                        "by then. Continues the pre-registered walk-forward, which ends at registered_end.",
            "specs": specs,
            "history": {"dates": [str(d.date()) for d in dates],
                        "first_recorded_at": [first_rec.get(str(d.date())) for d in dates], "specs": hist},
            "disclaimer": "Research output, not investment advice. Probabilities are model estimates."}


def _state_export(results: dict, main: str, meta: dict, store: DataStore) -> dict:
    from .export.platform import SCHEMA_STATE, provenance
    states = {}
    for sid, res in results.items():
        if not res["rows"]:
            continue
        last, f = res["rows"][-1], res["fit"]
        states[sid] = {
            "spec_id": sid, "as_of": str(last["date"].date()), "n_states": res["K"],
            "kind": "live: filtered probabilities at the last close; parameters re-estimated monthly on earlier data",
            "probabilities": [{"state": k, "label": f["labels"][k], "probability": float(p),
                               "equity_vol_ann_pct": float(f["equity_vol_ann_pct"][k]),
                               "equity_mean_ann_pct": float(f["equity_mean_ann_pct"][k]),
                               "expected_duration_days": float(res["durations"][k]),
                               "is_stress": bool(f["stress_mask"][k])} for k, p in enumerate(last["filtered"])],
            "stress_probability": float(last["stress"]), "forecast_state_probabilities": res.get("forecast", {}),
            "transmat": res["transmat"].tolist(), "inputs_missing_on_last_day": last["missing"],
            "fit": {"date": f["date"], "train_end": f["train_end"], "refit_index": f["refit_index"]}}
    as_of = states[main]["as_of"] if main in states else max(s["as_of"] for s in states.values())
    return _r({"schema": SCHEMA_STATE, **meta, "experiment_id": "live", "main_spec": main, "as_of": as_of,
               "states": states, "data_provenance": provenance(store),
               "disclaimer": "Descriptive model output, not investment advice. Probabilities are model estimates."}, 6)


def refresh(fetch: bool = True, root: Path | None = None, log=print, panel: pd.DataFrame | None = None) -> dict:
    """Fetch data (unless ``fetch`` is False), advance every live specification and write all live outputs."""
    root = root or project_root()
    out_dir = live_dir(root)
    store = live_store(root)
    cfg = load_config()
    status: dict = {"started_at": _now(), "fetch": bool(fetch and panel is None), "failed_series": {}}
    if panel is None:
        if fetch:
            only = [s for s, sp in cfg["series"].items() if sp["source"] != "french"]
            res = fetch_all(store, cfg, only=only)
            status["failed_series"] = {k: v for k, v in res.items() if isinstance(v, str)}
            if status["failed_series"]:
                log(f"fetch failures (older files kept): {status['failed_series']}")
        panel = build_daily_panel(store, cfg)
        store.save_processed("panel_daily", panel)
        # consistency with the registered snapshot: the same history must give the same model inputs
        reg = DataStore()
        if reg.root != store.root and reg.has_processed("panel_daily"):
            old = reg.load_processed("panel_daily").loc[:REGISTERED_END["daily"]]
            cols = ["SPY_ret", "VIX_dlog", "UST10Y_bp", "BAA10Y_bp"]
            common = old.index.intersection(panel.index)
            diff = (panel.loc[common, cols] - old.loc[common, cols]).abs().max()
            status["max_abs_input_diff_vs_registered"] = {c: (None if not np.isfinite(v) else float(v))
                                                          for c, v in diff.items()}
    status["data_last"] = str(panel.index[-1].date())
    state = load_state(root)
    results = update_specs(panel, state, log=log)
    _dump(out_dir / "state.json", state)
    commit = _commit_of(root)
    meta = {"generated_at": _now(), "package_version": __version__, "model_version": MODEL_VERSION,
            "code_commit": commit, "repository": REPO}
    main = next(iter(state["specs"]))
    status["ledger_rows_added"] = _append_ledger(out_dir / "ledger.csv", results, meta["generated_at"], commit)
    for sid, res in results.items():
        if not res["rows"]:
            continue
        df = pd.DataFrame({"date": [str(r["date"].date()) for r in res["rows"]], "spec_id": sid,
                           "kind": "filtered_live"})
        for k in range(res["K"]):
            df[f"p_{k}"] = [round(float(r["filtered"][k]), 6) for r in res["rows"]]
        df["stress"] = [round(r["stress"], 6) for r in res["rows"]]
        df["fit_date"] = [r["fit_date"] for r in res["rows"]]
        df["inputs_missing"] = [";".join(r["missing"]) for r in res["rows"]]
        df["model_version"] = MODEL_VERSION
        df.to_csv(out_dir / f"realtime_{sid}.csv", index=False, lineterminator="\n")
    from .export.web import assert_policy
    lj = _live_json(results, state, main, _read_ledger(out_dir / "ledger.csv"), meta)
    assert_policy(lj)
    _dump(out_dir / "live.json", lj)
    if (root / "web" / "data").exists():
        _dump(root / "web" / "data" / "live.json", lj)
    _dump(root / "results" / "exports" / "regime_state_latest.json", _state_export(results, main, meta, store))
    status.update({"finished_at": _now(), "as_of": lj["as_of"], "ok": True,
                   "stress": {sid: s["stress_probability"] for sid, s in lj["specs"].items()},
                   "n_fits": {sid: len(st["fits"]) for sid, st in state["specs"].items()}})
    _dump(out_dir / "last_run.json", status)
    return status


# ------------------------------------------------------------------------------------------------------ git

def _is_live_path(p: str) -> bool:
    return p in LIVE_FILES or (p.startswith("results/live/realtime_") and p.endswith(".csv"))


def _commit_message(root: Path) -> str:
    """'Live regime reading <date> (<main> stress x%)', or a data-refresh message when the run recorded no new close
    (the job runs every day; weekends and holidays have no session)."""
    lj = json.loads((live_dir(root) / "live.json").read_text(encoding="utf-8"))
    run = live_dir(root) / "last_run.json"
    added = json.loads(run.read_text(encoding="utf-8")).get("ledger_rows_added") if run.exists() else None
    if added == 0:
        return f"Live data refresh, no new close (latest reading {lj['as_of']})"
    main = lj["main_spec"]
    s = lj["specs"].get(main, {}).get("stress_probability")
    return f"Live regime reading {lj['as_of']}" + (f" ({main} stress {s:.0%})" if s is not None else "")


def commit_and_push(root: Path | None = None, push: bool = True) -> dict:
    """Commit ONLY the live files and push - and only when local main equals origin/main apart from earlier live
    commits that did not get pushed (a network failure), so a scheduled run never publishes unrelated local work.
    Anything unusual means: skip and say why."""
    root = root or project_root()
    paths = [p for p in LIVE_FILES if (root / p).exists()]
    paths += sorted(p.relative_to(root).as_posix() for p in live_dir(root).glob("realtime_*.csv"))
    helper = ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]
    try:
        if _git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() != "main":
            return {"committed": False, "reason": "not on main"}
        f = _git(root, *helper, "fetch", "--quiet", "origin", "main")
        if f.returncode != 0:
            return {"committed": False, "reason": "fetch failed: " + f.stderr.strip()[:200]}
        behind = _git(root, "rev-list", "--count", "HEAD..origin/main").stdout.strip()
        if behind != "0":
            return {"committed": False, "reason": f"local main is {behind} behind origin/main"}
        for sha in _git(root, "rev-list", "origin/main..HEAD").stdout.split():
            touched = _git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", sha).stdout.split()
            if not touched or not all(_is_live_path(p) for p in touched):
                return {"committed": False, "reason": f"local main has unpushed work ({sha[:7]}) besides live readings"}
        _git(root, "add", "--", *paths)
        changed = _git(root, "diff", "--cached", "--name-only", "--", *paths).stdout.split()
        if not changed:
            if push and _git(root, "rev-list", "--count", "origin/main..HEAD").stdout.strip() != "0":
                p = _git(root, *helper, "push", "origin", "main", timeout=180)
                return {"committed": False, "pushed": p.returncode == 0, "reason": "no changes; pushed earlier live commits"
                        if p.returncode == 0 else "no changes; push failed: " + p.stderr.strip()[:200]}
            return {"committed": False, "reason": "no changes"}
        c = _git(root, "commit", "--only", "-m", _commit_message(root), "--", *paths)
        if c.returncode != 0:
            return {"committed": False, "reason": "commit failed: " + (c.stderr or c.stdout).strip()[:200]}
        sha = _git(root, "rev-parse", "HEAD").stdout.strip()
        if not push:
            return {"committed": True, "commit": sha, "pushed": False}
        p = _git(root, *helper, "push", "origin", "main", timeout=180)
        if p.returncode != 0:
            return {"committed": True, "commit": sha, "pushed": False, "reason": p.stderr.strip()[:200]}
        return {"committed": True, "commit": sha, "pushed": True, "files": changed}
    except Exception as e:  # noqa: BLE001
        return {"committed": False, "reason": f"{type(e).__name__}: {e}"}
