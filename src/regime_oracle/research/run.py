"""Experiment runner: ``python -m regime_oracle.research.run --phase dev|final [--only E0 E1 ...]``.

Phases (docs/PREREGISTRATION.md):
  dev    estimation on the training period, evaluation on the validation period (development; choices made here)
  final  estimation through the end of validation, evaluation on the sealed test period (run once, after the
         pre-registration was committed)

Every experiment writes results/<phase>/<experiment>.json (+ CSV tables) with a provenance header.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import MODEL_VERSION, __version__
from ..data import DataStore, feature_matrix
from ..data.store import project_root
from . import crisis, portfolio, stability, stats, volforecast
from .specs import REGISTERED_END, SPLITS, STRESS_VOL_ANN, get_spec
from .walkforward import run_walkforward, variance_forecast

PHASES = {
    "dev": {"daily": {"fit_end": "2004-12-31", "eval_start": "2005-01-01", "eval_end": "2012-12-31"},
            "french": {"fit_end": "1969-12-31", "eval_start": "1970-01-01", "eval_end": "1994-12-31"}},
    "final": {"daily": {"fit_end": "2012-12-31", "eval_start": "2013-01-01", "eval_end": "2099-12-31"},
              "french": {"fit_end": "1994-12-31", "eval_start": "1995-01-01", "eval_end": "2099-12-31"}},
}
FREQ = {"daily": "M", "french": "Q"}
COSTS = {"base": 5.0, "high": 20.0}       # bp per unit of turnover
BAND = 0.05


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o.date()) if isinstance(o, pd.Timestamp) else str(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class Ctx:
    def __init__(self, phase: str, out: Path | None = None, log=print):
        self.phase = phase
        self.cfg = PHASES[phase]
        self.root = project_root()
        self.out = out or (self.root / "results" / phase)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = self.root / "results" / "cache"
        self.store = DataStore()
        # the registered samples end at REGISTERED_END even if the data store holds later rows
        self.daily = self.store.load_processed("panel_daily").loc[:REGISTERED_END["daily"]]
        self.french = self.store.load_processed("panel_french").loc[:REGISTERED_END["french"]]
        self.log = log
        self.selected, self.robust = self._load_selected()

    def _load_selected(self) -> tuple[dict, dict]:
        """K* (primary, development rule) and the BIC choice (robustness) per feature set, from results/dev."""
        p = self.root / "results" / "dev" / "E0_selected.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            return d["selected"], {fs: v["by_bic"] for fs, v in d.get("detail", {}).items()}
        return {}, {}

    def ks(self, fs: str) -> list[tuple[int, bool]]:
        """[(K, is_primary)]: K* first, then the BIC choice and K = 2 as pre-registered robustness variants."""
        out = [(self.selected.get(fs, 2), True)]
        for K in (self.robust.get(fs), 2):
            if K and K not in [k for k, _ in out]:
                out.append((K, False))
        return out

    def panel(self, kind):
        return self.daily if kind == "daily" else self.french

    def header(self, experiment: str, extra: dict | None = None) -> dict:
        man = self.store.manifest()
        return {"experiment_id": f"{experiment}-{self.phase}", "experiment": experiment, "phase": self.phase,
                "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                "package_version": __version__, "model_version": MODEL_VERSION,
                "data_last_date": {"daily": str(self.daily.index[-1].date()), "french": str(self.french.index[-1].date())},
                "data_fetched_at": {k: v.get("fetched_at") for k, v in man.items() if k in ("SPY", "VIX", "UST10Y", "BAA10Y", "FF_MKT")},
                "periods": self.cfg, "stress_vol_ann": STRESS_VOL_ANN, **(extra or {})}

    def save(self, name: str, obj: dict) -> Path:
        p = self.out / f"{name}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(_jsonable(obj), f, indent=1, allow_nan=False)
        return p

    def wf(self, spec_id: str, assets: bool = False, n_init: int = 2):
        spec = get_spec(spec_id)
        kind = spec.panel_kind
        c = self.cfg[kind]
        A = self.asset_returns(kind) if assets else None
        return run_walkforward(spec, self.panel(kind), c["eval_start"], c["eval_end"], FREQ[kind], n_init=n_init,
                               assets=A, cache_dir=self.cache)

    def asset_returns(self, kind: str) -> pd.DataFrame:
        if kind == "daily":
            P = self.daily
            return pd.DataFrame({"SPY": np.expm1(P["SPY_ret"] / 100.0), "IEF": np.expm1(P["IEF_ret"] / 100.0)})
        P = self.french
        return pd.DataFrame({"MKT": P["FF_MKT"] / 100.0})


# --------------------------------------------------------------------------------------------- E0 model selection

def e0_model_selection(ctx: Ctx, feature_sets=("EQ1", "CORE4", "FF1"), K_fixed=range(1, 11), K_wf=range(1, 7)) -> dict:
    rows = []
    for fs in feature_sets:
        kind = "french" if fs == "FF1" else "daily"
        c = ctx.cfg[kind]
        X = feature_matrix(ctx.panel(kind), fs, end=c["eval_end"]).dropna()
        Xtr = X.loc[:c["fit_end"]].to_numpy(float)
        Xev = X.loc[c["eval_start"]:c["eval_end"]].to_numpy(float)
        for K in K_fixed:
            t0 = time.perf_counter()
            spec = get_spec(f"{fs}-G{K}")
            m = spec.make(n_init=4, seed=0, max_iter=500).fit(Xtr)
            ic = m.information_criteria(Xtr)
            tot, terms = m.oos_loglik(Xtr, Xev)
            row = {"feature_set": fs, "K": K, **{k: ic[k] for k in ("loglik", "n_params", "n_obs", "aic", "bic", "hqc")},
                   "oos_fixed_ll_per_day": tot / len(terms), "n_eval": len(terms), "converged": m.fit_info_.converged}
            if K in K_wf:
                run = ctx.wf(f"{fs}-G{K}")
                lc = run.frame["logc"].reindex(X.loc[c["eval_start"]:c["eval_end"]].index)
                row["oos_wf_ll_per_day"] = float(lc.mean())
                row["oos_wf_n"] = int(lc.notna().sum())
            rows.append(row)
            ctx.log(f"E0 {fs} K={K}: bic={ic['bic']:.1f} oos_fixed={row['oos_fixed_ll_per_day']:.4f} "
                    f"wf={row.get('oos_wf_ll_per_day', float('nan')):.4f} ({time.perf_counter() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(ctx.out / "E0_model_selection.csv", index=False)
    selected = {}
    for fs in feature_sets:
        d = df[(df.feature_set == fs) & df["oos_wf_ll_per_day"].notna()]
        selected[fs] = {"by_wf_oos": int(d.loc[d["oos_wf_ll_per_day"].idxmax(), "K"]),
                        "by_bic": int(df[df.feature_set == fs].sort_values("bic").iloc[0]["K"]),
                        "by_aic": int(df[df.feature_set == fs].sort_values("aic").iloc[0]["K"]),
                        "by_fixed_oos": int(df[df.feature_set == fs].sort_values("oos_fixed_ll_per_day").iloc[-1]["K"])}
    res = {**ctx.header("E0"), "rule": "K* = argmax walk-forward out-of-sample predictive log-likelihood per day, K = 1..6",
           "table": rows, "selected_this_phase": selected}
    ctx.save("E0_model_selection", res)
    if ctx.phase == "dev":
        ctx.save("E0_selected", {**ctx.header("E0"), "selected": {fs: v["by_wf_oos"] for fs, v in selected.items()},
                                 "detail": selected})
        ctx.selected = {fs: v["by_wf_oos"] for fs, v in selected.items()}
    return res


# --------------------------------------------------------------------------------------------- E1 persistence

def e1_persistence(ctx: Ctx) -> dict:
    out = {**ctx.header("E1"), "tests": [], "sojourns": []}
    from .. import markov
    for fs in ("EQ1", "CORE4", "FF1"):
        kind = "french" if fs == "FF1" else "daily"
        c = ctx.cfg[kind]
        X = feature_matrix(ctx.panel(kind), fs, end=c["eval_end"]).dropna()
        ev = X.loc[c["eval_start"]:c["eval_end"]].index
        one = ctx.wf(f"{fs}-G1").frame["logc"]
        for K, primary in ctx.ks(fs):
            hmm = ctx.wf(f"{fs}-G{K}").frame["logc"]
            iid = ctx.wf(f"{fs}-IID{K}").frame["logc"]
            for name, other in (("iid_mixture", iid), ("single_gaussian", one)):
                d = (hmm - other).reindex(ev).dropna()
                t = stats.hac_mean_test(d.to_numpy(), lags=21, alternative="greater")
                out["tests"].append({"feature_set": fs, "K": K, "primary": primary, "benchmark": name,
                                     "mean_ll_gain_per_day": t["mean"], "t_hac": t["t"], "p_one_sided": t["p"],
                                     "n": t["n"], "total_ll_gain": float(d.sum())})
        K = ctx.selected.get(fs, 2)
        # sojourn times of the decoded path, fitted on all data up to the end of the evaluation window
        spec = get_spec(f"{fs}-G{K}")
        m = spec.make(n_init=4, seed=0).fit(X.to_numpy(float))
        path, _ = m.decode(X.to_numpy(float))
        soj = markov.sojourn_times(path)
        mu, sd = spec.equity_moments(m)
        for k in range(K):
            comp = soj.get(k, {}).get("complete", np.array([]))
            g = markov.geometric_sojourn_test(comp)
            out["sojourns"].append({"feature_set": fs, "K": K, "state": k, "eq_vol_ann": float(sd[k] * np.sqrt(252)),
                                    "p_stay": float(m.transmat_[k, k]),
                                    "expected_duration_model": float(1 / (1 - m.transmat_[k, k])),
                                    "n_spells": int(len(comp)), "mean_spell": float(comp.mean()) if len(comp) else None,
                                    "median_spell": float(np.median(comp)) if len(comp) else None,
                                    "cv": g.get("cv"), "cv_geometric": g.get("cv_geom"), "chi2_p": g.get("p_value")})
        ctx.log(f"E1 {fs} K={K} done")
    prim = [r for r in out["tests"] if r["primary"]]
    for r, a in zip(prim, stats.holm([r["p_one_sided"] for r in prim])):
        r["p_holm"] = float(a)
    ctx.save("E1_persistence", out)
    return out


# --------------------------------------------------------------------------------------------- E2 volatility

def e2_volatility(ctx: Ctx, hs=(1, 5, 21)) -> dict:
    out = {**ctx.header("E2"), "losses": [], "tests": [], "encompassing": []}
    for kind, fs_list in (("daily", ("CORE4", "EQ1")), ("french", ("FF1",))):
        c = ctx.cfg[kind]
        P = ctx.panel(kind)
        r = (P["SPY_ret"] if kind == "daily" else np.log1p(P["FF_MKT"] / 100.0) * 100.0).rename("r")
        r = r.loc[:c["eval_end"]].dropna()
        fc = {}
        for fs in fs_list:
            for K, _ in ctx.ks(fs):
                run = ctx.wf(f"{fs}-G{K}")
                for h in hs:
                    fc[(f"HMM-{fs}-G{K}", h)] = variance_forecast(run, h).reindex(r.index)
        garch = volforecast.garch_forecast(r, hs, start=c["eval_start"])
        for h in hs:
            fc[("EWMA", h)] = volforecast.ewma_forecast(r, h)
            fc[("HAR", h)] = volforecast.har_level_forecast(r, h, c["eval_start"])
            fc[("HAR-log", h)] = volforecast.har_forecast(r, h, c["eval_start"])
            fc[("GARCH", h)] = garch[h].reindex(r.index)
            if kind == "daily":
                fc[("VIX", h)] = volforecast.vix_forecast(r, P["VIX"].reindex(r.index), h, c["eval_start"])
        for h in hs:
            rv = volforecast.realized_forward(r, h)
            names = [n for (n, hh) in fc if hh == h]
            df = pd.concat([rv] + [fc[(n, h)].rename(n) for n in names], axis=1).loc[c["eval_start"]:c["eval_end"]]
            df = df.dropna()
            df = df[(df[names] > 0).all(axis=1) & (df.iloc[:, 0] > 0)]
            L = {n: stats.qlike(df.iloc[:, 0].to_numpy(), df[n].to_numpy()) for n in names}
            for n in names:
                out["losses"].append({"panel": kind, "h": h, "model": n, "qlike": float(L[n].mean()),
                                      "mse_log": float(np.mean((np.log(df.iloc[:, 0]) - np.log(df[n])) ** 2)),
                                      "n": int(len(df)), "start": str(df.index[0].date()), "end": str(df.index[-1].date())})
            hmm_names = [n for n in names if n.startswith("HMM")]
            for hn in hmm_names:
                for b in [n for n in names if not n.startswith("HMM")]:
                    t = stats.diebold_mariano(L[hn], L[b], h=max(h, 21), alternative="two-sided")
                    t["hac_lags"] = t.pop("h")
                    out["tests"].append({**t, "panel": kind, "h": h, "model": hn, "benchmark": b,
                                         "hmm_better": bool(t["mean_diff"] < 0)})
                # encompassing: log RV = a + b log HAR + c log HMM
                y = np.log(df.iloc[:, 0].to_numpy())
                Xr = np.column_stack([np.ones(len(df)), np.log(df["HAR"]), np.log(df[hn])])
                beta, *_ = np.linalg.lstsq(Xr, y, rcond=None)
                e = y - Xr @ beta
                # HAC covariance (Newey-West, 21 lags) of the OLS coefficients
                XtXi = np.linalg.inv(Xr.T @ Xr)
                u = Xr * e[:, None]
                S = u.T @ u
                L_ = max(h, 21)
                for l in range(1, L_ + 1):
                    G = u[l:].T @ u[:-l]
                    S += (1 - l / (L_ + 1)) * (G + G.T)
                V = XtXi @ S @ XtXi
                out["encompassing"].append({"panel": kind, "h": h, "model": hn, "b_har": float(beta[1]),
                                            "c_hmm": float(beta[2]), "t_c": float(beta[2] / np.sqrt(V[2, 2])),
                                            "n": int(len(df))})
            ctx.log(f"E2 {kind} h={h} done")
    # primary family: HMM-CORE4 vs EWMA at h = 5 and 21 (one-sided, Holm)
    primary_models = [f"HMM-EQ1-G{ctx.selected.get('EQ1', 2)}", f"HMM-CORE4-G{ctx.selected.get('CORE4', 2)}"]
    out["primary_models"] = primary_models
    prim = [t for t in out["tests"] if t["panel"] == "daily" and t["model"] in primary_models
            and t["benchmark"] == "EWMA" and t["h"] in (5, 21)]
    from scipy import stats as sst
    one_sided = [float(sst.t.cdf(t["dm"], df=t["n"] - 1)) for t in prim]     # H1: HMM loss lower than EWMA's
    adj = stats.holm(one_sided) if one_sided else []
    out["primary"] = [{"model": t["model"], "h": t["h"], "dm": t["dm"], "p_one_sided": p, "p_holm": float(a),
                       "mean_qlike_diff": t["mean_diff"]} for t, p, a in zip(prim, one_sided, adj)]
    pd.DataFrame(out["losses"]).to_csv(ctx.out / "E2_losses.csv", index=False)
    ctx.save("E2_volatility", out)
    return out


# --------------------------------------------------------------------------------------------- E3 portfolios

def _portfolio_block(ctx, kind, run, rets, equity, bond, w_eq, cut, label, static_eq: float | None = None):
    c = ctx.cfg[kind]
    base = portfolio.baseline_targets(rets, equity, bond, w_eq=w_eq)
    if static_eq is not None:                  # equity/cash block: STATIC = fixed equity share, rest cash
        st = base["STATIC"].copy()
        st[:] = 0.0
        st[equity], st["CASH"] = static_eq, 1.0 - static_eq
        base["STATIC"] = st
    reg = portfolio.regime_targets(run, rets, equity, bond, w_eq=w_eq, cut=cut)
    targets = {**base, **reg}
    ev = rets.loc[c["eval_start"]:c["eval_end"]].index
    res = {"summary": {}, "returns": {}}
    for cname, cbps in COSTS.items():
        for name, tg in targets.items():
            tgt = tg.reindex(rets.index)
            tgt.loc[tgt.index < pd.Timestamp(c["eval_start"])] = np.nan     # start investing at eval start
            bt = portfolio.backtest(tgt.loc[ev[0]:], rets.loc[ev[0]:], cost_bps=cbps, band=BAND, lag=1)
            bt = bt.loc[ev]
            res["summary"][f"{name}|{cname}"] = portfolio.summarize(bt, rets["CASH"])
            if cname == "base":
                res["returns"][name] = bt["net"]
                res.setdefault("weights", {})[name] = bt[[col for col in bt.columns if col.startswith("w_")]]
            else:
                res["returns"][f"{name}|high"] = bt["net"]
    return res


def e3_portfolio(ctx: Ctx, n_boot: int = 2000) -> dict:
    out = {**ctx.header("E3", {"costs_bps": COSTS, "band": BAND, "implementation_lag_days": 1}), "blocks": {}}
    # daily: SPY / IEF / cash with the CORE4 model
    P = ctx.daily
    rets = pd.DataFrame({"SPY": np.expm1(P["SPY_ret"] / 100.0), "IEF": np.expm1(P["IEF_ret"] / 100.0),
                         "CASH": P["cash_ret"] / 100.0}).dropna()
    blocks = {}
    for fs in ("CORE4", "EQ1"):
        for K, _ in ctx.ks(fs)[:2]:                     # K* and the BIC choice
            run = ctx.wf(f"{fs}-G{K}", assets=True)
            blocks[f"daily-{fs}-G{K}"] = _portfolio_block(ctx, "daily", run, rets, "SPY", "IEF", 0.6, 0.4, fs)
            ctx.log(f"E3 daily {fs}-G{K} done")
    # long history: market / cash with FF1
    F = ctx.french
    frets = pd.DataFrame({"MKT": F["FF_MKT"] / 100.0, "CASH": F["FF_RF"] / 100.0}).dropna()
    Kf = ctx.selected.get("FF1", 2)
    run = ctx.wf(f"FF1-G{Kf}", assets=True)
    blocks[f"french-FF1-G{Kf}"] = _portfolio_block(ctx, "french", run, frets, "MKT", None, 1.0, 0.6, "FF1",
                                                    static_eq=0.6)
    ctx.log("E3 french done")
    rng = np.random.default_rng(20261127)
    tests = []
    for bname, b in blocks.items():
        out["blocks"][bname] = {"summary": b["summary"]}
        R = b["returns"]
        cash = (rets if bname.startswith("daily") else frets)["CASH"]
        regime = [n for n in R if n.startswith("R-") and "|" not in n]
        for rn in regime:
            for bench in ("STATIC", "VOLTGT", "BH", "MOM"):
                ra, rb = R[rn], R[bench]
                cs = cash.reindex(ra.index).fillna(0.0).to_numpy()
                t = stats.sharpe_diff_bootstrap(ra.to_numpy() - cs, rb.to_numpy() - cs, n_boot=n_boot, rng=rng)
                tests.append({"block": bname, "strategy": rn, "benchmark": bench, **t})
        # weekly-sampled wealth paths for the terminal (derived performance, not prices)
        W = pd.DataFrame({n: (1 + r).cumprod() for n, r in R.items() if "|" not in n})
        out["blocks"][bname]["wealth_weekly"] = {"dates": [str(d.date()) for d in W.resample("W-FRI").last().index],
                                                 **{n: W[n].resample("W-FRI").last().round(5).tolist() for n in W}}
        b["returns_df"] = pd.DataFrame(R)
        pd.DataFrame(R).to_parquet(ctx.out / f"E3_returns_{bname}.parquet")
    # primary family (pre-registered): daily-CORE4 regime strategies vs STATIC; secondary: everything else
    primary_block = f"daily-CORE4-G{ctx.selected.get('CORE4', 2)}"
    out["primary_block"] = primary_block
    prim = [t for t in tests if t["block"] == primary_block and t["benchmark"] == "STATIC"]
    for t, a in zip(prim, stats.holm([t["p"] for t in prim])):
        t["p_holm_primary"] = float(a)
    out["tests"] = tests
    ctx.save("E3_portfolio", out)
    return out


# --------------------------------------------------------------------------------------------- E4 stability

def e4_stability(ctx: Ctx) -> dict:
    out = {**ctx.header("E4"), "windows": {}, "ari": {}}
    jobs = [("EQ1", "daily", 10, 1), ("EQ1", "daily", 5, 1), ("CORE4", "daily", 10, 1), ("CORE4", "daily", 5, 1),
            ("FF1", "french", 10, 5)]
    for fs, kind, wy, step in jobs:
        c = ctx.cfg[kind]
        X = feature_matrix(ctx.panel(kind), fs, end=c["eval_end"])
        K = ctx.selected.get(fs, 2)
        ws = stability.window_fits(X, fs, wy, step, Ks=range(1, 7), main_K=K)
        spec = get_spec(f"{fs}-G{K}")
        full = spec.make(n_init=4, seed=0).fit(X.dropna().to_numpy(float))
        ref = pd.Series(full.decode(X.dropna().to_numpy(float))[0], index=X.dropna().index)
        ari = stability.overlap_ari(ws, ref)
        key = f"{fs}-{wy}y"
        out["windows"][key] = [{k: v for k, v in w.items() if k != "path"} for w in ws]
        out["ari"][key] = ari
        ctx.log(f"E4 {key}: {len(ws)} windows")
    ctx.save("E4_stability", out)
    return out


# --------------------------------------------------------------------------------------------- E5 crisis timing

def e5_crisis(ctx: Ctx) -> dict:
    out = {**ctx.header("E5"), "episodes": {}, "timing": {}, "auc": {}}
    jobs = [("daily", "CORE4", ctx.selected.get("CORE4", 2)), ("daily", "EQ1", ctx.selected.get("EQ1", 2)),
            ("daily", "CORE4", ctx.robust.get("CORE4", 2)), ("french", "FF1", ctx.selected.get("FF1", 2))]
    seen = set()
    for kind, fs, K in jobs:
        if (fs, K) in seen:
            continue
        seen.add((fs, K))
        c = ctx.cfg[kind]
        P = ctx.panel(kind)
        r = (P["SPY_ret"] if kind == "daily" else np.log1p(P["FF_MKT"] / 100.0) * 100.0).loc[:c["eval_end"]].dropna()
        idx = np.exp(r.cumsum() / 100.0)
        run = ctx.wf(f"{fs}-G{K}")
        stress = run.frame["stress_filt"].reindex(idx.index)
        # hindsight contrast: one fit on everything up to the end of the window, smoothed probabilities
        spec = get_spec(f"{fs}-G{K}")
        X = feature_matrix(P, fs, end=c["eval_end"]).dropna()
        m = spec.make(n_init=4, seed=0).fit(X.to_numpy(float))
        mask = spec.stress_mask(m)
        smooth = pd.Series(m.predict_proba(X.to_numpy(float), "smoothed")[:, mask].sum(axis=1), index=X.index)
        rv21 = np.sqrt(252.0 / 21.0 * (r ** 2).rolling(21).sum())
        ma200 = idx.rolling(200).mean()
        signals = {"hmm_filtered_realtime": stress >= 0.5, "hmm_smoothed_hindsight": smooth.reindex(idx.index) >= 0.5,
                   "rv21_ge_25pct": rv21 >= 25.0, "below_200d_ma": idx < ma200}
        scores = {"hmm_filtered_realtime": stress, "rv21": rv21, "ma200_gap": -(idx / ma200 - 1.0)}
        if kind == "daily":
            vix = P["VIX"].reindex(idx.index)
            signals["vix_ge_30"] = vix >= 30.0
            scores["vix"] = vix
        lo = pd.Timestamp(c["eval_start"]) - pd.Timedelta(days=365)
        eps = [e for e in crisis.drawdown_episodes(idx.loc[lo:]) if e["trough"] >= pd.Timestamp(c["eval_start"])]
        # positions in the full index for timing
        full_eps = []
        pos = pd.Series(np.arange(len(idx)), index=idx.index)
        for e in eps:
            e2 = dict(e)
            e2["peak_pos"], e2["b10_pos"], e2["trough_pos"] = (int(pos[e["peak"]]), int(pos[e["breach_10"]]),
                                                               int(pos[e["trough"]]))
            full_eps.append(e2)
        key = f"{kind}-{fs}-G{K}"
        out["episodes"][key] = [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in e.items()
                                 if not k.endswith("_pos")} for e in full_eps]
        out["timing"][key] = crisis.signal_timing(full_eps, signals, idx.index)
        y = crisis.forward_drawdown_label(idx).loc[c["eval_start"]:c["eval_end"]]
        out["auc"][key] = {n: crisis.auc_block_bootstrap(s.reindex(y.index), y, rng=1) for n, s in scores.items()}
        out.setdefault("auc_vs_rv21", {})[key] = crisis.auc_diff_block_bootstrap(
            scores["hmm_filtered_realtime"].reindex(y.index), scores["rv21"].reindex(y.index), y, rng=2)
        out.setdefault("anticipation", {})[key] = [crisis.anticipation_count(out["timing"][key], s) for s in signals]
        ctx.log(f"E5 {key}: {len(full_eps)} episodes")
    ctx.save("E5_crisis", out)
    return out


EXPERIMENTS = {"E0": e0_model_selection, "E1": e1_persistence, "E2": e2_volatility, "E3": e3_portfolio,
               "E4": e4_stability, "E5": e5_crisis}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=list(PHASES), required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    ctx = Ctx(a.phase, log=log)
    for name, fn in EXPERIMENTS.items():
        if a.only and name not in a.only:
            continue
        log(f"=== {name} ({a.phase}) ===")
        fn(ctx)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
