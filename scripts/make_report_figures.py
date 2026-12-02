"""Figures for reports/REPORT.md from results/final (derived results only).

    python scripts/make_report_figures.py      # writes reports/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from regime_oracle.research.run import Ctx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIN = ROOT / "results" / "final"
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#2f2e2a", "#6b6963", "#e1e0d9"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "text.parse_math": False, "legend.frameon": False})


def load(name):
    with open(FIN / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def episodes(ax, key, e5):
    for e in e5["episodes"].get(key, []):
        ax.axvspan(pd.Timestamp(e["peak"]), pd.Timestamp(e["trough"]), color=MUTED, alpha=0.12, lw=0)


def fig_selection():
    e0 = pd.DataFrame(load("E0_model_selection")["table"])
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for j, fs in enumerate(["EQ1", "CORE4", "FF1"]):
        d = e0[e0.feature_set == fs]
        ax = axes[0, j]
        ax.plot(d.K, d.oos_wf_ll_per_day, "o-", color=S[0], label="walk-forward (monthly/quarterly refits)")
        ax.plot(d.K, d.oos_fixed_ll_per_day, "s-", color=S[1], label="fixed parameters")
        ax.set(title=f"{fs}: out-of-sample log-likelihood per day", xlabel="states K", xticks=range(1, 11))
        if j == 0:
            ax.legend(fontsize=7)
        ax = axes[1, j]
        ax.plot(d.K, d.bic, "o-", color=S[0], label="BIC")
        ax.plot(d.K, d.aic, "s-", color=S[1], label="AIC")
        ax.set(title=f"{fs}: information criteria (training fit)", xlabel="states K", xticks=range(1, 11))
        if j == 0:
            ax.legend(fontsize=7)
    save(fig, "model_selection.png")


def fig_realtime(ctx):
    e5 = load("E5_crisis")
    ks = load("ADV_ksweep")["specs"]["CORE4"]
    K = ctx.selected["CORE4"]
    run = ctx.wf(f"CORE4-G{K}")
    f = ks["fits"][str(K)]
    mask = np.asarray(f["stress_mask"])
    sm = np.asarray(f["smoothed_weekly_milli"]) / 1000.0
    dates = pd.to_datetime(ks["dates_weekly"])
    hs = pd.Series(sm[:, mask].sum(axis=1), index=dates).loc["2013":]
    rt = run.frame["stress_filt"]
    rtw = rt.resample("W-FRI").mean()
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(rt.index, rt.values, color=S[0], lw=0.6, alpha=0.8, label="daily")
    ax[0].plot(rtw.index, rtw.values, color=INK, lw=1.0, label="weekly mean")
    episodes(ax[0], f"daily-CORE4-G{K}", e5)
    ax[0].set(title=f"Real time: stress probability of CORE4-G{K}, re-estimated monthly on past data only", ylim=(-0.02, 1.02))
    ax[0].legend(loc="upper left", fontsize=7)
    ax[1].plot(hs.index, hs.values, color=S[1], lw=1.0)
    episodes(ax[1], f"daily-CORE4-G{K}", e5)
    ax[1].set(title="Hindsight: smoothed stress probability from one fit on 1993-2026 (uses the future)", ylim=(-0.02, 1.02))
    save(fig, "realtime_vs_hindsight.png")


def fig_vol():
    L = pd.DataFrame(load("E2_volatility")["losses"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    for ax, h in zip(axes, [1, 5, 21]):
        d = L[(L.panel == "daily") & (L.h == h)].sort_values("qlike")
        cols = [S[0] if m.startswith("HMM") else "#b9b7ae" for m in d.model]
        ax.barh(d.model, d.qlike, color=cols, height=0.7)
        ax.invert_yaxis()
        ax.set(title=f"h = {h} day{'s' if h > 1 else ''}: mean QLIKE (lower is better)")
        ax.grid(axis="y", visible=False)
    save(fig, "vol_forecast_qlike.png")


def fig_portfolio():
    e3 = load("E3_portfolio")
    b = e3["primary_block"]
    w = e3["blocks"][b]["wealth_weekly"]
    dates = pd.to_datetime(w["dates"])
    order = ["BH", "STATIC", "VOLTGT", "MOM", "R-RISK", "R-VOLTGT", "R-MV"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for i, s in enumerate(order):
        y = np.asarray(w[s], float)
        ax[0].plot(dates, y, color=S[i], lw=1.8 if s.startswith("R-") else 1.1, label=s)
        dd = y / np.maximum.accumulate(y) - 1
        ax[1].plot(dates, dd, color=S[i], lw=1.4 if s.startswith("R-") else 0.9, label=s)
    ax[0].set(yscale="log", title=f"Growth of 1, net of 5 bp costs ({b})")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].set(title="Drawdown")
    save(fig, "portfolio.png")


def fig_crisis():
    e5 = load("E5_crisis")
    key = [k for k in e5["timing"] if k.startswith("daily-CORE4")][0]
    rows = pd.DataFrame(e5["timing"][key])
    sigs = list(dict.fromkeys(rows.signal))
    eps = list(dict.fromkeys(rows.peak))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, s in enumerate(sigs):
        d = rows[rows.signal == s]
        y = [eps.index(p) + (i - len(sigs) / 2) * 0.12 for p in d.peak]
        x = [v if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan for v in d.days_vs_peak]
        ax.scatter(x, y, color=S[i], s=30, label=s.replace("_", " "), zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(yticks=range(len(eps)), yticklabels=[f"peak {p}" for p in eps], xlabel="first day the signal is on, trading days relative to the market peak",
           title="When did each signal switch on? (test period; left of 0 = before the peak)")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    save(fig, "crisis_timing.png")


def fig_stability():
    e4 = load("E4_stability")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, k in enumerate(["EQ1-10y", "CORE4-10y", "FF1-10y"]):
        W = e4["windows"][k]
        x = [int(w["end"][:4]) for w in W]
        ax[0].plot(x, [w["k_bic"] for w in W], "o-", color=S[i], label=k, lw=1)
        A = [a for a in e4["ari"][k] if a["b"] != "full-sample"]
        ax[1].plot([int(a["b"].split("..")[1][:4]) for a in A], [a["ari"] for a in A], "o-", color=S[i], label=k, lw=1)
    ax[0].set(title="States chosen by BIC in each 10-year window", xlabel="window end", ylabel="K")
    ax[1].set(title="Agreement with the previous window (adjusted Rand index)", xlabel="window end", ylim=(-0.1, 1))
    ax[0].legend(fontsize=7)
    save(fig, "stability.png")


def fig_today():
    cur = load("ADV_current")["states"]
    fig, axes = plt.subplots(1, len(cur), figsize=(11, 3.2), sharey=False)
    bands = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    band = lambda v: 0 if v < 13 else 1 if v < 25 else 2 if v < 40 else 3  # noqa: E731
    for ax, (sid, st) in zip(axes, cur.items()):
        p = st["probabilities_today"]
        vols = st["equity_vol_ann_pct"]
        ax.barh([f"S{k} {v:.0f}%" for k, v in enumerate(vols)], p, color=[bands[band(v)] for v in vols])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), title=f"{sid}: stress {st['stress_probability_today']:.0%}")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Regime probabilities at the close of {next(iter(cur.values()))['as_of']} (label: state and its annualised volatility)", fontsize=9)
    save(fig, "today.png")


def fig_change():
    c = load("ADV_change")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    d = pd.to_datetime(c["rolling"]["dates"])
    P = np.asarray(c["rolling"]["persistence"])
    for k in range(P.shape[1]):
        ax[0].plot(d, P[:, k], color=S[k], lw=1.2, label=f"S{k}")
    ax[0].set(title=f"Stay probabilities, trailing 5-year windows ({c['spec']})")
    ax[0].legend(fontsize=7)
    ax[1].plot(pd.to_datetime(c["scan"]["dates"]), c["scan"]["lr"], "o-", color=S[0], lw=1)
    q = c["scan"].get("boot_sup_quantiles") or {}
    if "0.95" in q:
        ax[1].axhline(q["0.95"], color=MUTED, lw=0.8)
    ax[1].set(title="LR statistic for a break in the transition matrix")
    save(fig, "change_detection.png")


if __name__ == "__main__":
    ctx = Ctx("final", log=lambda m: None)
    fig_selection()
    fig_realtime(ctx)
    fig_vol()
    fig_portfolio()
    fig_crisis()
    fig_stability()
    fig_today()
    fig_change()
