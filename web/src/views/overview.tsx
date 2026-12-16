import React from "react";
import { Bundle, INPUT_NAMES, REPO, argmax, currentView, daysRel, fmt, fmtPct, labVol, mainSpec, milli, specLabel, useCtx } from "../data";
import { Card, Pill, Plot, ProbBars, Select, Table, useTheme } from "../components/ui";
import { Layout, Theme, Trace, bandColour, baseLayout } from "../theme";

type Verdict = [string, boolean | null, string];

function verdicts(B: Bundle): Verdict[] {
  const out: Verdict[] = [];
  if (B.E1) {
    const prim = B.E1.tests.filter((r) => r.primary);
    const ok = prim.length > 0 && prim.every((r) => (r.p_holm ?? r.p_one_sided) < 0.05);
    const mix = prim.filter((r) => r.benchmark === "iid_mixture");
    out.push(["Do regimes persist?", ok, `${ok ? "Yes" : "Not in every test"}: out of sample, the HMM's daily predictive log-likelihood beats a mixture without dynamics by ${mix.map((r) => `${fmt(r.mean_ll_gain_per_day, 3)} (${r.feature_set})`).join(", ")} nats a day.`]);
  }
  if (B.E2 && B.E2.primary) {
    const P = B.E2.primary;
    const good = P.filter((r) => r.p_holm < 0.05);
    out.push(["Do regime probabilities predict volatility?", good.length > 0, `${good.length ? `Better than EWMA in ${good.length} of 4 primary tests` : "Not better than a simple EWMA forecast"} (QLIKE differences ${P.map((r) => `${r.model.replace("HMM-", "")} h=${r.h}: ${fmt(r.mean_qlike_diff, 3)}`).join("; ")}; negative = HMM better).`]);
  }
  const E3t = B.E3_tests;
  if (E3t) {
    const prim = E3t.filter((r) => r.p_holm_primary !== null && r.p_holm_primary !== undefined);
    const sig = prim.filter((r) => (r.p_holm_primary as number) < 0.05 && r.diff > 0);
    out.push(["Do regime-aware allocations improve risk-adjusted returns?", sig.length > 0, `${sig.length ? `Yes for ${sig.map((r) => r.strategy).join(", ")}` : "No significant improvement over static 60/40"} (net Sharpe differences ${prim.map((r) => `${r.strategy} ${r.diff >= 0 ? "+" : ""}${fmt(r.diff, 2)}`).join(", ")}).`]);
  }
  if (B.E4) {
    const keys = Object.keys(B.E4.ari);
    const k = keys.find((x) => x.startsWith("CORE4-10y")) ?? keys[0];
    const a = (B.E4.ari[k] ?? []).filter((r) => r.b !== "full-sample").map((r) => r.ari);
    const m = a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN;
    out.push(["Are regimes stable across estimation windows?", null, `Partly. Mean adjusted Rand index between consecutive 10-year windows (${k.split("-")[0]}): ${fmt(m, 2)} (1 = identical classification); the BIC-preferred number of states changes from window to window.`]);
  }
  if (B.E5 && B.E5.anticipation) {
    const keys = Object.keys(B.E5.anticipation);
    const key = keys.find((x) => x.startsWith("daily-CORE4")) ?? keys[0];
    const a = (B.E5.anticipation[key] ?? []).find((r) => r.signal === "hmm_filtered_realtime");
    const auc = B.E5.auc_vs_rv21 ? B.E5.auc_vs_rv21[key] : undefined;
    if (a) out.push(["Does the model see crises before they happen?", a.anticipated > a.episodes / 2, `Real-time signal switched on by the market peak in ${a.anticipated} of ${a.episodes} drawdowns of 15%+ (median ${daysRel(a.median_days_vs_peak, "peak")}). As a predictor of a 10% fall within 63 days it is no better than 21-day realised volatility${auc ? ` (AUC difference ${fmt(auc.auc_diff, 2)})` : ""}.`]);
  }
  return out;
}

export function episodeShapes(B: Bundle, t: Theme, key: string): Layout[] {
  const eps = (B.E5 && B.E5.episodes[key]) ?? [];
  return eps.map((e) => ({ type: "rect", xref: "x", yref: "paper", x0: e.peak, x1: e.trough, y0: 0, y1: 1, fillcolor: t.muted,
    opacity: 0.12, line: { width: 0 }, layer: "below" }));
}

function Hero({ sid }: { sid: string }) {
  const { B, L } = useCtx();
  const t = useTheme();
  const v = currentView(B, L, sid);
  const best = argmax(v.probs);
  const stressAt = (p: number[]): number => p.reduce((s, x, k) => s + (v.mask[k] ? x : 0), 0);
  return (
    <div>
      <div className="grid g3">
        <div className="tile"><div className="lab">Stress probability</div><div className="hero">{fmtPct(v.stress, 0)}</div></div>
        <div className="tile"><div className="lab">Most likely regime</div><div className="val">{v.labels[best]}</div>
          <div className="note">{fmt(v.vol[best], 0)}% vol · {fmtPct(v.probs[best], 0)}</div></div>
        <div className="tile"><div className="lab">Expected stay</div><div className="val">{fmt(v.dur[best], 0)} days</div>
          <div className="note">1 / (1 - p<sub>kk</sub>)</div></div>
      </div>
      <ProbBars style={{ marginTop: 10 }} items={v.probs.map((p, k) => ({
        p, colour: bandColour(t, v.vol[k]),
        label: <>{v.labels[k]}{/% vol/.test(v.labels[k]) ? null : <> <span className="note">({fmt(v.vol[k], 0)}% vol)</span></>}</>,
      }))} />
      <p className="note">
        {v.live && v.fit ? `Live reading: parameters estimated on ${v.fit.date} from data to ${v.fit.train_end}. ` : "Fit on all data to the last close. "}
        Forecast stress probability: {["1", "5", "21", "63"].map((h) => `${h}d ${fmtPct(stressAt(v.fc[h] ?? []), 0)}`).join(" · ")}.{" "}
        {v.missing.length ? `Not yet published at this close (marginalised out): ${v.missing.map((c) => INPUT_NAMES[c] ?? c).join(", ")}; the next run recomputes this close with them. ` : ""}
        Labels are assigned after estimation from each regime's measured behaviour (rule table in the report).
      </p>
    </div>
  );
}

export function Overview() {
  const { B, L } = useCtx();
  const specs = Object.keys(B.current ?? {});
  const main = mainSpec(B);
  const [sid, setSid] = React.useState(main);
  const views = Object.fromEntries(specs.map((s) => [s, currentView(B, L, s)]));
  const st0 = specs.map((s) => views[s].stress);
  const split = st0.some((x) => x >= 0.5) && st0.some((x) => x < 0.5);
  const spread = st0.length ? Math.max(...st0) - Math.min(...st0) : 0;
  const regEnd = B.meta.as_of ?? "";
  const head = L ? ["Model", `Stress, live (${L.as_of})`, "Most likely regime (live)", `Stress, real-time (${regEnd})`, `Stress, full-sample (${regEnd})`]
    : ["Model", "Stress probability (full-sample)", "Most likely regime", "Stress probability (real-time)"];
  const rows = specs.map((s) => {
    const st = (B.current ?? {})[s], v = views[s], k = argmax(v.probs);
    const cells: React.ReactNode[] = [specLabel(B, s), fmtPct(v.stress, 0), `${labVol(v.labels[k], v.vol[k])} · ${fmtPct(v.probs[k], 0)}`,
      st.realtime_last ? fmtPct(st.realtime_last.stress, 0) : "-"];
    if (L) cells.push(fmtPct(st.stress_probability_today, 0));
    return cells;
  });
  const rt = B.realtime ? B.realtime[main] : undefined;
  const lh = L && L.history ? L.history.specs[main] : undefined;
  return (
    <>
      <div className="grid g2">
        <Card title={`Regime probabilities at the close of ${views[sid] ? views[sid].as_of : ""}`}>
          <div className="controls"><Select label="Model" value={sid} onChange={setSid} options={specs.map((s): [string, string] => [s, specLabel(B, s)])} /></div>
          <Hero sid={sid} />
        </Card>
        <Card title="What the pre-registered tests found (test period)">
          <div>{verdicts(B).map(([q, ok, txt]) => (
            <p key={q}><Pill ok={ok} text={ok === null ? "descriptive" : ok ? "supported" : "not supported"} /> <span className="verdict">{q}</span><br /><span className="note">{txt}</span></p>
          ))}</div>
          <p className="note">Test periods: 2013 to {regEnd} for SPY-based models, 1995-2026 for the 1926+ market series. Hypotheses and rules were pushed to GitHub before these numbers existed. Readings after {regEnd} are live and take no part in the tests.</p>
        </Card>
      </div>
      <Card top title={`Today across models: ${split ? "they disagree" : spread > 0.25 ? "they differ in degree" : "they agree"}`}>
        <Table head={head} rows={rows} numeric={L ? [1, 3, 4] : [1, 3]} />
        <p className="note">{L ? "Live: the walk-forward continued after the registered test, one close at a time (model re-estimated on the first trading day of each month on earlier data; inputs not yet published at a close are marginalised out). " : ""}{regEnd}: the last day of the registered test, from the walk-forward model in force that day (real-time) and from a fit on all data to that day (full-sample).</p>
      </Card>
      <Card top title="Real-time stress probability since 2013 (walk-forward, no look-ahead)">
        {rt ? <Plot deps={[main, L ? L.as_of : ""]} traces={(t) => {
          const tr: Trace[] = [{ x: rt.dates, y: milli(rt.stress), type: "scatter", mode: "lines", name: "registered test", line: { color: t.s[0], width: 1.5 }, hovertemplate: "%{x}: %{y:.0%}<extra></extra>" }];
          if (L && L.history && lh) {
            const xs: string[] = [], ys: number[] = [];
            L.history.dates.forEach((d, i) => { const s = lh.stress[i]; if (s !== null && s !== undefined) { xs.push(d); ys.push(s / 1000); } });
            tr.push({ x: [rt.dates[rt.dates.length - 1], ...xs], y: [rt.stress[rt.stress.length - 1] / 1000, ...ys], type: "scatter", mode: "lines+markers", name: "live", marker: { size: 4 }, line: { color: t.s[1], width: 1.8 }, hovertemplate: "%{x}: %{y:.0%} (live)<extra></extra>" });
          }
          return tr;
        }} layout={(t) => {
          const shapes = episodeShapes(B, t, `daily-${main}`);
          if (lh) shapes.push({ type: "line", xref: "x", yref: "paper", x0: regEnd, x1: regEnd, y0: 0, y1: 1, line: { color: t.muted, width: 1, dash: "dot" } });
          return baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" }, showlegend: !!lh, shapes });
        }} /> : null}
        <p className="note">Probability mass on regimes with annualised equity volatility of 25% or more, computed each day with parameters re-estimated monthly on past data only. Shaded: drawdowns of 15% or more (peak to trough).
          {L ? <> After the dotted line ({regEnd}): live readings, recorded daily in <a href={`${REPO}/blob/main/results/live/ledger.csv`}>the ledger</a>.</> : null}</p>
      </Card>
    </>
  );
}
