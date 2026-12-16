import React from "react";
import { AssetStats, CurrentState, KFit, fmt, fmtPct, usePart, useCtx } from "../data";
import { Card, Loading, Plot, Range, Select, Swatch, Table, useTheme } from "../components/ui";
import { BANDS, Trace, bandColour, bandOf, baseLayout, divScale, seqScale } from "../theme";
import { durationPmf } from "../engine/hmm";

/** K state arrays (thousandths) -> 4 volatility-band arrays (probabilities). */
function bandsFromStates(P: number[][], vol: number[]): number[][] {
  const n = P[0].length, out = BANDS.map(() => new Array<number>(n).fill(0));
  P.forEach((arr, k) => { const b = Math.max(0, bandOf(vol[k])); for (let i = 0; i < n; i++) out[b][i] += arr[i] / 1000; });
  return out;
}

function Durations({ f, k }: { f: KFit; k: number }) {
  const d = (f.sojourns[String(k)] ?? []).filter((x) => x > 0);
  const p = f.transmat[k][k], dmax = Math.max(10, Math.min(120, Math.ceil(d.length ? Math.max(...d) : 40)));
  const counts = new Array<number>(dmax).fill(0);
  d.forEach((x) => { if (x <= dmax) counts[x - 1]++; });
  const n = d.length || 1;
  const xs = Array.from({ length: dmax }, (_, i) => i + 1);
  return <Plot className="chart short" deps={[f, k]} traces={(t) => [
    { x: xs, y: counts.map((c) => c / n), type: "bar", name: `observed spells (${d.length})`, marker: { color: t.s[0] }, hovertemplate: "%{x} days: %{y:.1%}<extra></extra>" },
    { x: xs, y: durationPmf(p, dmax), type: "scatter", mode: "lines", name: "geometric", line: { color: t.s[1], width: 2 }, hovertemplate: "%{y:.1%}<extra></extra>" }]}
    layout={(t) => baseLayout(t, { xaxis: { title: { text: "spell length, trading days" } }, yaxis: { tickformat: ".0%" }, bargap: 0.15, hovermode: "closest" })} />;
}

type Measure = "mean_ann_pct" | "vol_ann_pct" | "sharpe_like";

function Assets({ sid, st }: { sid: string; st: CurrentState }) {
  const [w, setW] = React.useState("smoothed");
  const [meas, setMeas] = React.useState<Measure>("mean_ann_pct");
  const [cs, setCs] = React.useState("0");
  const perf = w === "smoothed" ? st.asset_performance_smoothed : st.asset_performance_realtime_next_day;
  const states = Object.keys(perf), assets = Object.keys(perf[states[0]] ?? {});
  const z = assets.map((a) => states.map((k) => { const s: AssetStats | undefined = perf[k][a]; return s ? s[meas] : null; }));
  const flat = z.reduce((acc: number[], r) => acc.concat(r.filter((v): v is number => v !== null)), []);
  const m = flat.length ? Math.max(...flat.map(Math.abs)) : 1;
  const div = meas !== "vol_ann_pct";
  const C = st.correlations_smoothed[cs] as number[][] | undefined;
  const names = (st.correlations_smoothed.assets ?? []) as string[];
  return (
    <div className="grid g2" style={{ marginTop: 14 }}>
      <Card title={`Asset performance by regime (${sid})`}>
        <div className="controls">
          <Select label="Weights" value={w} onChange={setW} options={[["smoothed", "smoothed (description)"], ["realtime", "real-time filter, next-day returns"]]} />
          <Select label="Measure" value={meas} onChange={(v) => setMeas(v as Measure)} options={[["mean_ann_pct", "mean, % a year"], ["vol_ann_pct", "volatility, % a year"], ["sharpe_like", "mean / volatility"]]} />
        </div>
        <Plot className="chart tall" deps={[sid, w, meas]} traces={(t) => [{ z, x: states.map((k) => `S${k}`), y: assets, type: "heatmap", zmin: div ? -m : 0, zmax: m,
          colorscale: div ? divScale(t) : seqScale(t), texttemplate: "%{z:.1f}", textfont: { size: 9 }, hovertemplate: "%{y} in %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 10 } }]}
          layout={(t) => baseLayout(t, { yaxis: { autorange: "reversed" }, hovermode: "closest", margin: { l: 50, r: 10, t: 10, b: 30 } })} />
      </Card>
      <Card title="Correlations within a regime">
        <div className="controls"><Select label="State" value={cs} onChange={setCs} options={st.labels.map((l, k): [string, string] => [String(k), `S${k} ${l.label}`])} /></div>
        {C && C.length ? <Plot className="chart tall" deps={[sid, cs]} traces={(t) => [{ z: C, x: names, y: names, type: "heatmap", zmin: -1, zmax: 1, colorscale: divScale(t),
          texttemplate: "%{z:.2f}", textfont: { size: 9 }, hovertemplate: "%{y} vs %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 10 } }]}
          layout={(t) => baseLayout(t, { yaxis: { autorange: "reversed" }, hovermode: "closest", margin: { l: 50, r: 10, t: 10, b: 50 } })} /> : null}
      </Card>
    </div>
  );
}

export function Regimes() {
  const { B } = useCtx();
  const ks = usePart("ksweep");
  const t = useTheme();
  const [fs, setFs] = React.useState("CORE4");
  const [K, setK] = React.useState<number>((B.meta.selected && B.meta.selected.CORE4) || 4);
  const [view, setView] = React.useState<"smoothed" | "filtered">("smoothed");
  const [stateSel, setStateSel] = React.useState<number | null>(null);
  const controls = (
    <div className="controls">
      <Select label="Features" value={fs} onChange={setFs} options={[["CORE4", "CORE4 (SPY, VIX, 10y yield, credit spread)"], ["EQ1", "EQ1 (SPY only)"]]} />
      <Range label="States" min={2} max={10} step={1} value={K} onChange={setK} show={` ${K}`} />
      <Select label="View" value={view} onChange={(v) => setView(v as "smoothed" | "filtered")} options={[["smoothed", "smoothed (hindsight, full sample)"], ["filtered", "filtered (full-sample parameters)"]]} />
    </div>
  );
  const blk = ks.data ? ks.data[fs] : undefined;
  const f = blk ? blk.fits[String(K)] : undefined;
  if (!blk || !f) return <>{controls}<Loading error={ks.error} what="the full-sample fits" /></>;
  const k = stateSel !== null && stateSel < f.vol.length ? stateSel : f.vol.length - 1;
  const sh = f.weight.reduce((s, x) => s + x, 0) || 1;
  const names = f.vol.map((v, i) => `S${i} (${v.toFixed(0)}%)`);
  const rows = (B.model_selection && B.model_selection.final ? B.model_selection.final : []).filter((r) => r.feature_set === fs);
  const kx = rows.map((r) => r.K);
  const vline = (col: string) => [{ type: "line", x0: K, x1: K, yref: "paper", y0: 0, y1: 1, line: { color: col, width: 1 } }];
  const sid = `${fs}-G${K}`, st = B.current ? B.current[sid] : undefined;
  return (
    <>
      {controls}
      <Card title={`${fs} with ${K} states: probability by volatility band (${view})`}>
        <Plot className="chart tall" deps={[fs, K, view]} traces={(th) => bandsFromStates(f[view], f.vol).map((y, b): Trace => ({ x: blk.dates, y, type: "scatter", mode: "lines",
          stackgroup: "one", name: BANDS[b].name, line: { width: 0, color: th.bands[b] }, fillcolor: th.bands[b], hovertemplate: "%{y:.0%}" }))}
          layout={(th) => baseLayout(th, { yaxis: { range: [0, 1], tickformat: ".0%" } })} />
        <p className="note">Each state is placed in a band by its annualised equity volatility; shades darken with volatility. Fits on 1993-2026 data; this is a description of history - the real-time view is in Replay and Overview.</p>
      </Card>
      <Card top title="States, sorted by volatility">
        <Table head={["State", "Label (rule-based)", "Vol, % a year", "Mean, % a year", "Stay prob.", "Expected stay, days", "Share of days", "Stress"]} numeric={[2, 3, 4, 5, 6]}
          rows={f.vol.map((v, i) => [<><Swatch colour={bandColour(t, v)} />S{i}</>, <>{f.labels[i]}<br /><span className="note">{f.rules[i]}</span></>,
            fmt(v, 1), fmt(f.mean[i], 1), fmt(f.transmat[i][i], 4), fmt(f.duration[i], 1), fmtPct(f.weight[i] / sh, 1), f.stress_mask[i] ? "yes" : ""])} />
      </Card>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Card title="Transition matrix  P(next state | current state)">
          <Plot deps={[fs, K]} traces={(th) => [{ z: f.transmat, x: names, y: names, type: "heatmap", zmin: 0, zmax: 1, colorscale: seqScale(th),
            texttemplate: "%{z:.3f}", textfont: { size: 10 }, hovertemplate: "from %{y} to %{x}: %{z:.4f}<extra></extra>", showscale: false }]}
            layout={(th) => baseLayout(th, { yaxis: { autorange: "reversed", title: { text: "from" } }, xaxis: { title: { text: "to" }, side: "top" }, hovermode: "closest", margin: { l: 90, r: 10, t: 40, b: 10 } })} />
        </Card>
        <Card title="Time spent in a regime">
          <div className="controls"><Select label="State" value={String(k)} onChange={(v) => setStateSel(Number(v))} options={names.map((n, i): [string, string] => [String(i), `${n} ${f.labels[i]}`])} /></div>
          <Durations f={f} k={k} />
          <p className="note">Bars: lengths of completed spells in the Viterbi path. Line: the geometric law a first-order chain implies, Pr(D = d) = (1 - p) p<sup>d-1</sup>.</p>
        </Card>
      </div>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Card title="Information criteria (training fit, test period 2013+)">
          {rows.length ? <Plot className="chart short" deps={[fs, K]} traces={(th) => [
            { x: kx, y: rows.map((r) => r.bic), name: "BIC", type: "scatter", mode: "lines+markers", line: { color: th.s[0], width: 2 }, marker: { size: 8 } },
            { x: kx, y: rows.map((r) => r.aic), name: "AIC", type: "scatter", mode: "lines+markers", line: { color: th.s[1], width: 2 }, marker: { size: 8 } }]}
            layout={(th) => baseLayout(th, { xaxis: { dtick: 1, title: { text: "states K" } }, shapes: vline(th.axis) })} /> : null}
        </Card>
        <Card title="Out-of-sample predictive log-likelihood per day">
          {rows.length ? <Plot className="chart short" deps={[fs, K]} traces={(th) => [
            { x: kx, y: rows.map((r) => r.oos_wf_ll_per_day), name: "walk-forward", type: "scatter", mode: "lines+markers", line: { color: th.s[0], width: 2 }, marker: { size: 8 } },
            { x: kx, y: rows.map((r) => r.oos_fixed_ll_per_day), name: "fixed parameters", type: "scatter", mode: "lines+markers", line: { color: th.s[1], width: 2 }, marker: { size: 8 } }]}
            layout={(th) => baseLayout(th, { xaxis: { dtick: 1, title: { text: "states K" } }, shapes: vline(th.axis) })} /> : null}
          <p className="note">Higher is better. Walk-forward: re-estimated monthly; fixed: parameters from 1993-2012 held fixed.</p>
        </Card>
      </div>
      {st ? <Assets key={sid} sid={sid} st={st} />
        : <p className="note" style={{ marginTop: 14 }}>Asset performance and correlations by regime are computed for the four pre-registered models ({Object.keys(B.current ?? {}).join(", ")}). Pick one of them to see them.</p>}
    </>
  );
}
