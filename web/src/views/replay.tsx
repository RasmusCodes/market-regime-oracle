import React from "react";
import { fmt, fmtPct, milli, specLabel, usePart, useCtx } from "../data";
import { Card, Plot, ProbBars, Range, Select, Table, useTheme } from "../components/ui";
import { Trace, bandColour, baseLayout } from "../theme";
import { episodeShapes } from "./overview";

/** Index of the first session in each half month: the replay slider moves in half-month steps. */
function halfMonths(dates: string[]): number[] {
  const out: number[] = [];
  let last = "";
  dates.forEach((d, i) => { const wk = d.slice(0, 8) + (Number(d.slice(8)) < 15 ? "a" : "b"); if (wk !== last) { out.push(i); last = wk; } });
  return out;
}

export function Replay() {
  const { B } = useCtx();
  const ks = usePart("ksweep");
  const t = useTheme();
  const ids = Object.keys(B.realtime ?? {});
  const [sid, setSid] = React.useState(ids[0]);
  const rt = (B.realtime ?? {})[sid];
  const steps = React.useMemo(() => halfMonths(rt.dates), [rt]);
  const [pos, setPos] = React.useState(() => Math.floor(steps.length * 0.55));
  const [playing, setPlaying] = React.useState(false);
  const p = Math.min(pos, steps.length - 1);
  React.useEffect(() => { if (playing && p >= steps.length - 1) setPlaying(false); }, [playing, p, steps.length]);
  React.useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => setPos((x) => x + 1), 120);
    return () => clearInterval(id);
  }, [playing]);
  const i = steps[p] ?? rt.dates.length - 1, date = rt.dates[i];
  const [fs, K] = sid.split("-G");
  const kf = ks.data && ks.data[fs] ? ks.data[fs].fits[K] : undefined;
  const kd = ks.data && ks.data[fs] ? ks.data[fs].dates : undefined;
  const hind = React.useMemo(() => (kf && kd ? kd.map((_, j) => kf.smoothed.reduce((s, arr, k) => s + (kf.stress_mask[k] ? arr[j] / 1000 : 0), 0)) : null), [kf, kd]);
  const fit = rt.fits[rt.fit_id[i]];
  const probs = rt.probs.map((a) => a[i] / 1000);
  const play = (): void => {
    if (playing) { setPlaying(false); return; }
    if (p >= steps.length - 1) setPos(0);
    setPlaying(true);
  };
  return (
    <>
      <div className="controls">
        <Select label="Model" value={sid} onChange={(v) => { setSid(v); setPlaying(false); }} options={ids.map((s): [string, string] => [s, specLabel(B, s)])} />
        <Range label="Date" wide min={0} max={steps.length - 1} step={1} value={p} onChange={setPos} show={` ${date}`} />
        <button className="btn primary" onClick={play}>{playing ? "Pause" : "Play"}</button>
      </div>
      <Card title="What the model knew then vs what it says with hindsight">
        <Plot className="chart tall" deps={[sid, i, hind]} traces={(th) => {
          const tr: Trace[] = [{ x: rt.dates.slice(0, i + 1), y: milli(rt.stress.slice(0, i + 1)), name: "real-time (filtered, walk-forward)", type: "scatter", mode: "lines", line: { color: th.s[0], width: 1.6 }, hovertemplate: "%{y:.0%}" }];
          if (hind && kd) tr.push({ x: kd, y: hind, name: "hindsight (smoothed, full sample)", type: "scatter", mode: "lines", line: { color: th.s[1], width: 1.2 }, hovertemplate: "%{y:.0%}" });
          return tr;
        }} layout={(th) => baseLayout(th, { yaxis: { range: [0, 1], tickformat: ".0%", title: { text: "stress probability" } }, xaxis: { range: [rt.dates[0], rt.dates[rt.dates.length - 1]] },
          shapes: [...episodeShapes(B, th, `daily-${sid}`), { type: "line", x0: date, x1: date, yref: "paper", y0: 0, y1: 1, line: { color: th.ink, width: 1 } }] })} />
        <p className="note">Real-time: filtered probability with parameters re-estimated monthly on past data. Hindsight: smoothed probability from one fit on 1993-2026 data - it uses the future, which is why it switches earlier and more cleanly.</p>
      </Card>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Card title={`Real-time regime probabilities on ${date}`}>
          <ProbBars digits={0} items={probs.map((q, k) => ({ p: q, colour: bandColour(t, fit.eq_vol_ann[k]),
            label: <>S{k} <span className="note">({fmt(fit.eq_vol_ann[k], 0)}% vol)</span></> }))} />
          <p className="note">Stress probability {fmtPct(rt.stress[i] / 1000, 0)}.</p>
        </Card>
        <Card title="Parameters in force on that day">
          <p className="note">Estimated on data up to {fit.date} (re-estimated on the first trading day of each month).</p>
          <Table head={["State", "Vol, % a year", "Mean, % a year", "Stay prob.", "Stress"]} numeric={[1, 2, 3]}
            rows={fit.eq_vol_ann.map((v, k) => [`S${k}`, fmt(v, 1), fmt(fit.eq_mean_ann[k], 1), fmt(fit.persistence[k], 4), fit.stress_mask[k] ? "yes" : ""])} />
        </Card>
      </div>
    </>
  );
}
