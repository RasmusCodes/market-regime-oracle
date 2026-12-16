import React from "react";
import { fmt, fmtPct, usePart } from "../data";
import { Card, Loading, Plot, Range, Select, Swatch, Table, useTheme } from "../components/ui";
import { Theme, baseLayout } from "../theme";

export const STRATS = ["BH", "STATIC", "VOLTGT", "MOM", "R-RISK", "R-VOLTGT", "R-MV"];        // fixed colour slots 1..7
export const STRAT_INFO: Record<string, string> = {
  BH: "Buy and hold 100% equity", STATIC: "Static 60/40 (equity/bonds; long history: 60% market, 40% cash)",
  VOLTGT: "60/40 scaled to 10% volatility (EWMA)", MOM: "12-month time-series momentum per sleeve",
  "R-RISK": "Regime de-risking: equity 60% - 40% x stress probability", "R-VOLTGT": "60/40 scaled to 10% volatility with the HMM's predictive covariance",
  "R-MV": "Mean-variance on the HMM's predictive moments (risk aversion 5)",
};
export const stratColour = (t: Theme, s: string): string => t.s[Math.max(0, STRATS.indexOf(s))];

interface Stats { cagr: number; vol: number; sharpe: number; mdd: number; wealth: number[] }
function statsWeekly(r: number[]): Stats {
  const n = r.length;
  let w = 1, peak = 1, mdd = 0;
  const wealth: number[] = [];
  r.forEach((x) => { w *= 1 + x; peak = Math.max(peak, w); mdd = Math.min(mdd, w / peak - 1); wealth.push(w); });
  const mean = r.reduce((s, x) => s + x, 0) / n, sd = Math.sqrt(r.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1));
  return { cagr: Math.pow(w, 52 / n) - 1, vol: sd * Math.sqrt(52), sharpe: (mean / sd) * Math.sqrt(52), mdd, wealth };
}

export function Portfolio() {
  const part = usePart("portfolio");
  const t = useTheme();
  const E3 = part.data;
  const blocks = Object.keys(E3 ? E3.blocks : {});
  const prim = E3 ? E3.primary_block : undefined;
  const [b, setB] = React.useState<string | null>(null);
  const [c, setC] = React.useState(E3?.costs_bps?.base ?? 5);
  if (!E3) return <Loading error={part.error} what="the portfolio backtests" />;
  const block = b ?? prim ?? blocks[0];
  const blk = E3.blocks[block];
  const wk = blk.weeks ?? [];
  const net = blk.weekly_net ?? {};
  const names = STRATS.filter((s) => net[s]);
  const lo = E3.costs_bps?.base ?? 5, hi = E3.costs_bps?.high ?? 20;
  const series: Record<string, number[]> = {};
  for (const s of names) {
    const base = net[s], high = net[`${s}|high`] ?? base;      // no "|high" series: the strategy does not trade
    series[s] = base.map((x, i) => x + ((c - lo) / (hi - lo)) * (high[i] - x));
  }
  const st: Record<string, Stats> = Object.fromEntries(names.map((s) => [s, statsWeekly(series[s])]));
  const S = blk.summary;
  const tests = E3.tests.filter((x) => x.block === block);
  return (
    <>
      <div className="controls">
        <Select label="Experiment" value={block} onChange={setB} options={blocks.map((x): [string, string] => [x, `${x}${x === prim ? " (primary)" : ""}`])} />
        <Range label="Cost per unit turnover" min={0} max={50} step={1} value={c} onChange={setC} show={` ${c} bp`} />
      </div>
      <div className="grid g2">
        <Card title="Growth of 1 (log scale, net of costs)">
          <Plot className="chart tall" deps={[block, c]} traces={(th) => names.map((s) => ({ x: wk, y: st[s].wealth, name: s, type: "scatter", mode: "lines",
            line: { color: stratColour(th, s), width: s.startsWith("R-") ? 2 : 1.4 }, hovertemplate: "%{y:.2f}" }))}
            layout={(th) => baseLayout(th, { yaxis: { type: "log" } })} />
        </Card>
        <Card title="Drawdown">
          <Plot className="chart tall" deps={[block, c]} traces={(th) => names.map((s) => {
            let w = 1, pk = 1;
            return { x: wk, y: series[s].map((x) => { w *= 1 + x; pk = Math.max(pk, w); return w / pk - 1; }), name: s, type: "scatter", mode: "lines",
              line: { color: stratColour(th, s), width: s.startsWith("R-") ? 1.8 : 1.1 }, hovertemplate: "%{y:.0%}" };
          })} layout={(th) => baseLayout(th, { yaxis: { tickformat: ".0%" } })} />
        </Card>
      </div>
      <Card top title="Strategies at the chosen cost (weekly figures)">
        <Table head={["Strategy", "", "CAGR", "Volatility", "Sharpe (raw)", "Max drawdown"]} numeric={[2, 3, 4, 5]}
          rows={names.map((s) => [<><Swatch colour={stratColour(t, s)} />{s}</>, <span className="note">{STRAT_INFO[s]}</span>,
            fmtPct(st[s].cagr, 1), fmtPct(st[s].vol, 1), fmt(st[s].sharpe, 2), fmtPct(st[s].mdd, 1)])} />
        <p className="note">Weekly net returns at {lo} and {hi} bp are interpolated linearly in the cost, and extrapolated beyond {hi} bp (exact day by day, approximate after weekly compounding). The official daily statistics and tests (Sharpe of returns in excess of cash) are below.</p>
      </Card>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Card title="Official results (daily, excess of cash)">
          <Table head={["Strategy", "Sharpe base", "Sharpe high", "CAGR base", "Max DD", "Turnover / yr", "Cost / yr"]} numeric={[1, 2, 3, 4, 5, 6]}
            rows={names.map((s) => { const a = S[`${s}|base`] ?? {}, h = S[`${s}|high`] ?? {};
              return [s, fmt(a.sharpe_excess, 2), fmt(h.sharpe_excess, 2), fmtPct(a.cagr, 1), fmtPct(a.max_drawdown, 1), fmt(a.turnover_ann, 1), `${fmt((a.cost_ann ?? 0) * 1e4, 0)} bp`]; })} />
        </Card>
        <Card title="Sharpe ratio differences (stationary bootstrap)">
          <Table head={["Strategy", "vs", "Delta Sharpe", "90% interval", "p (one-sided)", "Holm (primary)"]} numeric={[2, 4, 5]}
            rows={tests.map((x) => [x.strategy, x.benchmark, fmt(x.diff, 3), `${fmt(x.ci90[0], 2)} to ${fmt(x.ci90[1], 2)}`, fmt(x.p, 3),
              x.p_holm_primary !== null && x.p_holm_primary !== undefined ? fmt(x.p_holm_primary, 3) : ""])} />
        </Card>
      </div>
    </>
  );
}
