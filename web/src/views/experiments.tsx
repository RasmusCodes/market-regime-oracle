import React from "react";
import { BayesModes, Bundle, ExpFeatures, REPO, fmt, fmtPct, milli, useCtx } from "../data";
import { Card, Pill, Plot, Select, Table } from "../components/ui";
import { baseLayout } from "../theme";

const fmtInt = (x: number): string => Math.round(x).toLocaleString("en-US");

function Q1({ B }: { B: Bundle }) {
  if (!B.E1) return null;
  return (
    <Card top id="ex-q1" title="Q1 · Do regimes persist?">
      <Table head={["Features", "States", "Benchmark", "Gain, nats/day", "HAC t", "p (Holm)", "Primary"]} numeric={[1, 3, 4, 5]}
        rows={B.E1.tests.map((r) => [r.feature_set, r.K, r.benchmark.replace("_", " "), fmt(r.mean_ll_gain_per_day, 4), fmt(r.t_hac, 2), fmt(r.p_holm ?? r.p_one_sided, 4), r.primary ? "yes" : ""])} />
      <details><summary>Spell lengths vs the geometric law</summary>
        <Table head={["Features", "State", "Vol", "Stay prob.", "Model mean stay", "Observed spells", "Mean spell", "CV", "CV if geometric", "chi2 p"]} numeric={[2, 3, 4, 5, 6, 7, 8, 9]}
          rows={B.E1.sojourns.map((r) => [r.feature_set, r.state, fmt(r.eq_vol_ann, 0), fmt(r.p_stay, 4), fmt(r.expected_duration_model, 1), r.n_spells, fmt(r.mean_spell, 1), fmt(r.cv, 2), fmt(r.cv_geometric, 2), fmt(r.chi2_p, 3)])} />
      </details>
    </Card>
  );
}

function Q2({ B }: { B: Bundle }) {
  const [h, setH] = React.useState("5");
  const [panel, setPanel] = React.useState("daily");
  const E2 = B.E2;
  if (!E2) return null;
  const hn = Number(h);
  const L = E2.losses.filter((r) => r.h === hn && r.panel === panel).sort((a, b) => a.qlike - b.qlike);
  const T = E2.tests.filter((r) => r.h === hn && r.panel === panel);
  const prim = (E2.primary ?? []).filter((r) => r.h === hn);
  const enc = (E2.encompassing ?? []).filter((r) => r.h === hn && r.panel === panel);
  return (
    <Card top id="ex-q2" title="Q2 · Can regime probabilities predict realised volatility?">
      <div className="controls">
        <Select label="Horizon" value={h} onChange={setH} options={[["1", "1"], ["5", "5"], ["21", "21"]]} suffix=" days" />
        <Select label="Panel" value={panel} onChange={setPanel} options={[["daily", "SPY 2013-2026"], ["french", "US market 1995-2026"]]} />
      </div>
      <Plot deps={[h, panel]} traces={(t) => [{ x: L.map((r) => r.qlike), y: L.map((r) => r.model), type: "bar", orientation: "h",
        marker: { color: L.map((r) => (r.model.startsWith("HMM") ? t.s[0] : t.axis)) }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }]}
        layout={(t) => baseLayout(t, { yaxis: { autorange: "reversed" }, xaxis: { title: { text: "mean QLIKE loss (lower is better)" } }, hovermode: "closest", showlegend: false, margin: { l: 120 } })} />
      {prim.length && panel === "daily" ? <p>{prim.map((r) => <React.Fragment key={r.model}><Pill ok={r.p_holm < 0.05 && r.mean_qlike_diff < 0} text={`${r.model} vs EWMA: Holm p ${fmt(r.p_holm, 3)}`} />{" "}</React.Fragment>)}</p> : null}
      <Table head={["HMM model", "Benchmark", "QLIKE difference", "DM statistic", "p (two-sided)"]} numeric={[2, 3, 4]}
        rows={T.map((r) => [r.model, r.benchmark, fmt(r.mean_diff, 4), fmt(r.dm, 2), fmt(r.p, 4)])} />
      <p className="note">Negative differences mean the HMM forecast was better. Encompassing (log RV on log HAR and log HMM): {enc.map((r) => `${r.model} t = ${fmt(r.t_c, 2)}`).join(", ")}.</p>
    </Card>
  );
}

function Q4({ B }: { B: Bundle }) {
  const E4 = B.E4;
  const keys = E4 ? Object.keys(E4.windows) : [];
  const [k, setK] = React.useState(keys[0] ?? "");
  if (!E4 || !k) return null;
  const W = E4.windows[k] ?? [];
  const x = W.map((w) => `${w.start.slice(0, 4)}-${w.end.slice(0, 4)}`);
  const A = (E4.ari[k] ?? []).filter((r) => r.b !== "full-sample");
  return (
    <Card top id="ex-q4" title="Q4 · How stable are regimes across estimation windows?">
      <div className="controls"><Select label="Windows" value={k} onChange={setK} options={keys.map((x2): [string, string] => [x2, x2])} /></div>
      <div className="grid g2">
        <Plot className="chart short" deps={[k]} traces={(t) => [{ x, y: W.map((w) => w.k_bic), type: "scatter", mode: "markers", marker: { color: t.s[0], size: 9 }, name: "BIC-selected states", hovertemplate: "%{x}: %{y}<extra></extra>" }]}
          layout={(t) => baseLayout(t, { yaxis: { dtick: 1, title: { text: "states chosen by BIC" } }, hovermode: "closest", showlegend: false })} />
        <Plot className="chart short" deps={[k]} traces={(t) => [{ x: A.map((r) => `${r.b.slice(0, 4)}-${r.b.split("..")[1].slice(0, 4)}`), y: A.map((r) => r.ari), type: "scatter", mode: "lines+markers",
          line: { color: t.s[0], width: 2 }, marker: { size: 8 }, name: "ARI", hovertemplate: "%{y:.2f}<extra></extra>" }]}
          layout={(t) => baseLayout(t, { yaxis: { range: [-0.05, 1], title: { text: "adjusted Rand index vs previous window" } }, showlegend: false })} />
      </div>
    </Card>
  );
}

function Q5({ B }: { B: Bundle }) {
  const E5 = B.E5;
  const keys = E5 ? Object.keys(E5.timing) : [];
  const [k, setK] = React.useState(keys[0] ?? "");
  if (!E5 || !k) return null;
  const rows = E5.timing[k] ?? [];
  const ant = (E5.anticipation ?? {})[k] ?? [];
  const auc = E5.auc[k] ?? {};
  const names = Object.keys(auc);
  return (
    <Card top id="ex-q5" title="Q5 · Crises: seen before or only after?">
      <div className="controls"><Select label="Model" value={k} onChange={setK} options={keys.map((x): [string, string] => [x, x])} /></div>
      <Table head={["Signal", "Episodes", "On by the peak (from off)", "Already on", "Never on", "Median days vs peak", "Median days vs -10%"]} numeric={[1, 2, 3, 4, 5, 6]}
        rows={ant.map((a) => [a.signal.replace(/_/g, " "), a.episodes, a.anticipated, a.already_on, a.never_on, fmt(a.median_days_vs_peak, 0), fmt(a.median_days_vs_breach10, 0)])} />
      <details><summary>Episode by episode</summary>
        <Table head={["Peak", "Trough", "Depth", "Signal", "First on", "Days vs peak", "Days vs -10%"]} numeric={[2, 5, 6]}
          rows={rows.map((r) => [r.peak, r.trough, fmtPct(r.depth, 0), r.signal.replace(/_/g, " "), r.first_on ?? "never", r.days_vs_peak ?? "", r.days_vs_breach10 ?? ""])} />
      </details>
      <Plot className="chart short" deps={[k]} traces={(t) => [{ x: names.map((n) => auc[n].auc), y: names, type: "scatter", mode: "markers", marker: { color: t.s[0], size: 10 },
        error_x: { type: "data", symmetric: false, array: names.map((n) => auc[n].ci90[1] - auc[n].auc), arrayminus: names.map((n) => auc[n].auc - auc[n].ci90[0]), color: t.s[0], thickness: 1.5 },
        hovertemplate: "%{y}: AUC %{x:.3f}<extra></extra>" }]}
        layout={(t) => baseLayout(t, { xaxis: { range: [0.3, 1], title: { text: "AUC for 'a 10% fall within 63 days' (90% block-bootstrap interval)" } }, hovermode: "closest", showlegend: false, margin: { l: 150 },
          shapes: [{ type: "line", x0: 0.5, x1: 0.5, yref: "paper", y0: 0, y1: 1, line: { color: t.axis, width: 1 } }] })} />
    </Card>
  );
}

function Bayes({ B }: { B: Bundle }) {
  const Bb = B.adv_bayes;
  if (!Bb) return null;
  const S = Bb.summary.filter((r) => (r.param.startsWith("A[") ? /A\[(\d+),\1\]/.test(r.param) : r.param.startsWith("duration") || (r.param.startsWith("sd[") && r.param.endsWith(",0]"))));
  const fb = Bb.filtered_bands, k = fb.q50.length - 1;
  return (
    <Card top id="ex-bayes" title="Bayesian parameter uncertainty (Gibbs sampler)">
      <p className="note">{Bb.spec.id}: {Bb.n_draws} draws from {Bb.settings.n_chains} chains (semi-conjugate priors; states ordered by equity volatility). This pre-registered run did not converge (R-hat far above 1.05); the follow-up below explains why.</p>
      <Table head={["Parameter", "Posterior mean", "5%", "95%", "R-hat", "ESS"]} numeric={[1, 2, 3, 4, 5]}
        rows={S.map((r) => [r.param.replace("sd[", "daily sd[").replace(",0]", "]"), fmt(r.mean, 4), fmt(r.q05, 4), fmt(r.q95, 4), fmt(r.rhat, 3), fmt(r.ess, 0)])} />
      <Plot deps={[]} traces={(t) => [
        { x: fb.dates, y: milli(fb.q95[k]), type: "scatter", mode: "lines", line: { width: 0, color: t.s[0] }, showlegend: false, hoverinfo: "skip" },
        { x: fb.dates, y: milli(fb.q05[k]), type: "scatter", mode: "lines", fill: "tonexty", fillcolor: "rgba(42,120,214,0.18)", line: { width: 0, color: t.s[0] }, name: "5-95% across posterior draws", hoverinfo: "skip" },
        { x: fb.dates, y: milli(fb.q50[k]), type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.6 }, name: "median Pr(most volatile state)", hovertemplate: "%{y:.0%}" }]}
        layout={(t) => baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" } })} />
    </Card>
  );
}

const modeName = (m: number): string => String.fromCharCode(65 + m);
const list = (v: number[], d = 1, unit = ""): string => v.map((x) => `${fmt(x, d)}${unit}`).join(", ");
const nth = (k: number): string => (k === 1 ? "draw" : k === 2 ? "second draw" : k === 3 ? "third draw" : `${k}th draw`);
const startsOf = (starts: string[]): string => {
  const n = (f: (s: string) => boolean) => starts.filter(f).length;
  const em = n((s) => s === "EM"), around = n((s) => s === "around EM"), re = n((s) => s.startsWith("EM restart"));
  return [em ? "the EM fit" : "", around ? `${around} dispersed` : "", re ? `${re} EM restart${re > 1 ? "s" : ""}` : ""].filter(Boolean).join(", ");
};

function BayesModesCard({ M }: { M: BayesModes }) {
  const best = M.modes[0];
  const em = M.em_main;
  const restarts = M.em_restarts_loglik;
  const spread = restarts.length ? Math.max(...restarts) - Math.min(...restarts) : 0;
  const ch = M.chains;
  return (
    <Card top id="ex-modes" title="Follow-up: two posterior modes (exploratory, December 2026)">
      <p className="note">{M.spec}, data to {M.as_of} ({fmtInt(M.n_obs)} days, {M.n_params} parameters): {M.settings.n_chains} chains x {fmtInt(M.settings.n_iter)} sweeps ({fmtInt(M.settings.burn)} burn-in, every {nth(M.settings.thin)} kept). Chain 0 starts at the EM fit, chains 1-{M.settings.n_chains - M.settings.em_starts - 1} at dispersed points around it, the last {M.settings.em_starts} at EM fits from independent k-means starts. Chains whose pairwise split R-hat is below 1.1 form one mode.</p>
      <Table head={["Mode", "Chains", "Mean log posterior", "R-hat / min ESS", "Volatility of the states", "Expected stays, days", "Stress today (5-95%)", "EM from the mode: log-lik."]} numeric={[2, 7]}
        rows={M.modes.map((m) => [modeName(m.mode), `${m.chains.length} (${startsOf(m.starts)})`,
          `${fmt(m.logpost_mean, 1)}${m.gap_to_best ? ` (${fmt(m.gap_to_best, 1)})` : ""}`, `${fmt(m.rhat_max, 3)} / ${fmtInt(m.ess_min)}`,
          list(m.equity_vol_ann_pct, 1, "%"), list(m.expected_duration_days_median, 1), `${fmtPct(m.stress_today.q05, 1)} - ${fmtPct(m.stress_today.q95, 1)}`,
          fmt(m.em_from_mode.loglik, 1)])} />
      <Plot className="chart" deps={[M]} traces={(t) => M.modes.map((m) => {
        const cs = ch.filter((c) => c.mode === m.mode);
        return { x: cs.map((c) => c.logpost_mean), y: cs.map((c) => `chain ${c.chain}`), type: "scatter", mode: "markers", name: `mode ${modeName(m.mode)}`,
          marker: { color: t.s[m.mode % 8], size: 9 }, error_x: { type: "data", array: cs.map((c) => c.logpost_sd), color: t.s[m.mode % 8], thickness: 1.2 },
          customdata: cs.map((c) => c.start), hovertemplate: "%{y} (%{customdata}): %{x:.1f}<extra></extra>" };
      })} layout={(t) => baseLayout(t, { xaxis: { title: { text: "mean log posterior (+/- 1 sd)" } }, yaxis: { autorange: "reversed", tickfont: { size: 9 }, tickmode: "linear", dtick: 1 },
        hovermode: "closest", margin: { l: 70 } })} />
      <p className="note">Within each mode the chains agree; between modes the smallest pairwise R-hat is {fmt(Math.min(...M.pairwise_rhat_max.map((r, i) => Math.min(...r.filter((_, j) => ch[i].mode !== ch[j].mode).concat([Infinity])))), 1)}, so no chain crossed. EM started from mode {modeName(best.mode)}'s posterior mean converges to a log-likelihood {fmt(best.em_from_mode.loglik - em.loglik, 1)} higher than the registered fit ({fmt(em.loglik, 1)}); all {restarts.length} independent EM restarts return to the registered fit (within {fmt(spread, 4)}). Both modes say "not stressed" today; the pooled band across all chains ({fmtPct(M.stress_today_pooled.q05, 1)} - {fmtPct(M.stress_today_pooled.q95, 1)}) mixes the modes by chain count, not by posterior weight. The pre-registered tests used the registered fit; whether better optimisation forecasts better was not tested.</p>
    </Card>
  );
}

function Disagreement({ B }: { B: Bundle }) {
  const D = B.adv_disagreement;
  if (!D) return null;
  return (
    <Card top id="ex-dis" title="Model disagreement">
      <Plot deps={[]} traces={(t) => {
        const mean = milli(D.mean), sd = milli(D.sd);
        return [
          { x: D.dates, y: mean.map((m, i) => Math.min(1, m + sd[i])), type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
          { x: D.dates, y: mean.map((m, i) => Math.max(0, m - sd[i])), type: "scatter", mode: "lines", fill: "tonexty", fillcolor: "rgba(42,120,214,0.18)", line: { width: 0 }, name: "+/- 1 sd across models", hoverinfo: "skip" },
          { x: D.dates, y: mean, type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.6 }, name: "mean stress probability", hovertemplate: "%{y:.0%}" }];
      }} layout={(t) => baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" } })} />
      <p className="note">{D.models.length} specifications, weekly, test period. Days on which all models agree on stress vs no stress: {fmtPct(D.share_unanimous, 0)}.</p>
      <Table head={["Model", "Agreement with the majority call"]} numeric={[1]} rows={D.models.map((m) => [m, fmtPct(D.agreement_with_majority[m], 1)])} />
    </Card>
  );
}

function Change({ B }: { B: Bundle }) {
  const C = B.adv_change;
  if (!C) return null;
  const R = C.rolling, K = R.persistence[0].length, sc = C.scan;
  const q95 = sc.boot_sup_quantiles ? sc.boot_sup_quantiles["0.95"] : undefined;
  return (
    <Card top id="ex-chg" title="Has the transition matrix changed?">
      <div className="grid g2">
        <Plot deps={[]} traces={(t) => Array.from({ length: K }, (_, k) => ({ x: R.dates, y: R.persistence.map((r) => r[k]), type: "scatter", mode: "lines", name: `S${k}`, line: { color: t.s[k % 8], width: 1.5 }, hovertemplate: "%{y:.3f}" }))}
          layout={(t) => baseLayout(t, { yaxis: { title: { text: "stay probability, trailing 5 years" } } })} />
        <Plot deps={[]} traces={(t) => [{ x: sc.dates, y: sc.lr, type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 1.6 }, marker: { size: 7 }, name: "LR statistic", hovertemplate: "%{x}: %{y:.1f}<extra></extra>" }]}
          layout={(t) => baseLayout(t, { yaxis: { title: { text: "LR statistic for a break at this date" } }, showlegend: false, hovermode: "closest",
            shapes: q95 !== undefined ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: q95, y1: q95, line: { color: t.axis, width: 1 } }] : [] })} />
      </div>
      <p className="note">Scan: largest LR {fmt(sc.sup_lr, 1)} at {sc.argmax}; parametric-bootstrap p-value of the maximum {fmt(sc.p_boot, 3)} ({sc.n_boot} replications; the horizontal line is the bootstrap 95% point of the maximum).</p>
      <Table head={["Pre-specified break", "LR", "df", "p (chi-square)"]} numeric={[1, 2, 3]}
        rows={Object.entries(C.prespecified_breaks).map(([d, r]) => [d, fmt(r.lr, 1), r.df, fmt(r.p_chi2, 4)])} />
    </Card>
  );
}

function Synthetic({ B }: { B: Bundle }) {
  const S = B.adv_synthetic, F = B.adv_fixed_lag;
  if (!S && !F) return null;
  return (
    <Card top id="ex-syn" title="Checks with known answers">
      {S ? <p>On a synthetic panel with three known regimes: BIC picks {S.selected_by_bic} states and out-of-sample likelihood {S.selected_by_oos}; the real-time filter classifies {fmtPct(S.accuracy_filtered_realtime, 0)} of days correctly (hindsight smoothing {fmtPct(S.accuracy_smoothed_fullsample, 0)}); it detected {S.crisis_spells_detected} of {S.crisis_spells} true crisis spells, with a median delay of {fmt(S.median_detection_delay_days, 0)} days.</p> : null}
      {F ? <Table head={["Days of hindsight (L)", "Agreement with full smoothing (real data)", "Accuracy vs truth (synthetic)", "False alarms (synthetic)"]} numeric={[1, 2, 3]}
        rows={F.real.map((r, i) => [r.lag, fmtPct(r.call_agreement_vs_smoothed, 1), fmtPct(F.synthetic[i].accuracy_crisis_state, 1), fmtPct(F.synthetic[i].false_alarm, 1)])} /> : null}
    </Card>
  );
}

function WiderInputs({ X }: { X: ExpFeatures }) {
  const specs = X.specs;
  const loss = (m: string, h: number): number | undefined => { const r = X.volatility.losses.find((x) => x.model === m && x.h === h); return r ? r.qlike : undefined; };
  const test = (m: string, h: number, bench: string) => X.volatility.tests.find((x) => x.model === m && x.h === h && x.benchmark === bench);
  const base = (m: string): string => `CORE4-G${m.split("-G")[1]}`;
  const dm = (m: string, h: number): string => {
    if (m.startsWith("CORE4")) return "";
    const r = test(m, h, base(m));
    return r ? `${r.dm >= 0 ? "+" : ""}${fmt(r.dm, 1)} (p ${fmt(r.p, 3)})` : "";
  };
  const alloc = (m: string, s: string): string => {
    const r = (X.allocation[m] ? X.allocation[m].tests : []).find((x) => x.strategy === s);
    return r ? `${r.diff >= 0 ? "+" : ""}${fmt(r.diff, 2)} (p ${fmt(r.p, 2)})` : "-";
  };
  const meanStress = (m: string): string => {       // a CORE4 row takes the base figure of a comparison made against it
    const v = X.agreement[m] ? X.agreement[m].mean_stress : Object.values(X.agreement).find((a) => a.vs === m)?.mean_stress_base;
    return v === undefined ? "" : fmtPct(v, 1);
  };
  const C = X.crisis;
  const ordered = [...specs, "rv21"];
  const aucOf = (m: string) => (m === "rv21" ? C.auc_rv21 : C.models[m].auc);
  return (
    <Card top id="ex-wide" title="Exploratory: wider input sets (dollar, oil, gold; market breadth)">
      <p className="note">{X.note} MACRO7 = CORE4 + dollar index, oil ETF, gold ETF (data from 2006); BREADTH6 = CORE4 + equal- minus cap-weighted S&amp;P 500 return (RSP - SPY) + log dispersion of the nine sector SPDR returns (data from 2003). Same walk-forward protocol and test period (2013 to 2026-11-25) as the registered models.</p>
      <Table head={["Model", "QLIKE 5d", "QLIKE 21d", "vs CORE4, DM 5d", "vs CORE4, DM 21d", "R-RISK - STATIC (Sharpe)", "R-MV - STATIC", "Mean stress"]} numeric={[1, 2, 3, 4, 5, 6, 7]}
        rows={[["EWMA", fmt(loss("EWMA", 5), 3), fmt(loss("EWMA", 21), 3), "", "", "", "", ""] as React.ReactNode[]].concat(specs.map((m) =>
          [m, fmt(loss(m, 5), 3), fmt(loss(m, 21), 3), dm(m, 5), dm(m, 21), alloc(m, "R-RISK"), alloc(m, "R-MV"), meanStress(m)]))} />
      <p className="note">QLIKE: lower is better; DM: Diebold-Mariano statistic against CORE4 with the same number of states, positive = worse than CORE4. Sharpe differences: stationary bootstrap, one-sided p. No new model beats EWMA at either horizon (all p &gt; 0.16).</p>
      <Plot className="chart short" deps={[X]} traces={(t) => [{ x: ordered.map((m) => aucOf(m).auc), y: ordered.map((m) => (m === "rv21" ? "21-day realised vol" : m)), type: "scatter", mode: "markers",
        marker: { color: ordered.map((m) => (m === "rv21" ? t.axis : m.startsWith("CORE4") ? t.s[0] : t.s[1])), size: 10 },
        error_x: { type: "data", symmetric: false, array: ordered.map((m) => aucOf(m).ci90[1] - aucOf(m).auc), arrayminus: ordered.map((m) => aucOf(m).auc - aucOf(m).ci90[0]), color: t.muted, thickness: 1.2 },
        hovertemplate: "%{y}: AUC %{x:.3f}<extra></extra>" }]}
        layout={(t) => baseLayout(t, { xaxis: { range: [0.3, 1], title: { text: "AUC for 'a 10% fall within 63 days' (90% interval)" } }, hovermode: "closest", showlegend: false, margin: { l: 150 },
          shapes: [{ type: "line", x0: 0.5, x1: 0.5, yref: "paper", y0: 0, y1: 1, line: { color: t.axis, width: 1 } }] })} />
      <Table head={["Model", "Crisis AUC (90% interval)", "AUC minus realised vol (p)", "On by the peak", "Same stress call as CORE4"]} numeric={[1, 2, 3, 4]}
        rows={specs.map((m) => {
          const c = C.models[m], ag = X.agreement[m];
          return [m, `${fmt(c.auc.auc, 3)} (${fmt(c.auc.ci90[0], 2)}-${fmt(c.auc.ci90[1], 2)})`, `${c.auc_vs_rv21.auc_diff >= 0 ? "+" : ""}${fmt(c.auc_vs_rv21.auc_diff, 3)} (${fmt(c.auc_vs_rv21.p_one_sided, 2)})`,
            `${c.anticipation.anticipated} of ${c.anticipation.episodes}`, ag ? fmtPct(ag.same_call_share, 0) : ""];
        })} />
      <p className="note">None of the wider sets fixes a failed hypothesis. MACRO7 forecasts volatility significantly worse than CORE4; BREADTH6-G6 has the highest crisis AUC here but not significantly above realised volatility, and the models that "switch on before the peak" more often are also on more often.</p>
    </Card>
  );
}

export function Experiments() {
  const { B } = useCtx();
  return (
    <>
      <p className="note">Every pre-registered test is listed, whether it passed or not. Hypotheses, models and decision rules: <a href={`${REPO}/blob/main/docs/PREREGISTRATION.md`}>docs/PREREGISTRATION.md</a>. Downloads: <a href={`${REPO}/tree/main/results/exports`}>results/exports</a> (JSON and CSV). Cards marked exploratory were run after the test results were known.</p>
      <Q1 B={B} />
      <Q2 B={B} />
      <Q4 B={B} />
      <Q5 B={B} />
      <Bayes B={B} />
      {B.adv_bayes_modes ? <BayesModesCard M={B.adv_bayes_modes} /> : null}
      <Disagreement B={B} />
      <Change B={B} />
      <Synthetic B={B} />
      {B.exp_features ? <WiderInputs X={B.exp_features} /> : null}
    </>
  );
}
