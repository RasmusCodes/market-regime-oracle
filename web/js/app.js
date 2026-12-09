// Market Regime Oracle - research terminal (vanilla ES module; Plotly for charts; no build step).
import * as H from "./hmm.js?v=20261208a";
import { BANDS, bandOf, baseLayout, fmt, fmtPct, live, plot, theme, watchTheme } from "./charts.js?v=20261208a";

const VERSION = "20261202a";
const STRATS = ["BH", "STATIC", "VOLTGT", "MOM", "R-RISK", "R-VOLTGT", "R-MV"];        // fixed colour slots 1..7
const STRAT_INFO = {
  BH: "Buy and hold 100% equity", STATIC: "Static 60/40 (equity/bonds; long history: 60% market, 40% cash)",
  VOLTGT: "60/40 scaled to 10% volatility (EWMA)", MOM: "12-month time-series momentum per sleeve",
  "R-RISK": "Regime de-risking: equity 60% - 40% x stress probability", "R-VOLTGT": "60/40 scaled to 10% volatility with the HMM's predictive covariance",
  "R-MV": "Mean-variance on the HMM's predictive moments (risk aversion 5)",
};
const TABS = [["overview", "Overview"], ["regimes", "Regimes"], ["replay", "Replay"], ["portfolio", "Portfolio"],
  ["experiments", "Experiments"], ["math", "Math lab"], ["data", "Data"]];

let B = null, L = null, BASE = "./";
// live readings after the registered test: committed daily to the repository (fallback: the copy shipped with the page)
const LIVE_URL = "https://raw.githubusercontent.com/RasmusCodes/market-regime-oracle/main/results/live/live.json";
const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const milli = (a) => a.map((v) => v / 1000);

function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
}
function getJSON(url, ms) {
  return Promise.race([fetch(url, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
    new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);
}
async function loadLive() {
  const ok = (d) => d && d.schema === "regime-oracle.live/1" && d.specs ? d : null;
  const [remote, local] = await Promise.all([getJSON(LIVE_URL, 6000).then(ok, () => null),
    getJSON(`${BASE}data/live.json`, 6000).then(ok, () => null)]);
  if (remote && local) return remote.as_of >= local.as_of ? remote : local;
  return remote || local;
}
const INPUT_NAMES = { SPY_ret: "SPY return", VIX_dlog: "VIX close", UST10Y_bp: "10-year Treasury yield", BAA10Y_bp: "Baa credit spread" };
// a regime name with its volatility, unless the name already carries it (duplicate names are told apart by volatility)
function labVol(label, vol) { return /% vol/.test(label) ? label : `${label} (${fmt(vol, 0)}% vol)`; }
// the reading shown as "today": the live walk-forward when available, else the registered full-sample fit
function currentView(sid) {
  const l = L && L.specs[sid];
  if (l) return { live: true, as_of: l.as_of, probs: l.probabilities, stress: l.stress_probability, labels: l.labels,
    vol: l.equity_vol_ann_pct, dur: l.expected_duration_days, mask: l.stress_mask, fc: l.forecast_state_probabilities,
    missing: l.inputs_missing_on_last_day || [], fit: l.fit };
  const st = B.current[sid];
  return { live: false, as_of: st.as_of, probs: st.probabilities_today, stress: st.stress_probability_today,
    labels: st.labels.map((x) => x.label), vol: st.equity_vol_ann_pct, dur: st.expected_duration_days, mask: st.stress_mask,
    fc: st.forecast_state_probabilities, missing: st.inputs_missing_on_last_day || [], fit: null };
}

// --------------------------------------------------------------------------------------------- shell & tabs
async function main() {
  const host = document.getElementById("mro-terminal");
  if (!host) return;
  BASE = host.dataset.base || "./";
  host.classList.add("mro");
  host.innerHTML = `<p class="loading">Loading the terminal...</p>`;
  try {
    const [bundle, live] = await Promise.all([
      fetch(`${BASE}data/bundle.json?v=${VERSION}`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      loadLive(),
      window.Plotly ? Promise.resolve() : loadScript(`${BASE}vendor/plotly.min.js?v=${VERSION}`),
    ]);
    B = bundle;
    L = live;
  } catch (e) {
    host.innerHTML = `<p class="loading">Could not load the terminal data (${esc(e.message)}).</p>`;
    return;
  }
  const asof = L ? `Live reading at the close of ${L.as_of} (registered test to ${B.meta.as_of})` : B.meta.as_of ? `Data to the close of ${B.meta.as_of}` : "";
  host.innerHTML = `
    <div class="mro-head"><span class="mro-title">Market Regime Oracle</span>
      <span class="mro-asof">${esc(asof)} · model ${esc(B.meta.model_version)} · pre-registered ${esc(B.meta.preregistration.commit)}</span></div>
    <nav class="mro-tabs" role="tablist">${TABS.map(([id, name]) => `<button role="tab" data-tab="${id}" aria-selected="false">${name}</button>`).join("")}</nav>
    ${TABS.map(([id]) => `<section class="panel" id="mro-${id}" role="tabpanel" hidden></section>`).join("")}`;
  watchTheme();
  const built = new Set();
  const show = (id) => {
    for (const [t] of TABS) {
      $(`#mro-${t}`, host).hidden = t !== id;
      $(`button[data-tab="${t}"]`, host).setAttribute("aria-selected", String(t === id));
    }
    if (!built.has(id)) { built.add(id); BUILDERS[id]($(`#mro-${id}`, host)); }
    else window.dispatchEvent(new Event("resize"));
    if (history.replaceState) history.replaceState(null, "", `#tab=${id}`);
  };
  host.querySelectorAll(".mro-tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
  const m = /tab=([a-z]+)/.exec(location.hash);
  show(m && BUILDERS[m[1]] ? m[1] : "overview");
}

function mainSpec() { return B.meta.selected ? `CORE4-G${B.meta.selected.CORE4}` : Object.keys(B.current || {})[0]; }
function specLabel(id) {
  const [fs, k] = id.split("-G");
  const kind = B.meta.selected && Number(k) === B.meta.selected[fs] ? "primary" : (B.meta.bic_choice && Number(k) === B.meta.bic_choice[fs] ? "BIC choice" : "");
  return `${fs === "CORE4" ? "CORE4 (SPY, VIX, 10y, credit)" : fs === "EQ1" ? "EQ1 (SPY only)" : fs} · ${k} states${kind ? ` · ${kind}` : ""}`;
}
function bandColour(t, vol) { return t.bands[Math.max(0, bandOf(vol))]; }
function episodeShapes(t, key) {
  const eps = (B.E5 && B.E5.episodes && B.E5.episodes[key]) || [];
  return eps.map((e) => ({ type: "rect", xref: "x", yref: "paper", x0: e.peak, x1: e.trough, y0: 0, y1: 1, fillcolor: t.muted, opacity: 0.12, line: { width: 0 }, layer: "below" }));
}
function table(head, rows, numeric = []) {
  return `<div class="tablewrap"><table class="t"><thead><tr>${head.map((h, i) => `<th class="${numeric.includes(i) ? "n" : ""}">${h}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td class="${numeric.includes(i) ? "n" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function pill(ok, text) { return `<span class="pill ${ok === null ? "" : ok ? "yes" : "no"}">${esc(text)}</span>`; }
function daysRel(d, what) { if (d == null || Number.isNaN(d)) return "-"; const n = Math.abs(Math.round(d)); return d === 0 ? `on the ${what}` : `${n} trading days ${d < 0 ? "before" : "after"} the ${what}`; }

// ------------------------------------------------------------------------------------------------ overview
function verdicts() {
  const out = [];
  if (B.E1) {
    const prim = B.E1.tests.filter((r) => r.primary);
    const ok = prim.length && prim.every((r) => (r.p_holm ?? r.p_one_sided) < 0.05);
    const mix = prim.filter((r) => r.benchmark === "iid_mixture");
    out.push(["Do regimes persist?", ok, `${ok ? "Yes" : "Not in every test"}: out of sample, the HMM's daily predictive log-likelihood beats a mixture without dynamics by ${mix.map((r) => `${fmt(r.mean_ll_gain_per_day, 3)} (${r.feature_set})`).join(", ")} nats a day.`]);
  }
  if (B.E2 && B.E2.primary) {
    const any = B.E2.primary.some((r) => r.p_holm < 0.05);
    out.push(["Do regime probabilities predict volatility?", any, `${any ? "Better than EWMA in " + B.E2.primary.filter((r) => r.p_holm < 0.05).length + " of 4 primary tests" : "Not better than a simple EWMA forecast"} (QLIKE differences ${B.E2.primary.map((r) => `${r.model.replace("HMM-", "")} h=${r.h}: ${fmt(r.mean_qlike_diff, 3)}`).join("; ")}; negative = HMM better).`]);
  }
  if (B.E3) {
    const prim = B.E3.tests.filter((r) => r.p_holm_primary != null);
    const ok = prim.some((r) => r.p_holm_primary < 0.05 && r.diff > 0);
    out.push(["Do regime-aware allocations improve risk-adjusted returns?", ok, `${ok ? "Yes for " + prim.filter((r) => r.p_holm_primary < 0.05).map((r) => r.strategy).join(", ") : "No significant improvement over static 60/40"} (net Sharpe differences ${prim.map((r) => `${r.strategy} ${r.diff >= 0 ? "+" : ""}${fmt(r.diff, 2)}`).join(", ")}).`]);
  }
  if (B.E4) {
    const k = Object.keys(B.E4.ari).find((x) => x.startsWith("CORE4-10y")) || Object.keys(B.E4.ari)[0];
    const a = (B.E4.ari[k] || []).filter((r) => r.b !== "full-sample").map((r) => r.ari);
    const m = a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN;
    out.push(["Are regimes stable across estimation windows?", null, `Partly. Mean adjusted Rand index between consecutive 10-year windows (${k.split("-")[0]}): ${fmt(m, 2)} (1 = identical classification); the BIC-preferred number of states changes from window to window.`]);
  }
  if (B.E5 && B.E5.anticipation) {
    const key = Object.keys(B.E5.anticipation).find((x) => x.startsWith("daily-CORE4")) || Object.keys(B.E5.anticipation)[0];
    const a = (B.E5.anticipation[key] || []).find((r) => r.signal === "hmm_filtered_realtime");
    const auc = B.E5.auc_vs_rv21 && B.E5.auc_vs_rv21[key];
    if (a) out.push(["Does the model see crises before they happen?", a.anticipated > a.episodes / 2, `Real-time signal switched on by the market peak in ${a.anticipated} of ${a.episodes} drawdowns of 15%+ (median ${daysRel(a.median_days_vs_peak, "peak")}). As a predictor of a 10% fall within 63 days it is no better than 21-day realised volatility${auc ? ` (AUC difference ${fmt(auc.auc_diff, 2)})` : ""}.`]);
  }
  return out;
}

function buildOverview(el) {
  const specs = Object.keys(B.current || {});
  const main = mainSpec();
  const views = Object.fromEntries(specs.map((s) => [s, currentView(s)]));
  const st0 = specs.map((s) => views[s].stress);
  const split = st0.some((x) => x >= 0.5) && st0.some((x) => x < 0.5);
  const spread = Math.max(...st0) - Math.min(...st0);
  const regEnd = B.meta.as_of;
  el.innerHTML = `
    <div class="grid g2">
      <div class="card"><h3>Regime probabilities at the close of ${esc(views[main].as_of)}</h3>
        <div class="controls"><label>Model <select id="ov-spec">${specs.map((s) => `<option value="${s}" ${s === main ? "selected" : ""}>${esc(specLabel(s))}</option>`).join("")}</select></label></div>
        <div id="ov-hero"></div></div>
      <div class="card"><h3>What the pre-registered tests found (test period)</h3><div id="ov-verdicts"></div>
        <p class="note">Test periods: 2013 to ${esc(regEnd)} for SPY-based models, 1995-2026 for the 1926+ market series. Hypotheses and rules were pushed to GitHub before these numbers existed. Readings after ${esc(regEnd)} are live and take no part in the tests.</p></div>
    </div>
    <div class="card" style="margin-top:14px"><h3>Today across models: ${split ? "they disagree" : spread > 0.25 ? "they differ in degree" : "they agree"}</h3><div id="ov-models"></div>
      <p class="note">${L ? `Live: the walk-forward continued after the registered test, one close at a time (model re-estimated on the first trading day of each month on earlier data; inputs not yet published at a close are marginalised out). ` : ""}${esc(regEnd)}: the last day of the registered test, from the walk-forward model in force that day (real-time) and from a fit on all data to that day (full-sample).</p></div>
    <div class="card" style="margin-top:14px"><h3>Real-time stress probability since 2013 (walk-forward, no look-ahead)</h3>
      <div id="ov-chart" class="chart"></div>
      <p class="note">Probability mass on regimes with annualised equity volatility of 25% or more, computed each day with parameters re-estimated monthly on past data only. Shaded: drawdowns of 15% or more (peak to trough).${L ? ` After the dotted line (${esc(regEnd)}): live readings, recorded daily in <a href="https://github.com/RasmusCodes/market-regime-oracle/blob/main/results/live/ledger.csv">the ledger</a>.` : ""}</p></div>`;
  $("#ov-verdicts", el).innerHTML = verdicts().map(([q, ok, txt]) => `<p>${pill(ok, ok === null ? "descriptive" : ok ? "supported" : "not supported")} <span class="verdict">${esc(q)}</span><br><span class="note">${esc(txt)}</span></p>`).join("");
  const hero = () => {
    const sid = $("#ov-spec", el).value, v = currentView(sid);
    const t = theme();
    const probs = v.probs;
    const best = probs.indexOf(Math.max(...probs));
    const stressAt = (p) => p.reduce((s, x, k) => s + (v.mask[k] ? x : 0), 0);
    $("#ov-hero", el).innerHTML = `
      <div class="grid g3">
        <div class="tile"><div class="lab">Stress probability</div><div class="hero">${fmtPct(v.stress, 0)}</div></div>
        <div class="tile"><div class="lab">Most likely regime</div><div class="val">${esc(v.labels[best])}</div><div class="note">${fmt(v.vol[best], 0)}% vol · ${fmtPct(probs[best], 0)}</div></div>
        <div class="tile"><div class="lab">Expected stay</div><div class="val">${fmt(v.dur[best], 0)} days</div><div class="note">1 / (1 - p<sub>kk</sub>)</div></div>
      </div>
      <div class="bars" style="margin-top:10px">${probs.map((p, k) => `<div class="bar"><span><span class="swatch" style="background:${bandColour(t, v.vol[k])}"></span>${esc(v.labels[k])}${/% vol/.test(v.labels[k]) ? "" : ` <span class="note">(${fmt(v.vol[k], 0)}% vol)</span>`}</span>
        <span class="track"><span class="fill" style="display:block;width:${(100 * p).toFixed(1)}%;background:${bandColour(t, v.vol[k])}"></span></span><span class="v">${fmtPct(p, 1)}</span></div>`).join("")}</div>
      <p class="note">${v.live ? `Live reading: parameters estimated on ${esc(v.fit.date)} from data to ${esc(v.fit.train_end)}. ` : "Fit on all data to the last close. "}Forecast stress probability: ${["1", "5", "21", "63"].map((h) => `${h}d ${fmtPct(stressAt(v.fc[h]), 0)}`).join(" · ")}.
      ${v.missing.length ? `Not yet published at this close (marginalised out): ${esc(v.missing.map((c) => INPUT_NAMES[c] || c).join(", "))}; the next run recomputes this close with them.` : ""}
      Labels are assigned after estimation from each regime's measured behaviour (rule table in the report).</p>`;
  };
  $("#ov-spec", el).addEventListener("change", hero);
  live(hero);
  const head = L ? [`Model`, `Stress, live (${esc(L.as_of)})`, "Most likely regime (live)", `Stress, real-time (${esc(regEnd)})`, `Stress, full-sample (${esc(regEnd)})`]
    : ["Model", "Stress probability (full-sample)", "Most likely regime", "Stress probability (real-time)"];
  $("#ov-models", el).innerHTML = table(head,
    specs.map((sid) => {
      const st = B.current[sid], v = views[sid], p = v.probs, k = p.indexOf(Math.max(...p));
      const rt = st.realtime_last ? fmtPct(st.realtime_last.stress, 0) : "-";
      const cells = [esc(specLabel(sid)), fmtPct(v.stress, 0), `${esc(labVol(v.labels[k], v.vol[k]))} · ${fmtPct(p[k], 0)}`, rt];
      if (L) cells.push(fmtPct(st.stress_probability_today, 0));
      return cells;
    }), L ? [1, 3, 4] : [1, 3]);
  live(() => {
    const t = theme(), rt = B.realtime && B.realtime[main];
    if (!rt) return;
    const traces = [{ x: rt.dates, y: milli(rt.stress), type: "scatter", mode: "lines", name: "registered test", line: { color: t.s[0], width: 1.5 }, hovertemplate: "%{x}: %{y:.0%}<extra></extra>" }];
    const lh = L && L.history && L.history.specs[main];
    const shapes = episodeShapes(t, `daily-${main}`);
    if (lh) {
      const xs = [], ys = [];
      L.history.dates.forEach((d, i) => { if (lh.stress[i] != null) { xs.push(d); ys.push(lh.stress[i] / 1000); } });
      traces.push({ x: [rt.dates[rt.dates.length - 1], ...xs], y: [rt.stress[rt.stress.length - 1] / 1000, ...ys], type: "scatter", mode: "lines+markers", name: "live", marker: { size: 4 }, line: { color: t.s[1], width: 1.8 }, hovertemplate: "%{x}: %{y:.0%} (live)<extra></extra>" });
      shapes.push({ type: "line", xref: "x", yref: "paper", x0: regEnd, x1: regEnd, y0: 0, y1: 1, line: { color: t.muted, width: 1, dash: "dot" } });
    }
    plot($("#ov-chart", el), traces, baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" }, showlegend: !!lh, shapes }));
  });
}

// ------------------------------------------------------------------------------------------------- regimes
function bandsFromStates(P, vol) {
  // P: K arrays (milli) -> 4 band arrays (probability)
  const n = P[0].length, out = BANDS.map(() => new Array(n).fill(0));
  P.forEach((arr, k) => { const b = Math.max(0, bandOf(vol[k])); for (let i = 0; i < n; i++) out[b][i] += arr[i] / 1000; });
  return out;
}
function transpose(M) { return M[0].map((_, j) => M.map((r) => r[j])); }

function buildRegimes(el) {
  el.innerHTML = `
    <div class="controls">
      <label>Features <select id="rg-fs"><option value="CORE4">CORE4 (SPY, VIX, 10y yield, credit spread)</option><option value="EQ1">EQ1 (SPY only)</option></select></label>
      <label>States <input id="rg-k" type="range" min="2" max="10" step="1" value="${(B.meta.selected && B.meta.selected.CORE4) || 4}"><span id="rg-kv" class="kbd"></span></label>
      <label>View <select id="rg-view"><option value="smoothed">smoothed (hindsight, full sample)</option><option value="filtered">filtered (full-sample parameters)</option></select></label>
    </div>
    <div class="card"><h3 id="rg-title">Regime probabilities by volatility band</h3><div id="rg-bands" class="chart tall"></div>
      <p class="note">Each state is placed in a band by its annualised equity volatility; shades darken with volatility. Fits on 1993-2026 data; this is a description of history - the real-time view is in Replay and Overview.</p></div>
    <div class="card" style="margin-top:14px"><h3>States, sorted by volatility</h3><div id="rg-table"></div></div>
    <div class="grid g2" style="margin-top:14px">
      <div class="card"><h3>Transition matrix  P(next state | current state)</h3><div id="rg-trans" class="chart"></div></div>
      <div class="card"><h3>Time spent in a regime</h3>
        <div class="controls"><label>State <select id="rg-state"></select></label></div>
        <div id="rg-dur" class="chart short"></div>
        <p class="note">Bars: lengths of completed spells in the Viterbi path. Line: the geometric law a first-order chain implies, Pr(D = d) = (1 - p) p<sup>d-1</sup>.</p></div>
    </div>
    <div class="grid g2" style="margin-top:14px">
      <div class="card"><h3>Information criteria (training fit, test period 2013+)</h3><div id="rg-ic" class="chart short"></div></div>
      <div class="card"><h3>Out-of-sample predictive log-likelihood per day</h3><div id="rg-oos" class="chart short"></div>
        <p class="note">Higher is better. Walk-forward: re-estimated monthly; fixed: parameters from 1993-2012 held fixed.</p></div>
    </div>
    <div id="rg-assets"></div>`;
  const kin = $("#rg-k", el);
  const render = () => {
    const fs = $("#rg-fs", el).value, K = String(kin.value), view = $("#rg-view", el).value;
    $("#rg-kv", el).textContent = ` ${K}`;
    const blk = B.ksweep && B.ksweep[fs];
    if (!blk) return;
    const f = blk.fits[K], t = theme();
    const bands = bandsFromStates(f[view], f.vol);
    const traces = bands.map((y, b) => ({ x: blk.dates, y, type: "scatter", mode: "lines", stackgroup: "one", name: BANDS[b].name,
      line: { width: 0, color: t.bands[b] }, fillcolor: t.bands[b], hovertemplate: "%{y:.0%}" }));
    $("#rg-title", el).textContent = `${fs} with ${K} states: probability by volatility band (${view})`;
    plot($("#rg-bands", el), traces, baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" } }));
    const sh = f.weight.reduce((s, w) => s + w, 0) || 1;
    $("#rg-table", el).innerHTML = table(["State", "Label (rule-based)", "Vol, % a year", "Mean, % a year", "Stay prob.", "Expected stay, days", "Share of days", "Stress"],
      f.vol.map((v, k) => [`<span class="swatch" style="background:${bandColour(t, v)}"></span>S${k}`, `${esc(f.labels[k])}<br><span class="note">${esc(f.rules[k])}</span>`,
        fmt(v, 1), fmt(f.mean[k], 1), fmt(f.transmat[k][k], 4), fmt(f.duration[k], 1), fmtPct(f.weight[k] / sh, 1), f.stress_mask[k] ? "yes" : ""]), [2, 3, 4, 5, 6]);
    const names = f.vol.map((v, k) => `S${k} (${v.toFixed(0)}%)`);
    plot($("#rg-trans", el), [{ z: f.transmat, x: names, y: names, type: "heatmap", zmin: 0, zmax: 1, colorscale: t.seq.map((c, i) => [i / (t.seq.length - 1), c]),
      texttemplate: "%{z:.3f}", textfont: { size: 10 }, hovertemplate: "from %{y} to %{x}: %{z:.4f}<extra></extra>", showscale: false }],
      baseLayout(t, { yaxis: { autorange: "reversed", title: { text: "from" } }, xaxis: { title: { text: "to" }, side: "top" }, hovermode: "closest", margin: { l: 90, r: 10, t: 40, b: 10 } }));
    const sel = $("#rg-state", el), prev = sel.value;
    sel.innerHTML = names.map((n, k) => `<option value="${k}">${n} ${esc(f.labels[k])}</option>`).join("");
    if (prev && Number(prev) < f.vol.length) sel.value = prev; else sel.value = String(f.vol.length - 1);
    durations(fs, K);
    ics(fs, Number(K));
    assets(fs, K);
  };
  const durations = (fs, K) => {
    const f = B.ksweep[fs].fits[K], k = Number($("#rg-state", el).value), t = theme();
    const d = (f.sojourns[String(k)] || []).filter((x) => x > 0);
    const p = f.transmat[k][k], dmax = Math.max(10, Math.min(120, Math.ceil(d.length ? Math.max(...d) : 40)));
    const counts = new Array(dmax).fill(0);
    d.forEach((x) => { if (x <= dmax) counts[x - 1]++; });
    const n = d.length || 1;
    const xs = Array.from({ length: dmax }, (_, i) => i + 1);
    plot($("#rg-dur", el), [
      { x: xs, y: counts.map((c) => c / n), type: "bar", name: `observed spells (${d.length})`, marker: { color: t.s[0] }, hovertemplate: "%{x} days: %{y:.1%}<extra></extra>" },
      { x: xs, y: H.durationPmf(p, dmax), type: "scatter", mode: "lines", name: "geometric", line: { color: t.s[1], width: 2 }, hovertemplate: "%{y:.1%}<extra></extra>" }],
    baseLayout(t, { xaxis: { title: { text: "spell length, trading days" } }, yaxis: { tickformat: ".0%" }, bargap: 0.15, hovermode: "closest" }));
  };
  const ics = (fs, K) => {
    const t = theme(), rows = (B.model_selection.final || []).filter((r) => r.feature_set === fs);
    if (!rows.length) return;
    const ks = rows.map((r) => r.K);
    plot($("#rg-ic", el), [
      { x: ks, y: rows.map((r) => r.bic), name: "BIC", type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 2 }, marker: { size: 8 } },
      { x: ks, y: rows.map((r) => r.aic), name: "AIC", type: "scatter", mode: "lines+markers", line: { color: t.s[1], width: 2 }, marker: { size: 8 } }],
    baseLayout(t, { xaxis: { dtick: 1, title: { text: "states K" } }, shapes: [{ type: "line", x0: K, x1: K, yref: "paper", y0: 0, y1: 1, line: { color: t.axis, width: 1 } }] }));
    plot($("#rg-oos", el), [
      { x: ks, y: rows.map((r) => r.oos_wf_ll_per_day), name: "walk-forward", type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 2 }, marker: { size: 8 } },
      { x: ks, y: rows.map((r) => r.oos_fixed_ll_per_day), name: "fixed parameters", type: "scatter", mode: "lines+markers", line: { color: t.s[1], width: 2 }, marker: { size: 8 } }],
    baseLayout(t, { xaxis: { dtick: 1, title: { text: "states K" } }, shapes: [{ type: "line", x0: K, x1: K, yref: "paper", y0: 0, y1: 1, line: { color: t.axis, width: 1 } }] }));
  };
  const assets = (fs, K) => {
    const sid = `${fs}-G${K}`, st = B.current && B.current[sid], box = $("#rg-assets", el);
    if (!st) { box.innerHTML = `<p class="note" style="margin-top:14px">Asset performance and correlations by regime are computed for the four pre-registered models (${Object.keys(B.current || {}).join(", ")}). Pick one of them to see them.</p>`; return; }
    box.innerHTML = `<div class="grid g2" style="margin-top:14px">
      <div class="card"><h3>Asset performance by regime (${esc(sid)})</h3>
        <div class="controls"><label>Weights <select id="rg-aw"><option value="smoothed">smoothed (description)</option><option value="realtime">real-time filter, next-day returns</option></select></label>
        <label>Measure <select id="rg-am"><option value="mean_ann_pct">mean, % a year</option><option value="vol_ann_pct">volatility, % a year</option><option value="sharpe_like">mean / volatility</option></select></label></div>
        <div id="rg-perf" class="chart tall"></div></div>
      <div class="card"><h3>Correlations within a regime</h3><div class="controls"><label>State <select id="rg-cs">${st.labels.map((l, k) => `<option value="${k}">S${k} ${esc(l.label)}</option>`).join("")}</select></label></div>
        <div id="rg-corr" class="chart tall"></div></div></div>`;
    const draw = () => {
      const t = theme(), w = $("#rg-aw", box).value, meas = $("#rg-am", box).value;
      const perf = w === "smoothed" ? st.asset_performance_smoothed : st.asset_performance_realtime_next_day;
      const states = Object.keys(perf), assetsList = Object.keys(perf[states[0]] || {});
      const z = assetsList.map((a) => states.map((k) => (perf[k][a] ? perf[k][a][meas] : null)));
      const flat = z.flat().filter((v) => v != null), m = Math.max(...flat.map(Math.abs));
      const div = meas !== "vol_ann_pct";
      plot($("#rg-perf", box), [{ z, x: states.map((k) => `S${k}`), y: assetsList, type: "heatmap", zmin: div ? -m : 0, zmax: m,
        colorscale: div ? [[0, t.divNeg], [0.5, t.divMid], [1, t.divPos]] : t.seq.map((c, i) => [i / (t.seq.length - 1), c]),
        texttemplate: "%{z:.1f}", textfont: { size: 9 }, hovertemplate: "%{y} in %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 10 } }],
      baseLayout(t, { yaxis: { autorange: "reversed" }, hovermode: "closest", margin: { l: 50, r: 10, t: 10, b: 30 } }));
      const k = $("#rg-cs", box).value, C = st.correlations_smoothed[k], names = st.correlations_smoothed.assets;
      if (C && C.length) plot($("#rg-corr", box), [{ z: C, x: names, y: names, type: "heatmap", zmin: -1, zmax: 1, colorscale: [[0, t.divNeg], [0.5, t.divMid], [1, t.divPos]],
        texttemplate: "%{z:.2f}", textfont: { size: 9 }, hovertemplate: "%{y} vs %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 10 } }],
      baseLayout(t, { yaxis: { autorange: "reversed" }, hovermode: "closest", margin: { l: 50, r: 10, t: 10, b: 50 } }));
    };
    ["#rg-aw", "#rg-am", "#rg-cs"].forEach((s) => $(s, box).addEventListener("change", draw));
    live(draw);
  };
  ["#rg-fs", "#rg-view"].forEach((s) => $(s, el).addEventListener("change", render));
  kin.addEventListener("input", render);
  $("#rg-state", el).addEventListener("change", () => durations($("#rg-fs", el).value, String(kin.value)));
  live(render);
}

// -------------------------------------------------------------------------------------------------- replay
function buildReplay(el) {
  const ids = Object.keys(B.realtime || {});
  el.innerHTML = `
    <div class="controls">
      <label>Model <select id="rp-spec">${ids.map((s) => `<option value="${s}">${esc(specLabel(s))}</option>`).join("")}</select></label>
      <label>Date <input id="rp-d" class="wide" type="range" min="0" value="0"><span id="rp-dv" class="kbd"></span></label>
      <button class="btn primary" id="rp-play">Play</button>
    </div>
    <div class="card"><h3>What the model knew then vs what it says with hindsight</h3><div id="rp-chart" class="chart tall"></div>
      <p class="note">Real-time: filtered probability with parameters re-estimated monthly on past data. Hindsight: smoothed probability from one fit on 1993-2026 data - it uses the future, which is why it switches earlier and more cleanly.</p></div>
    <div class="grid g2" style="margin-top:14px"><div class="card"><h3 id="rp-h1">Real-time regime probabilities</h3><div id="rp-bars"></div></div>
      <div class="card"><h3>Parameters in force on that day</h3><div id="rp-fit"></div></div></div>`;
  let timer = null, weekly = [];
  const setup = () => {
    const rt = B.realtime[$("#rp-spec", el).value];
    weekly = []; let last = "";
    rt.dates.forEach((d, i) => { const wk = d.slice(0, 8) + (Number(d.slice(8)) < 15 ? "a" : "b"); if (wk !== last) { weekly.push(i); last = wk; } });
    const s = $("#rp-d", el); s.max = String(weekly.length - 1); if (Number(s.value) > weekly.length - 1) s.value = String(weekly.length - 1);
    if (!s.dataset.init) { s.value = String(Math.floor(weekly.length * 0.55)); s.dataset.init = "1"; }
  };
  const render = () => {
    const sid = $("#rp-spec", el).value, rt = B.realtime[sid], t = theme();
    const i = weekly[Number($("#rp-d", el).value)] ?? rt.dates.length - 1, date = rt.dates[i];
    $("#rp-dv", el).textContent = ` ${date}`;
    const [fs, K] = sid.split("-G");
    const ks = B.ksweep && B.ksweep[fs] && B.ksweep[fs].fits[K];
    const traces = [{ x: rt.dates.slice(0, i + 1), y: milli(rt.stress.slice(0, i + 1)), name: "real-time (filtered, walk-forward)", type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.6 }, hovertemplate: "%{y:.0%}" }];
    if (ks) {
      const n = B.ksweep[fs].dates.length;
      const hs = Array.from({ length: n }, (_, j) => ks.smoothed.reduce((s, arr, k) => s + (ks.stress_mask[k] ? arr[j] / 1000 : 0), 0));
      traces.push({ x: B.ksweep[fs].dates, y: hs, name: "hindsight (smoothed, full sample)", type: "scatter", mode: "lines", line: { color: t.s[1], width: 1.2 }, hovertemplate: "%{y:.0%}" });
    }
    const shapes = episodeShapes(t, `daily-${sid}`).concat([{ type: "line", x0: date, x1: date, yref: "paper", y0: 0, y1: 1, line: { color: t.ink, width: 1 } }]);
    plot($("#rp-chart", el), traces, baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%", title: { text: "stress probability" } }, xaxis: { range: [rt.dates[0], rt.dates[rt.dates.length - 1]] }, shapes }));
    const fit = rt.fits[rt.fit_id[i]];
    const probs = rt.probs.map((a) => a[i] / 1000);
    $("#rp-h1", el).textContent = `Real-time regime probabilities on ${date}`;
    $("#rp-bars", el).innerHTML = `<div class="bars">${probs.map((p, k) => `<div class="bar"><span><span class="swatch" style="background:${bandColour(t, fit.eq_vol_ann[k])}"></span>S${k} <span class="note">(${fmt(fit.eq_vol_ann[k], 0)}% vol)</span></span><span class="track"><span class="fill" style="display:block;width:${(100 * p).toFixed(1)}%;background:${bandColour(t, fit.eq_vol_ann[k])}"></span></span><span class="v">${fmtPct(p, 0)}</span></div>`).join("")}</div>
      <p class="note">Stress probability ${fmtPct(rt.stress[i] / 1000, 0)}.</p>`;
    $("#rp-fit", el).innerHTML = `<p class="note">Estimated on data up to ${esc(fit.date)} (re-estimated on the first trading day of each month).</p>` +
      table(["State", "Vol, % a year", "Mean, % a year", "Stay prob.", "Stress"], fit.eq_vol_ann.map((v, k) => [`S${k}`, fmt(v, 1), fmt(fit.eq_mean_ann[k], 1), fmt(fit.persistence[k], 4), fit.stress_mask[k] ? "yes" : ""]), [1, 2, 3]);
  };
  $("#rp-spec", el).addEventListener("change", () => { setup(); render(); });
  $("#rp-d", el).addEventListener("input", render);
  $("#rp-play", el).addEventListener("click", (ev) => {
    if (timer) { clearInterval(timer); timer = null; ev.target.textContent = "Play"; return; }
    ev.target.textContent = "Pause";
    timer = setInterval(() => { const s = $("#rp-d", el); if (Number(s.value) >= Number(s.max)) { clearInterval(timer); timer = null; ev.target.textContent = "Play"; return; } s.value = String(Number(s.value) + 1); render(); }, 120);
  });
  setup();
  live(render);
}

// ----------------------------------------------------------------------------------------------- portfolio
function statsWeekly(r) {
  const n = r.length; if (!n) return {};
  let w = 1, peak = 1, mdd = 0; const wealth = [];
  r.forEach((x) => { w *= 1 + x; peak = Math.max(peak, w); mdd = Math.min(mdd, w / peak - 1); wealth.push(w); });
  const mean = r.reduce((s, x) => s + x, 0) / n, sd = Math.sqrt(r.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1));
  return { cagr: Math.pow(w, 52 / n) - 1, vol: sd * Math.sqrt(52), sharpe: (mean / sd) * Math.sqrt(52), mdd, wealth };
}
function buildPortfolio(el) {
  const blocks = Object.keys((B.E3 && B.E3.blocks) || {});
  const prim = B.E3 && B.E3.primary_block;
  el.innerHTML = `
    <div class="controls">
      <label>Experiment <select id="pf-b">${blocks.map((b) => `<option value="${b}" ${b === prim ? "selected" : ""}>${esc(b)}${b === prim ? " (primary)" : ""}</option>`).join("")}</select></label>
      <label>Cost per unit turnover <input id="pf-c" type="range" min="0" max="50" step="1" value="5"><span id="pf-cv" class="kbd"></span></label>
    </div>
    <div class="grid g2"><div class="card"><h3>Growth of 1 (log scale, net of costs)</h3><div id="pf-w" class="chart tall"></div></div>
      <div class="card"><h3>Drawdown</h3><div id="pf-dd" class="chart tall"></div></div></div>
    <div class="card" style="margin-top:14px"><h3>Strategies at the chosen cost (weekly figures)</h3><div id="pf-t"></div>
      <p class="note">Weekly net returns at 5 and 20 bp are interpolated linearly in the cost (exact day by day, approximate after weekly compounding). The official daily statistics and tests (Sharpe of returns in excess of cash) are below.</p></div>
    <div class="grid g2" style="margin-top:14px"><div class="card"><h3>Official results (daily, excess of cash)</h3><div id="pf-off"></div></div>
      <div class="card"><h3>Sharpe ratio differences (stationary bootstrap)</h3><div id="pf-tests"></div></div></div>`;
  const render = () => {
    const b = $("#pf-b", el).value, c = Number($("#pf-c", el).value), blk = B.E3.blocks[b], t = theme();
    $("#pf-cv", el).textContent = ` ${c} bp`;
    const wk = blk.weeks || [];
    const names = STRATS.filter((s) => blk.weekly_net && blk.weekly_net[s]);
    const series = {};
    for (const s of names) {
      const base = blk.weekly_net[s], high = blk.weekly_net[`${s}|high`] || base;
      series[s] = base.map((x, i) => x + ((c - 5) / 15) * (high[i] - x));
    }
    const st = Object.fromEntries(names.map((s) => [s, statsWeekly(series[s])]));
    const col = (s) => t.s[STRATS.indexOf(s)];
    plot($("#pf-w", el), names.map((s) => ({ x: wk, y: st[s].wealth, name: s, type: "scatter", mode: "lines", line: { color: col(s), width: s.startsWith("R-") ? 2 : 1.4 }, hovertemplate: "%{y:.2f}" })),
      baseLayout(t, { yaxis: { type: "log" } }));
    plot($("#pf-dd", el), names.map((s) => { let w = 1, p = 1; return { x: wk, y: series[s].map((x) => { w *= 1 + x; p = Math.max(p, w); return w / p - 1; }), name: s, type: "scatter", mode: "lines", line: { color: col(s), width: s.startsWith("R-") ? 1.8 : 1.1 }, hovertemplate: "%{y:.0%}" }; }),
      baseLayout(t, { yaxis: { tickformat: ".0%" } }));
    $("#pf-t", el).innerHTML = table(["Strategy", "", "CAGR", "Volatility", "Sharpe (raw)", "Max drawdown"],
      names.map((s) => [`<span class="swatch" style="background:${col(s)}"></span>${s}`, `<span class="note">${esc(STRAT_INFO[s])}</span>`, fmtPct(st[s].cagr, 1), fmtPct(st[s].vol, 1), fmt(st[s].sharpe, 2), fmtPct(st[s].mdd, 1)]), [2, 3, 4, 5]);
    const S = blk.summary;
    $("#pf-off", el).innerHTML = table(["Strategy", "Sharpe base", "Sharpe high", "CAGR base", "Max DD", "Turnover / yr", "Cost / yr"],
      names.map((s) => { const a = S[`${s}|base`] || {}, h = S[`${s}|high`] || {}; return [s, fmt(a.sharpe_excess, 2), fmt(h.sharpe_excess, 2), fmtPct(a.cagr, 1), fmtPct(a.max_drawdown, 1), fmt(a.turnover_ann, 1), `${fmt((a.cost_ann || 0) * 1e4, 0)} bp`]; }), [1, 2, 3, 4, 5, 6]);
    const tests = (B.E3.tests || []).filter((x) => x.block === b);
    $("#pf-tests", el).innerHTML = table(["Strategy", "vs", "Delta Sharpe", "90% interval", "p (one-sided)", "Holm (primary)"],
      tests.map((x) => [x.strategy, x.benchmark, fmt(x.diff, 3), `${fmt(x.ci90[0], 2)} to ${fmt(x.ci90[1], 2)}`, fmt(x.p, 3), x.p_holm_primary != null ? fmt(x.p_holm_primary, 3) : ""]), [2, 4, 5]);
  };
  $("#pf-b", el).addEventListener("change", render);
  $("#pf-c", el).addEventListener("input", render);
  live(render);
}

// --------------------------------------------------------------------------------------------- experiments
function buildExperiments(el) {
  const sec = (id, title, body) => `<div class="card" style="margin-top:14px" id="${id}"><h3>${title}</h3>${body}</div>`;
  el.innerHTML = `<p class="note">Every pre-registered test is listed, whether it passed or not. Hypotheses, models and decision rules: <a href="https://github.com/RasmusCodes/market-regime-oracle/blob/main/docs/PREREGISTRATION.md">docs/PREREGISTRATION.md</a>. Downloads: <a href="https://github.com/RasmusCodes/market-regime-oracle/tree/main/results/exports">results/exports</a> (JSON and CSV).</p>` +
    sec("ex-q1", "Q1 · Do regimes persist?", `<div id="ex-q1t"></div><details><summary>Spell lengths vs the geometric law</summary><div id="ex-q1s"></div></details>`) +
    sec("ex-q2", "Q2 · Can regime probabilities predict realised volatility?", `<div class="controls"><label>Horizon <select id="ex-h"><option>1</option><option selected>5</option><option>21</option></select> days</label><label>Panel <select id="ex-p"><option value="daily">SPY 2013-2026</option><option value="french">US market 1995-2026</option></select></label></div><div id="ex-q2c" class="chart"></div><div id="ex-q2t"></div>`) +
    sec("ex-q4", "Q4 · How stable are regimes across estimation windows?", `<div class="controls"><label>Windows <select id="ex-w"></select></label></div><div class="grid g2"><div id="ex-q4a" class="chart short"></div><div id="ex-q4b" class="chart short"></div></div>`) +
    sec("ex-q5", "Q5 · Crises: seen before or only after?", `<div class="controls"><label>Model <select id="ex-c"></select></label></div><div id="ex-q5t"></div><div id="ex-q5c" class="chart short"></div>`) +
    sec("ex-bayes", "Bayesian parameter uncertainty (Gibbs sampler)", `<div id="ex-bt"></div><div id="ex-bc" class="chart"></div>`) +
    sec("ex-dis", "Model disagreement", `<div id="ex-dc" class="chart"></div><div id="ex-dt"></div>`) +
    sec("ex-chg", "Has the transition matrix changed?", `<div class="grid g2"><div id="ex-ca" class="chart"></div><div id="ex-cb" class="chart"></div></div><div id="ex-ct"></div>`) +
    sec("ex-syn", "Checks with known answers", `<div id="ex-syn-t"></div>`);
  // Q1
  if (B.E1) {
    $("#ex-q1t", el).innerHTML = table(["Features", "States", "Benchmark", "Gain, nats/day", "HAC t", "p (Holm)", "Primary"],
      B.E1.tests.map((r) => [r.feature_set, r.K, r.benchmark.replace("_", " "), fmt(r.mean_ll_gain_per_day, 4), fmt(r.t_hac, 2), fmt(r.p_holm ?? r.p_one_sided, 4), r.primary ? "yes" : ""]), [1, 3, 4, 5]);
    $("#ex-q1s", el).innerHTML = table(["Features", "State", "Vol", "Stay prob.", "Model mean stay", "Observed spells", "Mean spell", "CV", "CV if geometric", "chi2 p"],
      B.E1.sojourns.map((r) => [r.feature_set, r.state, fmt(r.eq_vol_ann, 0), fmt(r.p_stay, 4), fmt(r.expected_duration_model, 1), r.n_spells, fmt(r.mean_spell, 1), fmt(r.cv, 2), fmt(r.cv_geometric, 2), fmt(r.chi2_p, 3)]), [2, 3, 4, 5, 6, 7, 8, 9]);
  }
  // Q2
  const q2 = () => {
    if (!B.E2) return;
    const h = Number($("#ex-h", el).value), panel = $("#ex-p", el).value, t = theme();
    const L = B.E2.losses.filter((r) => r.h === h && r.panel === panel).sort((a, b) => a.qlike - b.qlike);
    plot($("#ex-q2c", el), [{ x: L.map((r) => r.qlike), y: L.map((r) => r.model), type: "bar", orientation: "h", marker: { color: L.map((r) => (r.model.startsWith("HMM") ? t.s[0] : t.axis)) }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
      baseLayout(t, { yaxis: { autorange: "reversed" }, xaxis: { title: { text: "mean QLIKE loss (lower is better)" } }, hovermode: "closest", showlegend: false, margin: { l: 120 } }));
    const T = B.E2.tests.filter((r) => r.h === h && r.panel === panel);
    const prim = (B.E2.primary || []).filter((r) => r.h === h);
    $("#ex-q2t", el).innerHTML = (prim.length && panel === "daily" ? `<p>${prim.map((r) => `${pill(r.p_holm < 0.05 && r.mean_qlike_diff < 0, `${r.model} vs EWMA: Holm p ${fmt(r.p_holm, 3)}`)}`).join(" ")}</p>` : "") +
      table(["HMM model", "Benchmark", "QLIKE difference", "DM statistic", "p (two-sided)"], T.map((r) => [r.model, r.benchmark, fmt(r.mean_diff, 4), fmt(r.dm, 2), fmt(r.p, 4)]), [2, 3, 4]) +
      `<p class="note">Negative differences mean the HMM forecast was better. Encompassing (log RV on log HAR and log HMM): ${(B.E2.encompassing || []).filter((r) => r.h === h && r.panel === panel).map((r) => `${r.model} t = ${fmt(r.t_c, 2)}`).join(", ")}.</p>`;
  };
  if (B.E2) { ["#ex-h", "#ex-p"].forEach((s) => $(s, el).addEventListener("change", q2)); live(q2); }
  // Q4
  if (B.E4) {
    const sel = $("#ex-w", el); sel.innerHTML = Object.keys(B.E4.windows).map((k) => `<option>${k}</option>`).join("");
    const q4 = () => {
      const k = sel.value, W = B.E4.windows[k], t = theme(), x = W.map((w) => `${w.start.slice(0, 4)}-${w.end.slice(0, 4)}`);
      plot($("#ex-q4a", el), [{ x, y: W.map((w) => w.k_bic), type: "scatter", mode: "markers", marker: { color: t.s[0], size: 9 }, name: "BIC-selected states", hovertemplate: "%{x}: %{y}<extra></extra>" }],
        baseLayout(t, { yaxis: { dtick: 1, title: { text: "states chosen by BIC" } }, hovermode: "closest", showlegend: false }));
      const A = (B.E4.ari[k] || []).filter((r) => r.b !== "full-sample");
      plot($("#ex-q4b", el), [{ x: A.map((r) => r.b.slice(0, 4) + "-" + r.b.split("..")[1].slice(0, 4)), y: A.map((r) => r.ari), type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 2 }, marker: { size: 8 }, name: "ARI", hovertemplate: "%{y:.2f}<extra></extra>" }],
        baseLayout(t, { yaxis: { range: [-0.05, 1], title: { text: "adjusted Rand index vs previous window" } }, showlegend: false }));
    };
    sel.addEventListener("change", q4); live(q4);
  }
  // Q5
  if (B.E5) {
    const sel = $("#ex-c", el); sel.innerHTML = Object.keys(B.E5.timing).map((k) => `<option>${k}</option>`).join("");
    const q5 = () => {
      const k = sel.value, t = theme();
      const rows = B.E5.timing[k] || [];
      const ant = (B.E5.anticipation && B.E5.anticipation[k]) || [];
      $("#ex-q5t", el).innerHTML = table(["Signal", "Episodes", "On by the peak (from off)", "Already on", "Never on", "Median days vs peak", "Median days vs -10%"],
        ant.map((a) => [a.signal.replace(/_/g, " "), a.episodes, a.anticipated, a.already_on, a.never_on, fmt(a.median_days_vs_peak, 0), fmt(a.median_days_vs_breach10, 0)]), [1, 2, 3, 4, 5, 6]) +
        `<details><summary>Episode by episode</summary>${table(["Peak", "Trough", "Depth", "Signal", "First on", "Days vs peak", "Days vs -10%"], rows.map((r) => [r.peak, r.trough, fmtPct(r.depth, 0), r.signal.replace(/_/g, " "), r.first_on || "never", r.days_vs_peak ?? "", r.days_vs_breach10 ?? ""]), [2, 5, 6])}</details>`;
      const auc = B.E5.auc[k] || {};
      const names = Object.keys(auc);
      plot($("#ex-q5c", el), [{ x: names.map((n) => auc[n].auc), y: names, type: "scatter", mode: "markers", marker: { color: t.s[0], size: 10 },
        error_x: { type: "data", symmetric: false, array: names.map((n) => auc[n].ci90[1] - auc[n].auc), arrayminus: names.map((n) => auc[n].auc - auc[n].ci90[0]), color: t.s[0], thickness: 1.5 },
        hovertemplate: "%{y}: AUC %{x:.3f}<extra></extra>" }],
      baseLayout(t, { xaxis: { range: [0.3, 1], title: { text: "AUC for 'a 10% fall within 63 days' (90% block-bootstrap interval)" } }, hovermode: "closest", showlegend: false, margin: { l: 150 },
        shapes: [{ type: "line", x0: 0.5, x1: 0.5, yref: "paper", y0: 0, y1: 1, line: { color: t.axis, width: 1 } }] }));
    };
    sel.addEventListener("change", q5); live(q5);
  }
  // Bayesian
  if (B.adv_bayes) {
    const S = B.adv_bayes.summary.filter((r) => r.param.startsWith("A[") ? r.param.match(/A\[(\d+),\1\]/) : r.param.startsWith("duration") || r.param.startsWith("sd[") && r.param.endsWith(",0]"));
    $("#ex-bt", el).innerHTML = `<p class="note">${esc(B.adv_bayes.spec.id)}: ${B.adv_bayes.n_draws} draws from ${B.adv_bayes.settings.n_chains} chains (semi-conjugate priors; states ordered by equity volatility).</p>` +
      table(["Parameter", "Posterior mean", "5%", "95%", "R-hat", "ESS"], S.map((r) => [r.param.replace("sd[", "daily sd[").replace(",0]", "]"), fmt(r.mean, 4), fmt(r.q05, 4), fmt(r.q95, 4), fmt(r.rhat, 3), fmt(r.ess, 0)]), [1, 2, 3, 4, 5]);
    live(() => {
      const t = theme(), fb = B.adv_bayes.filtered_bands, K = fb.q50.length, k = K - 1;
      plot($("#ex-bc", el), [
        { x: fb.dates, y: milli(fb.q95[k]), type: "scatter", mode: "lines", line: { width: 0, color: t.s[0] }, showlegend: false, hoverinfo: "skip" },
        { x: fb.dates, y: milli(fb.q05[k]), type: "scatter", mode: "lines", fill: "tonexty", fillcolor: "rgba(42,120,214,0.18)", line: { width: 0, color: t.s[0] }, name: "5-95% across posterior draws", hoverinfo: "skip" },
        { x: fb.dates, y: milli(fb.q50[k]), type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.6 }, name: `median Pr(most volatile state)`, hovertemplate: "%{y:.0%}" }],
      baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" } }));
    });
  }
  // disagreement
  if (B.adv_disagreement) {
    const D = B.adv_disagreement;
    live(() => {
      const t = theme(), mean = milli(D.mean), sd = milli(D.sd);
      plot($("#ex-dc", el), [
        { x: D.dates, y: mean.map((m, i) => Math.min(1, m + sd[i])), type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x: D.dates, y: mean.map((m, i) => Math.max(0, m - sd[i])), type: "scatter", mode: "lines", fill: "tonexty", fillcolor: "rgba(42,120,214,0.18)", line: { width: 0 }, name: "+/- 1 sd across models", hoverinfo: "skip" },
        { x: D.dates, y: mean, type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.6 }, name: "mean stress probability", hovertemplate: "%{y:.0%}" }],
      baseLayout(t, { yaxis: { range: [0, 1], tickformat: ".0%" } }));
    });
    $("#ex-dt", el).innerHTML = `<p class="note">${D.models.length} specifications, weekly, test period. Days on which all models agree on stress vs no stress: ${fmtPct(D.share_unanimous, 0)}.</p>` +
      table(["Model", "Agreement with the majority call"], D.models.map((m) => [m, fmtPct(D.agreement_with_majority[m], 1)]), [1]);
  }
  // change detection
  if (B.adv_change) {
    const C = B.adv_change;
    live(() => {
      const t = theme(), R = C.rolling, K = R.persistence[0].length;
      plot($("#ex-ca", el), Array.from({ length: K }, (_, k) => ({ x: R.dates, y: R.persistence.map((r) => r[k]), type: "scatter", mode: "lines", name: `S${k}`, line: { color: t.s[k % 8], width: 1.5 }, hovertemplate: "%{y:.3f}" })),
        baseLayout(t, { yaxis: { title: { text: "stay probability, trailing 5 years" } } }));
      const sc = C.scan;
      plot($("#ex-cb", el), [{ x: sc.dates, y: sc.lr, type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 1.6 }, marker: { size: 7 }, name: "LR statistic", hovertemplate: "%{x}: %{y:.1f}<extra></extra>" }],
        baseLayout(t, { yaxis: { title: { text: "LR statistic for a break at this date" } }, showlegend: false, hovermode: "closest",
          shapes: sc.boot_sup_quantiles ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: sc.boot_sup_quantiles["0.95"], y1: sc.boot_sup_quantiles["0.95"], line: { color: t.axis, width: 1 } }] : [] }));
    });
    $("#ex-ct", el).innerHTML = `<p class="note">Scan: largest LR ${fmt(C.scan.sup_lr, 1)} at ${esc(C.scan.argmax)}; parametric-bootstrap p-value of the maximum ${fmt(C.scan.p_boot, 3)} (${C.scan.n_boot} replications; the horizontal line is the bootstrap 95% point of the maximum).</p>` +
      table(["Pre-specified break", "LR", "df", "p (chi-square)"], Object.entries(C.prespecified_breaks).map(([d, r]) => [d, fmt(r.lr, 1), r.df, fmt(r.p_chi2, 4)]), [1, 2, 3]);
  }
  if (B.adv_synthetic || B.adv_fixed_lag) {
    const S = B.adv_synthetic, F = B.adv_fixed_lag;
    $("#ex-syn-t", el).innerHTML = (S ? `<p>On a synthetic panel with three known regimes: BIC picks ${S.selected_by_bic} states and out-of-sample likelihood ${S.selected_by_oos}; the real-time filter classifies ${fmtPct(S.accuracy_filtered_realtime, 0)} of days correctly (hindsight smoothing ${fmtPct(S.accuracy_smoothed_fullsample, 0)}); it detected ${S.crisis_spells_detected} of ${S.crisis_spells} true crisis spells, with a median delay of ${fmt(S.median_detection_delay_days, 0)} days.</p>` : "") +
      (F ? table(["Days of hindsight (L)", "Agreement with full smoothing (real data)", "Accuracy vs truth (synthetic)", "False alarms (synthetic)"], F.real.map((r, i) => [r.lag, fmtPct(r.call_agreement_vs_smoothed, 1), fmtPct(F.synthetic[i].accuracy_crisis_state, 1), fmtPct(F.synthetic[i].false_alarm, 1)]), [1, 2, 3]) : "");
  }
}

// ------------------------------------------------------------------------------------------------ math lab
function buildMath(el) {
  el.innerHTML = `
    <p class="note">Everything on this tab is computed live in your browser by <span class="kbd">web/js/hmm.js</span>, a line-by-line port of the Python engine that matches it to machine precision (29 reference checks). The derivations are in the <a href="https://github.com/RasmusCodes/market-regime-oracle/tree/main/docs/tutorial">tutorial</a>.</p>
    <div class="card"><h3>1 · A Markov chain</h3>
      <div class="controls"><label>Stay in calm <input id="mk-0" type="range" min="0.5" max="0.995" step="0.005" value="0.97"></label>
        <label>Stay in normal <input id="mk-1" type="range" min="0.5" max="0.995" step="0.005" value="0.92"></label>
        <label>Stay in stress <input id="mk-2" type="range" min="0.5" max="0.995" step="0.005" value="0.85"></label></div>
      <div class="grid g2"><div id="mk-conv" class="chart short"></div><div id="mk-info"></div></div>
      <div class="math">p(t+1) = p(t) P          pi = pi P, sum(pi) = 1          E[stay in i] = 1 / (1 - P_ii)</div></div>
    <div class="card" style="margin-top:14px"><h3>2 · A hidden Markov model: filter, smoother, Viterbi</h3>
      <div class="controls"><label>States <select id="hm-k"><option>2</option><option selected>3</option></select></label>
        <label>Persistence <input id="hm-p" type="range" min="0.80" max="0.995" step="0.005" value="0.97"></label>
        <label>Crisis vol x <input id="hm-v" type="range" min="1.5" max="6" step="0.5" value="3.5"></label>
        <label>Days <select id="hm-t"><option>250</option><option>500</option><option selected>1000</option><option>2500</option></select></label>
        <label>Seed <input id="hm-s" type="number" min="1" max="9999" step="1" value="7" style="width:70px"></label>
        <button class="btn primary" id="hm-sim">Simulate</button></div>
      <div id="hm-x" class="chart short"></div><div id="hm-p1" class="chart"></div>
      <div class="grid g2"><div id="hm-alpha" class="chart short"></div><div id="hm-beta" class="chart short"></div></div>
      <p class="note" id="hm-note"></p></div>
    <div class="card" style="margin-top:14px"><h3>3 · Baum-Welch: learning the parameters</h3>
      <div class="controls"><button class="btn primary" id="em-run">Fit by EM from a rough start</button><span class="note" id="em-st"></span></div>
      <div class="grid g2"><div id="em-ll" class="chart short"></div><div id="em-tab"></div></div>
      <div class="math">E-step: gamma_t(k), xi_t(i,j) by forward-backward      M-step: A_ij = sum xi / sum gamma,  mu_k, sigma_k^2 = weighted moments</div></div>`;
  // Markov chain
  const mk = () => {
    const t = theme(), s = [0, 1, 2].map((i) => Number($(`#mk-${i}`, el).value));
    const P = [[s[0], (1 - s[0]) * 0.8, (1 - s[0]) * 0.2], [(1 - s[1]) * 0.5, s[1], (1 - s[1]) * 0.5], [(1 - s[2]) * 0.3, (1 - s[2]) * 0.7, s[2]]];
    const pi = H.stationary(P), dur = H.expectedDurations(P), path = H.distributionPath(P, [0, 0, 1], 250), names = ["calm", "normal", "stress"];
    plot($("#mk-conv", el), names.map((n, k) => ({ y: path.map((p) => p[k]), name: n, type: "scatter", mode: "lines", line: { color: t.s[k], width: 2 }, hovertemplate: "%{y:.3f}" })),
      baseLayout(t, { xaxis: { title: { text: "days after starting in stress" } }, yaxis: { range: [0, 1] } }));
    $("#mk-info", el).innerHTML = table(["State", "Long-run share pi", "Expected stay, days"], names.map((n, k) => [n, fmtPct(pi[k], 1), fmt(dur[k], 1)]), [1, 2]) +
      `<p class="note">Transition matrix rows: ${P.map((r) => "[" + r.map((x) => x.toFixed(3)).join(", ") + "]").join(" ")}</p>`;
  };
  [0, 1, 2].forEach((i) => $(`#mk-${i}`, el).addEventListener("input", mk));
  live(mk);
  // HMM playground
  let sim = null, model = null;
  const makeModel = () => {
    const K = Number($("#hm-k", el).value), p = Number($("#hm-p", el).value), vr = Number($("#hm-v", el).value);
    const A = H.matrix(K, K, (1 - p) / (K - 1)); for (let k = 0; k < K; k++) A[k][k] = p;
    const mu = K === 2 ? [0.06, -0.2] : [0.06, 0.0, -0.25], base = 0.7;
    const v = K === 2 ? [base ** 2, (base * vr) ** 2] : [base ** 2, (base * Math.sqrt(vr)) ** 2, (base * vr) ** 2];
    return { A, pi: new Array(K).fill(1 / K), mu, v };
  };
  const hmm = () => {
    model = makeModel();
    sim = H.simulate(model, Number($("#hm-t", el).value), Number($("#hm-s", el).value));
    drawHmm();
  };
  const drawHmm = () => {
    if (!sim) return;
    const t = theme(), K = model.A.length, x = sim.x, idx = x.map((_, i) => i);
    const logb = H.logEmissions(x, model.mu, model.v), post = H.posterior(logb, model.A, model.pi), vit = H.viterbi(logb, model.A, model.pi);
    const hi = K - 1;
    plot($("#hm-x", el), [{ x: idx, y: x, type: "scatter", mode: "lines", line: { color: t.ink2, width: 0.8 }, name: "x_t", hovertemplate: "%{y:.2f}" },
      { x: idx, y: sim.s.map((s) => (s === hi ? Math.max(...x.map(Math.abs)) : null)), type: "bar", marker: { color: t.muted, opacity: 0.18 }, name: "true crisis state", hoverinfo: "skip" },
      { x: idx, y: sim.s.map((s) => (s === hi ? -Math.max(...x.map(Math.abs)) : null)), type: "bar", marker: { color: t.muted, opacity: 0.18 }, showlegend: false, hoverinfo: "skip" }],
    baseLayout(t, { barmode: "overlay", bargap: 0, yaxis: { title: { text: "simulated return" } } }));
    plot($("#hm-p1", el), [
      { x: idx, y: post.filtered.map((r) => r[hi]), name: "filtered Pr(crisis | x_1..x_t)", type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.3 }, hovertemplate: "%{y:.2f}" },
      { x: idx, y: post.gamma.map((r) => r[hi]), name: "smoothed Pr(crisis | all data)", type: "scatter", mode: "lines", line: { color: t.s[1], width: 1.6 }, hovertemplate: "%{y:.2f}" },
      { x: idx, y: vit.path.map((s) => (s === hi ? 1.04 : null)), name: "Viterbi path = crisis", type: "scatter", mode: "markers", marker: { color: t.s[2], size: 4, symbol: "square" }, hoverinfo: "skip" }],
    baseLayout(t, { yaxis: { range: [-0.02, 1.08] } }));
    plot($("#hm-alpha", el), [{ z: Array.from({ length: K }, (_, k) => post.filtered.map((r) => r[k])), x: idx, y: Array.from({ length: K }, (_, k) => `S${k}`), type: "heatmap", zmin: 0, zmax: 1,
      colorscale: t.seq.map((c, i) => [i / (t.seq.length - 1), c]), showscale: false, hovertemplate: "t=%{x} %{y}: %{z:.2f}<extra></extra>" }],
    baseLayout(t, { title: { text: "forward: filtered alpha_hat_t(k)", font: { size: 12 } }, hovermode: "closest", margin: { t: 30, l: 40 } }));
    const lr = post.beta.map((r) => Math.log(r[hi] / r[0]));
    plot($("#hm-beta", el), [{ x: idx, y: lr, type: "scatter", mode: "lines", line: { color: t.s[6], width: 1.2 }, name: "log beta ratio", hovertemplate: "%{y:.2f}<extra></extra>" }],
      baseLayout(t, { title: { text: "backward: log beta_t(crisis) / beta_t(calm)", font: { size: 12 } }, showlegend: false, margin: { t: 30 } }));
    const accF = post.filtered.filter((r, i) => (r.indexOf(Math.max(...r)) === sim.s[i])).length / x.length;
    const accS = post.gamma.filter((r, i) => (r.indexOf(Math.max(...r)) === sim.s[i])).length / x.length;
    const accV = vit.path.filter((s, i) => s === sim.s[i]).length / x.length;
    $("#hm-note", el).textContent = `True states recovered: filtered ${fmtPct(accF, 0)}, smoothed ${fmtPct(accS, 0)}, Viterbi ${fmtPct(accV, 0)} of days. Log-likelihood ${post.loglik.toFixed(2)} = sum of log c_t.`;
  };
  ["#hm-k", "#hm-p", "#hm-v", "#hm-t", "#hm-s"].forEach((s) => $(s, el).addEventListener("change", hmm));
  $("#hm-sim", el).addEventListener("click", () => { $("#hm-s", el).value = String(1 + Math.floor(Math.random() * 9999)); hmm(); });
  hmm();
  live(drawHmm);
  // EM
  $("#em-run", el).addEventListener("click", async () => {
    if (!sim) return;
    const t = theme(), K = model.A.length, init = H.defaultInit(sim.x, K, 0.8), ll = [];
    const btn = $("#em-run", el); btn.disabled = true;
    const tab = (fit) => table(["State", "mu (true)", "mu (EM)", "sigma (true)", "sigma (EM)", "stay (true)", "stay (EM)"],
      Array.from({ length: K }, (_, k) => [`S${k}`, fmt(model.mu[k], 3), fmt(fit.mu[k], 3), fmt(Math.sqrt(model.v[k]), 3), fmt(Math.sqrt(fit.v[k]), 3), fmt(model.A[k][k], 3), fmt(fit.A[k][k], 3)]), [1, 2, 3, 4, 5, 6]);
    let it = 0, state = init;
    const step = () => {
      const r = H.baumWelch(sim.x, state, 1, 1e-6);
      // order states by variance so labels line up with the truth
      const ord = r.v.map((v, k) => [v, k]).sort((a, b) => a[0] - b[0]).map((p) => p[1]);
      state = { A: ord.map((i) => ord.map((j) => r.A[i][j])), pi: ord.map((i) => r.pi[i]), mu: ord.map((i) => r.mu[i]), v: ord.map((i) => r.v[i]) };
      ll.push(r.history[0]); it++;
      plot($("#em-ll", el), [{ y: ll, x: ll.map((_, i) => i + 1), type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 2 }, marker: { size: 6 }, hovertemplate: "iteration %{x}: %{y:.2f}<extra></extra>" }],
        baseLayout(t, { xaxis: { title: { text: "EM iteration" } }, yaxis: { title: { text: "log-likelihood" } }, showlegend: false }));
      $("#em-tab", el).innerHTML = tab(state);
      $("#em-st", el).textContent = ` iteration ${it}`;
      const moving = ll.length < 3 || Math.abs(ll[ll.length - 1] - ll[ll.length - 2]) > 1e-6 * Math.abs(ll[ll.length - 1]);
      if (it < 300 && moving) { setTimeout(step, 30); return; }
      btn.disabled = false;
      const worst = ll.slice(1).reduce((m, v, i) => Math.min(m, v - ll[i]), Infinity);
      $("#em-st", el).textContent = ` ${moving ? `stopped at the ${it}-iteration cap` : `converged after ${it} iterations`}; ` +
        (worst >= -1e-8 ? "the log-likelihood never decreased" : `largest decrease ${worst.toExponential(1)} (round-off)`);
    };
    step();
  });
}

// ------------------------------------------------------------------------------------------------- data tab
function buildData(el) {
  const P = (B.data && B.data.provenance) || [];
  el.innerHTML = `<div class="card"><h3>Sources and point-in-time rules</h3>
    ${table(["Series", "Source", "Licence class", "Known on", "First", "Last", "Fetched (UTC)", "SHA-256"], P.map((p) => [`${esc(p.series)}<br><span class="note">${esc(p.name || "")}</span>`, `${esc(p.source)} <span class="kbd">${esc(p.symbol)}</span>`, esc(p.license), esc((B.data.rules || {})[p.availability_rule] || p.availability_rule), p.first, p.last, esc((p.fetched_at || "").replace("+00:00", "")), `<span class="kbd">${esc((p.sha256 || "").slice(0, 12))}</span>`]))}
    <p class="note">Vendor and research-licence series (Yahoo prices, Cboe VIX, Moody's spreads, Fama-French returns) are used for research but never published row by row: this page carries only model outputs and aggregate statistics. Decisions in every backtest are executed one trading day after the information date.</p></div>
    <div class="card" style="margin-top:14px"><h3>Downloads and code</h3><ul>
      <li><a href="https://github.com/RasmusCodes/market-regime-oracle">Repository</a> · <a href="https://github.com/RasmusCodes/market-regime-oracle/blob/main/reports/REPORT.md">research report</a> · <a href="https://github.com/RasmusCodes/market-regime-oracle/tree/main/docs/tutorial">mathematical tutorial</a> · <a href="https://github.com/RasmusCodes/market-regime-oracle/blob/main/docs/PREREGISTRATION.md">pre-registration</a></li>
      <li>Standardised results: <a href="https://github.com/RasmusCodes/market-regime-oracle/tree/main/results/exports">results/exports</a> (regime state, real-time and smoothed probability histories, experiment table, portfolio summaries; JSON and CSV with schemas in <a href="https://github.com/RasmusCodes/market-regime-oracle/tree/main/schemas">schemas/</a>)</li>
      <li>This page's data: <a href="${BASE}data/bundle.json">bundle.json</a></li></ul>
    <p class="note">${esc(B.meta.disclaimer)}</p></div>`;
}

const BUILDERS = { overview: buildOverview, regimes: buildRegimes, replay: buildReplay, portfolio: buildPortfolio, experiments: buildExperiments, math: buildMath, data: buildData };

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main); else main();
