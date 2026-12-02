// Plotly helpers: theme tokens from CSS custom properties, quiet chart chrome, re-render on theme change.
// Colour rules (dataviz method): categorical slots in fixed order; regimes use a validated ordinal blue ramp
// (4 volatility bands); correlations use a blue<->red diverging scale with a grey midpoint; no dual axes.

const renderers = new Set();

export function root() { return document.querySelector(".mro") || document.documentElement; }

export function theme() {
  const cs = getComputedStyle(root());
  const v = (n, d) => (cs.getPropertyValue(n) || "").trim() || d;
  return {
    ink: v("--mro-ink", "#1a1a18"), ink2: v("--mro-ink-2", "#2f2e2a"), muted: v("--mro-muted", "#6b6963"),
    grid: v("--mro-grid", "#e1e0d9"), axis: v("--mro-axis", "#c3c2b7"), surface: v("--mro-surface", "#ffffff"),
    font: v("--mro-sans", "system-ui, sans-serif"),
    s: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`, "#2a78d6")),
    bands: [1, 2, 3, 4].map((i) => v(`--band${i}`, "#2a78d6")),
    divNeg: v("--div-neg", "#2a78d6"), divMid: v("--div-mid", "#f0efec"), divPos: v("--div-pos", "#e34948"),
    seq: [v("--seq0", "#f0efec"), v("--seq1", "#9ec5f4"), v("--seq2", "#3987e5"), v("--seq3", "#1c5cab"), v("--seq4", "#0d366b")],
  };
}

export const BANDS = [
  { name: "calm (<13% vol)", lo: 0, hi: 13 },
  { name: "normal (13-25%)", lo: 13, hi: 25 },
  { name: "stress (25-40%)", lo: 25, hi: 40 },
  { name: "extreme (40%+)", lo: 40, hi: Infinity },
];
export function bandOf(vol) { return BANDS.findIndex((b) => vol >= b.lo && vol < b.hi); }

export function baseLayout(t, extra = {}) {
  const ax = { gridcolor: t.grid, linecolor: t.axis, zeroline: false, tickfont: { color: t.muted, size: 11 },
    title: { font: { color: t.muted, size: 11 } }, automargin: true, showline: true, ticks: "" };
  const lay = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: t.font, size: 12, color: t.ink2 },
    margin: { l: 52, r: 16, t: 28, b: 36 },
    xaxis: { ...ax }, yaxis: { ...ax },
    legend: { orientation: "h", x: 0, y: 1.12, font: { size: 11, color: t.ink2 }, bgcolor: "rgba(0,0,0,0)" },
    hoverlabel: { bgcolor: t.surface, bordercolor: t.axis, font: { color: t.ink, size: 12, family: t.font } },
    hovermode: "x unified",
  };
  for (const [k, val] of Object.entries(extra)) {
    if (val && typeof val === "object" && !Array.isArray(val) && lay[k] && typeof lay[k] === "object") lay[k] = { ...lay[k], ...val };
    else lay[k] = val;
  }
  return lay;
}

export const CONFIG = { responsive: true, displaylogo: false, displayModeBar: false };

/** Register a render function: it runs now and again whenever the colour scheme changes. */
export function live(fn) { renderers.add(fn); try { fn(); } catch (e) { console.error(e); } return fn; }
export function forget(fn) { renderers.delete(fn); }

let scheduled = false;
function rerenderAll() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { scheduled = false; for (const fn of renderers) { try { fn(); } catch (e) { console.error(e); } } });
}
export function watchTheme() {
  new MutationObserver(rerenderAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
  if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerenderAll);
}

export function plot(el, traces, layout) {
  if (!el || !window.Plotly) return;
  window.Plotly.react(el, traces, layout, CONFIG);
}

export function fmtPct(x, d = 1) { return x == null || Number.isNaN(x) ? "-" : `${(100 * x).toFixed(d)}%`; }
export function fmt(x, d = 2) { return x == null || Number.isNaN(x) ? "-" : Number(x).toFixed(d); }
