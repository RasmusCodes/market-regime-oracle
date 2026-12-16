// Plotly helpers: theme tokens from CSS custom properties, quiet chart chrome, re-render on theme change.
// Colour rules (dataviz method): categorical slots in fixed order; regimes use a validated ordinal blue ramp
// (4 volatility bands); correlations use a blue<->red diverging scale with a grey midpoint; no dual axes.
import React from "react";

export interface Theme {
  ink: string; ink2: string; muted: string; grid: string; axis: string; surface: string; font: string;
  s: string[]; bands: string[]; divNeg: string; divMid: string; divPos: string; seq: string[];
}

export function themeRoot(): Element { return document.querySelector(".mro") ?? document.documentElement; }

export function theme(): Theme {
  const cs = getComputedStyle(themeRoot());
  const v = (n: string, d: string): string => cs.getPropertyValue(n).trim() || d;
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

export const BANDS: { name: string; lo: number; hi: number }[] = [
  { name: "calm (<13% vol)", lo: 0, hi: 13 },
  { name: "normal (13-25%)", lo: 13, hi: 25 },
  { name: "stress (25-40%)", lo: 25, hi: 40 },
  { name: "extreme (40%+)", lo: 40, hi: Infinity },
];
export function bandOf(vol: number): number { return BANDS.findIndex((b) => vol >= b.lo && vol < b.hi); }
export function bandColour(t: Theme, vol: number): string { return t.bands[Math.max(0, bandOf(vol))]; }
export function seqScale(t: Theme): [number, string][] { return t.seq.map((c, i): [number, string] => [i / (t.seq.length - 1), c]); }
export function divScale(t: Theme): [number, string][] { return [[0, t.divNeg], [0.5, t.divMid], [1, t.divPos]]; }

export type Layout = Record<string, any>;
export type Trace = Record<string, any>;

export function baseLayout(t: Theme, extra: Layout = {}): Layout {
  const ax: Layout = {
    gridcolor: t.grid, linecolor: t.axis, zeroline: false, tickfont: { color: t.muted, size: 11 },
    title: { font: { color: t.muted, size: 11 } }, automargin: true, showline: true, ticks: "",
  };
  const lay: Layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: t.font, size: 12, color: t.ink2 },
    margin: { l: 52, r: 16, t: 28, b: 36 },
    xaxis: { ...ax }, yaxis: { ...ax },
    legend: { orientation: "h", x: 0, y: 1.12, font: { size: 11, color: t.ink2 }, bgcolor: "rgba(0,0,0,0)" },
    hoverlabel: { bgcolor: t.surface, bordercolor: t.axis, font: { color: t.ink, size: 12, family: t.font } },
    hovermode: "x unified",
  };
  for (const [k, val] of Object.entries(extra)) {
    const cur = lay[k];
    if (val && typeof val === "object" && !Array.isArray(val) && cur && typeof cur === "object" && !Array.isArray(cur)) lay[k] = { ...cur, ...val };
    else lay[k] = val;
  }
  return lay;
}

export const CONFIG = { responsive: true, displaylogo: false, displayModeBar: false };

/** A counter that changes when the colour scheme does (data-theme / class on <html>, or the OS setting). */
export function useThemeTick(): number {
  const [tick, setTick] = React.useState(0);
  React.useEffect(() => {
    let queued = false;
    const bump = (): void => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; setTick((x) => x + 1); });
    };
    const mo = new MutationObserver(bump);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    if (mq) mq.addEventListener("change", bump);
    return () => { mo.disconnect(); if (mq) mq.removeEventListener("change", bump); };
  }, []);
  return tick;
}
