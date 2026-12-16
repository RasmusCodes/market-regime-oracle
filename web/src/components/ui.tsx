import React from "react";
import { fmtPct } from "../data";
import { CONFIG, Layout, Theme, Trace, baseLayout, theme, useThemeTick } from "../theme";

/** A Plotly chart. traces/layout are recomputed from the current theme tokens whenever deps or the colour scheme change. */
export function Plot(props: { className?: string; traces: (t: Theme) => Trace[]; layout?: (t: Theme) => Layout; deps: unknown[] }) {
  const ref = React.useRef<HTMLDivElement>(null);
  const tick = useThemeTick();
  React.useEffect(() => {
    const el = ref.current;
    if (!el || typeof Plotly === "undefined") return;
    const t = theme();
    void Plotly.react(el, props.traces(t), props.layout ? props.layout(t) : baseLayout(t), CONFIG);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, ...props.deps]);
  React.useEffect(() => {
    const el = ref.current;
    return () => { if (el && typeof Plotly !== "undefined") Plotly.purge(el); };
  }, []);
  return <div ref={ref} className={props.className ?? "chart"} />;
}

/** Theme tokens for markup (swatches, bars), refreshed when the colour scheme changes. */
export function useTheme(): Theme {
  const tick = useThemeTick();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return React.useMemo(() => theme(), [tick]);
}

export function Card(props: { title?: React.ReactNode; top?: boolean; id?: string; children?: React.ReactNode }) {
  return (
    <div className="card" id={props.id} style={props.top ? { marginTop: 14 } : undefined}>
      {props.title !== undefined ? <h3>{props.title}</h3> : null}
      {props.children}
    </div>
  );
}

export function Table(props: { head: React.ReactNode[]; rows: React.ReactNode[][]; numeric?: number[] }) {
  const num = props.numeric ?? [];
  const cls = (i: number): string | undefined => (num.includes(i) ? "n" : undefined);
  return (
    <div className="tablewrap">
      <table className="t">
        <thead><tr>{props.head.map((h, i) => <th key={i} className={cls(i)}>{h}</th>)}</tr></thead>
        <tbody>{props.rows.map((r, j) => <tr key={j}>{r.map((c, i) => <td key={i} className={cls(i)}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

export function Pill(props: { ok: boolean | null; text: string }) {
  return <span className={`pill ${props.ok === null ? "" : props.ok ? "yes" : "no"}`}>{props.text}</span>;
}

export function Swatch({ colour }: { colour: string }) {
  return <span className="swatch" style={{ background: colour }} />;
}

export interface BarItem { label: React.ReactNode; p: number; colour: string }
export function ProbBars(props: { items: BarItem[]; digits?: number; style?: React.CSSProperties }) {
  return (
    <div className="bars" style={props.style}>
      {props.items.map((it, k) => (
        <div className="bar" key={k}>
          <span><Swatch colour={it.colour} />{it.label}</span>
          <span className="track"><span className="fill" style={{ display: "block", width: `${(100 * it.p).toFixed(1)}%`, background: it.colour }} /></span>
          <span className="v">{fmtPct(it.p, props.digits ?? 1)}</span>
        </div>
      ))}
    </div>
  );
}

export function Select(props: { label: string; value: string; options: [string, string][]; onChange: (v: string) => void; suffix?: string }) {
  return (
    <label>{props.label} <select value={props.value} onChange={(e) => props.onChange(e.target.value)}>
      {props.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
    </select>{props.suffix ?? null}</label>
  );
}

export function Range(props: { label: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void;
  show?: string; wide?: boolean }) {
  return (
    <label>{props.label} <input type="range" className={props.wide ? "wide" : undefined} min={props.min} max={props.max} step={props.step}
      value={props.value} onChange={(e) => props.onChange(Number(e.target.value))} />{props.show !== undefined ? <span className="kbd">{props.show}</span> : null}</label>
  );
}

export function Loading(props: { error?: string | null; what?: string }) {
  return <p className="loading">{props.error ? `Could not load ${props.what ?? "the data"} (${props.error}).` : `Loading ${props.what ?? "the data"}...`}</p>;
}

export const A = (props: { href: string; children: React.ReactNode }) => <a href={props.href}>{props.children}</a>;
