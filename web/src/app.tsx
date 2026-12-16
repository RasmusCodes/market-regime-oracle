// Market Regime Oracle - research terminal (React + TypeScript; Plotly for charts).
import React from "react";
import { Bundle, DataContext, Live, getJSON, loadLive } from "./data";
import { Overview } from "./views/overview";
import { Regimes } from "./views/regimes";
import { Replay } from "./views/replay";
import { Portfolio } from "./views/portfolio";
import { Experiments } from "./views/experiments";
import { MathLab } from "./views/mathlab";
import { DataTab } from "./views/datatab";

const TABS: [string, string, () => React.ReactElement][] = [
  ["overview", "Overview", Overview], ["regimes", "Regimes", Regimes], ["replay", "Replay", Replay], ["portfolio", "Portfolio", Portfolio],
  ["experiments", "Experiments", Experiments], ["math", "Math lab", MathLab], ["data", "Data", DataTab],
];
const tabFromHash = (): string => {
  const m = /tab=([a-z]+)/.exec(location.hash);
  return m && TABS.some(([id]) => id === m[1]) ? m[1] : "overview";
};

/** Catches a render error in one tab so the rest of the terminal keeps working. */
class Boundary extends React.Component<{ children: React.ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(e: Error) { return { error: e.message }; }
  render() { return this.state.error ? <p className="loading">This tab could not be drawn ({this.state.error}).</p> : this.props.children; }
}

export function App({ base }: { base: string }) {
  const [state, setState] = React.useState<{ B: Bundle | null; L: Live | null; error: string | null }>({ B: null, L: null, error: null });
  const [tab, setTab] = React.useState(tabFromHash);
  const [seen, setSeen] = React.useState<string[]>(() => [tabFromHash()]);
  React.useEffect(() => {
    let alive = true;
    Promise.all([getJSON<Bundle>(`${base}data/bundle.json`, 60000), loadLive(base)])
      .then(([B, L]) => { if (alive) setState({ B, L, error: null }); }, (e: Error) => { if (alive) setState({ B: null, L: null, error: e.message }); });
    return () => { alive = false; };
  }, [base]);
  React.useEffect(() => {
    // charts in panels that were hidden have no width until the window "resizes"
    window.dispatchEvent(new Event("resize"));
    if (history.replaceState) history.replaceState(null, "", `#tab=${tab}`);
  }, [tab]);
  const ctx = React.useMemo(() => (state.B ? { B: state.B, L: state.L, base } : null), [state, base]);
  if (state.error) return <p className="loading">Could not load the terminal data ({state.error}).</p>;
  if (!ctx) return <p className="loading">Loading the terminal...</p>;
  const { B, L } = ctx;
  const asof = L ? `Live reading at the close of ${L.as_of} (registered test to ${B.meta.as_of ?? ""})` : B.meta.as_of ? `Data to the close of ${B.meta.as_of}` : "";
  const show = (id: string): void => { setTab(id); setSeen((s) => (s.includes(id) ? s : [...s, id])); };
  return (
    <DataContext.Provider value={ctx}>
      <div className="mro-head"><span className="mro-title">Market Regime Oracle</span>
        <span className="mro-asof">{asof} · model {B.meta.model_version} · pre-registered {B.meta.preregistration.commit}</span></div>
      <nav className="mro-tabs" role="tablist">
        {TABS.map(([id, name]) => <button key={id} role="tab" data-tab={id} aria-selected={tab === id} onClick={() => show(id)}>{name}</button>)}
      </nav>
      {TABS.filter(([id]) => seen.includes(id)).map(([id, , View]) => (
        <section key={id} className="panel" id={`mro-${id}`} role="tabpanel" hidden={tab !== id}><Boundary><View /></Boundary></section>
      ))}
    </DataContext.Provider>
  );
}
