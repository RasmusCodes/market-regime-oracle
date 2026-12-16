// Data layer: types of the terminal bundle (written by regime_oracle.export.web), loaders and shared helpers.
// Probabilities in the bundle are integers in thousandths ("milli") to keep the files small.
import React from "react";

export type Milli = number[];
export type Forecasts = Record<string, number[]>;            // horizon in days -> state probabilities

// ------------------------------------------------------------------------------------------------ bundle types
export interface Meta {
  generated_at: string; package_version: string; model_version: string; repository: string;
  preregistration: { file: string; commit: string; pushed_at: string }; disclaimer: string;
  selected?: Record<string, number> | null; bic_choice?: Record<string, number | null> | null; as_of?: string;
}
export interface StateLabel { state: number; label: string; base_label: string; rule: string }
export interface AssetStats { mean_ann_pct: number; vol_ann_pct: number; sharpe_like: number; hit_rate: number; eff_days: number }
export type AssetTable = Record<string, Record<string, AssetStats>>;   // state -> asset -> stats
export interface CurrentState {
  as_of: string; probabilities_today: number[]; stress_probability_today: number; forecast_state_probabilities: Forecasts;
  transmat: number[][]; stationary: number[]; expected_duration_days: number[]; stress_mask: boolean[];
  equity_mean_ann_pct: number[]; equity_vol_ann_pct: number[]; inputs_missing_on_last_day?: string[] | null;
  labels: StateLabel[]; asset_performance_smoothed: AssetTable; asset_performance_realtime_next_day: AssetTable;
  correlations_smoothed: Record<string, number[][] | string[]>;          // "assets" plus one matrix per state
  realtime_last?: { date: string; filtered: number[]; stress: number } | null;
}
export interface RtFit { date: string; eq_vol_ann: number[]; eq_mean_ann: number[]; persistence: number[]; stress_mask: boolean[] }
export interface Realtime { dates: string[]; probs: Milli[]; stress: Milli; fit_id: number[]; fits: RtFit[] }
export interface KFit {
  aic: number; bic: number; loglik: number; n_params: number; transmat: number[][]; stationary: number[];
  duration: number[]; vol: number[]; mean: number[]; stress_mask: boolean[]; labels: string[]; rules: string[];
  weight: number[]; smoothed: Milli[]; filtered: Milli[]; sojourns: Record<string, number[]>;
}
export type KSweep = Record<string, { dates: string[]; fits: Record<string, KFit> }>;
export interface SelRow {
  feature_set: string; K: number; loglik: number; n_params: number; aic: number; bic: number; hqc: number;
  oos_fixed_ll_per_day: number; oos_wf_ll_per_day: number;
}
export interface E1 {
  tests: { feature_set: string; K: number; primary: boolean; benchmark: string; mean_ll_gain_per_day: number; t_hac: number;
    p_one_sided: number; p_holm?: number | null }[];
  sojourns: { feature_set: string; state: number; eq_vol_ann: number; p_stay: number; expected_duration_model: number;
    n_spells: number; mean_spell: number; cv: number; cv_geometric: number; chi2_p: number }[];
}
export interface E2 {
  losses: { panel: string; h: number; model: string; qlike: number }[];
  tests: { panel: string; h: number; model: string; benchmark: string; mean_diff: number; dm: number; p: number }[];
  primary?: { model: string; h: number; p_holm: number; mean_qlike_diff: number }[];
  encompassing?: { panel: string; h: number; model: string; t_c: number }[];
}
export interface StratSummary {
  cagr?: number; vol?: number; sharpe_excess?: number; max_drawdown?: number; turnover_ann?: number; cost_ann?: number;
}
export interface E3Block { summary: Record<string, StratSummary>; weekly_net?: Record<string, number[]>; weeks?: string[] }
export interface E3 {
  blocks: Record<string, E3Block>;
  tests: { block: string; strategy: string; benchmark: string; diff: number; p: number; ci90: [number, number];
    p_holm_primary?: number | null }[];
  primary_block?: string;
  costs_bps?: { base: number; high: number };
}
export interface E4 {
  windows: Record<string, { start: string; end: string; k_bic: number }[]>;
  ari: Record<string, { a: string; b: string; ari: number }[]>;
}
export interface AucStat { auc: number; ci90: [number, number]; n?: number; base_rate?: number }
export interface AucDiff { auc_diff: number; p_one_sided: number; ci90?: [number, number] }
export interface Anticipation {
  signal: string; episodes: number; anticipated: number; already_on: number; never_on: number;
  median_days_vs_peak: number | null; median_days_vs_breach10: number | null;
}
export interface E5 {
  episodes: Record<string, { peak: string; trough: string }[]>;
  timing: Record<string, { peak: string; trough: string; depth: number; signal: string; first_on: string | null;
    days_vs_peak: number | null; days_vs_breach10: number | null }[]>;
  auc: Record<string, Record<string, AucStat>>;
  auc_vs_rv21?: Record<string, AucDiff>;
  anticipation?: Record<string, Anticipation[]>;
}
export interface Quantiles { q05: number; q50: number; q95: number }
export interface Bayes {
  spec: { id: string }; n_draws: number; settings: { n_chains: number };
  summary: { param: string; mean: number; q05: number; q95: number; rhat: number; ess: number }[];
  filtered_bands: { dates: string[]; q05: Milli[]; q50: Milli[]; q95: Milli[] };
}
export interface BayesMode {
  mode: number; chains: number[]; starts: string[]; n_draws: number; logpost_mean: number; logpost_max: number;
  gap_to_best: number; rhat_max: number; ess_min: number; equity_vol_ann_pct: number[];
  expected_duration_days_median: number[]; stress_today: Quantiles;
  state_probs_today: { q05: number[]; q50: number[]; q95: number[] };
  em_from_mode: { loglik: number; logpost: number; equity_vol_ann_pct: number[]; expected_duration_days: number[];
    n_iter: number; converged: boolean };
}
export interface BayesModes {
  spec: string; as_of: string; n_obs: number; n_params: number;
  settings: { n_iter: number; burn: number; thin: number; n_chains: number; em_starts: number; seed: number };
  chains: { chain: number; start: string; mode: number; logpost_mean: number; logpost_sd: number;
    equity_vol_ann_pct: number[]; expected_duration_days_median: number[] }[];
  modes: BayesMode[]; pairwise_rhat_max: number[][];
  em_main: { loglik: number; logpost: number; equity_vol_ann_pct: number[]; expected_duration_days: number[] };
  em_restarts_loglik: number[]; stress_today_pooled: Quantiles;
}
export interface ExpFeatures {
  note: string; specs: string[]; fits: Record<string, { data_first: string; n_fits: number; n_rows: number }>;
  volatility: {
    losses: { h: number; model: string; qlike: number; n: number; start: string; end: string }[];
    tests: { h: number; model: string; benchmark: string; mean_diff: number; dm: number; p: number }[];
  };
  allocation: Record<string, {
    tests: { strategy: string; benchmark: string; diff: number; p: number; ci90: [number, number] }[];
    summary: Record<string, StratSummary>;
  }>;
  crisis: { n_days: number; base_rate: number; auc_rv21: AucStat;
    models: Record<string, { auc: AucStat; auc_vs_rv21: AucDiff; anticipation: Anticipation }> };
  agreement: Record<string, { vs: string; corr: number; same_call_share: number; mean_stress: number; mean_stress_base: number }>;
}
export interface Disagreement {
  models: string[]; dates: string[]; mean: Milli; sd: Milli; share_unanimous: number;
  agreement_with_majority: Record<string, number>;
}
export interface Change {
  rolling: { dates: string[]; persistence: number[][] };
  prespecified_breaks: Record<string, { lr: number; df: number; p_chi2: number }>;
  scan: { dates: string[]; lr: number[]; sup_lr: number; argmax: string; p_boot: number; n_boot: number;
    boot_sup_quantiles?: Record<string, number> };
}
export interface FixedLag {
  real: { lag: number; call_agreement_vs_smoothed: number }[];
  synthetic: { lag: number; accuracy_crisis_state: number; false_alarm: number }[];
}
export interface Synthetic {
  selected_by_bic: number; selected_by_oos: number; accuracy_filtered_realtime: number; accuracy_smoothed_fullsample: number;
  crisis_spells: number; crisis_spells_detected: number; median_detection_delay_days: number;
}
export interface Provenance {
  series: string; source: string; symbol: string; license: string; availability_rule: string; first: string; last: string;
  fetched_at?: string; sha256?: string; name?: string;
}
export interface Bundle {
  meta: Meta;
  current?: Record<string, CurrentState>;
  realtime?: Record<string, Realtime>;
  model_selection?: { final?: SelRow[] };
  E1?: E1; E2?: E2; E4?: E4; E5?: E5;
  E3_tests?: E3["tests"];                                  // the full portfolio block is the "portfolio" part
  adv_bayes?: Bayes; adv_bayes_modes?: BayesModes; adv_disagreement?: Disagreement; adv_change?: Change;
  adv_fixed_lag?: FixedLag; adv_synthetic?: Synthetic; exp_features?: ExpFeatures;
  data?: { provenance: Provenance[]; rules: Record<string, string> };
  parts?: string[];
}
export interface Parts { ksweep: KSweep; portfolio: E3 }

// ------------------------------------------------------------------------------------------- live readings
export interface LiveSpec {
  as_of: string; n_states: number; probabilities: number[]; stress_probability: number; stress_mask: boolean[];
  labels: string[]; rules: string[]; equity_vol_ann_pct: number[]; equity_mean_ann_pct: number[];
  expected_duration_days: number[]; forecast_state_probabilities: Forecasts; inputs_missing_on_last_day?: string[] | null;
  fit: { date: string; train_start: string; train_end: string };
}
export interface Live {
  schema: string; as_of: string; registered_end: string; main_spec: string; specs: Record<string, LiveSpec>;
  history?: { dates: string[]; specs: Record<string, { stress: (number | null)[] }> };
}

// --------------------------------------------------------------------------------------------- loading
// live readings after the registered test: committed daily to the repository (fallback: the copy shipped with the page)
export const LIVE_URL = "https://raw.githubusercontent.com/RasmusCodes/market-regime-oracle/main/results/live/live.json";

export function getJSON<T>(url: string, ms: number): Promise<T> {
  return Promise.race([
    fetch(url, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json() as Promise<T>; }),
    new Promise<T>((_, rej) => setTimeout(() => rej(new Error("timeout")), ms)),
  ]);
}

export async function loadLive(base: string): Promise<Live | null> {
  const ok = (d: Live | null): Live | null => (d && d.schema === "regime-oracle.live/1" && d.specs ? d : null);
  const [remote, local] = await Promise.all([
    getJSON<Live>(LIVE_URL, 6000).then(ok, () => null),
    getJSON<Live>(`${base}data/live.json`, 6000).then(ok, () => null),
  ]);
  if (remote && local) return remote.as_of >= local.as_of ? remote : local;
  return remote ?? local;
}

const partCache = new Map<string, Promise<unknown>>();
/** The larger blocks (full-sample fits for K = 2..10, portfolio paths) are separate files, fetched on first use. */
export function loadPart<K extends keyof Parts>(base: string, name: K): Promise<Parts[K]> {
  let p = partCache.get(name);
  if (!p) {
    p = getJSON<Parts[K]>(`${base}data/bundle_${name}.json`, 60000);
    p.catch(() => partCache.delete(name));
    partCache.set(name, p);
  }
  return p as Promise<Parts[K]>;
}

export interface Ctx { B: Bundle; L: Live | null; base: string }
export const DataContext = React.createContext<Ctx | null>(null);
export function useCtx(): Ctx {
  const c = React.useContext(DataContext);
  if (!c) throw new Error("terminal data not loaded");
  return c;
}
export function usePart<K extends keyof Parts>(name: K): { data: Parts[K] | null; error: string | null } {
  const { base } = useCtx();
  const [s, setS] = React.useState<{ data: Parts[K] | null; error: string | null }>({ data: null, error: null });
  React.useEffect(() => {
    let live = true;
    loadPart(base, name).then((d) => { if (live) setS({ data: d, error: null }); },
      (e: Error) => { if (live) setS({ data: null, error: e.message }); });
    return () => { live = false; };
  }, [base, name]);
  return s;
}

// --------------------------------------------------------------------------------------------- helpers
export function fmtPct(x: number | null | undefined, d = 1): string {
  return x === null || x === undefined || Number.isNaN(x) ? "-" : `${(100 * x).toFixed(d)}%`;
}
export function fmt(x: number | null | undefined, d = 2): string {
  return x === null || x === undefined || Number.isNaN(x) ? "-" : Number(x).toFixed(d);
}
export const milli = (a: number[]): number[] => a.map((v) => v / 1000);
export const argmax = (a: number[]): number => a.indexOf(Math.max(...a));
export function daysRel(d: number | null | undefined, what: string): string {
  if (d === null || d === undefined || Number.isNaN(d)) return "-";
  const n = Math.abs(Math.round(d));
  return d === 0 ? `on the ${what}` : `${n} trading days ${d < 0 ? "before" : "after"} the ${what}`;
}
export const INPUT_NAMES: Record<string, string> = {
  SPY_ret: "SPY return", VIX_dlog: "VIX close", UST10Y_bp: "10-year Treasury yield", BAA10Y_bp: "Baa credit spread",
};
/** A regime name with its volatility, unless the name already carries it (duplicate names are told apart by volatility). */
export function labVol(label: string, vol: number): string { return /% vol/.test(label) ? label : `${label} (${fmt(vol, 0)}% vol)`; }

export function mainSpec(B: Bundle): string {
  return B.meta.selected && B.meta.selected.CORE4 ? `CORE4-G${B.meta.selected.CORE4}` : Object.keys(B.current ?? {})[0];
}
export function specLabel(B: Bundle, id: string): string {
  const [fs, k] = id.split("-G");
  const sel = B.meta.selected, bic = B.meta.bic_choice;
  const kind = sel && Number(k) === sel[fs] ? "primary" : bic && Number(k) === bic[fs] ? "BIC choice" : "";
  const name = fs === "CORE4" ? "CORE4 (SPY, VIX, 10y, credit)" : fs === "EQ1" ? "EQ1 (SPY only)" : fs;
  return `${name} · ${k} states${kind ? ` · ${kind}` : ""}`;
}

export interface View {
  live: boolean; as_of: string; probs: number[]; stress: number; labels: string[]; vol: number[]; dur: number[];
  mask: boolean[]; fc: Forecasts; missing: string[]; fit: LiveSpec["fit"] | null;
}
/** The reading shown as "today": the live walk-forward when available, else the registered full-sample fit. */
export function currentView(B: Bundle, L: Live | null, sid: string): View {
  const l = L ? L.specs[sid] : undefined;
  if (l) {
    return { live: true, as_of: l.as_of, probs: l.probabilities, stress: l.stress_probability, labels: l.labels,
      vol: l.equity_vol_ann_pct, dur: l.expected_duration_days, mask: l.stress_mask, fc: l.forecast_state_probabilities,
      missing: l.inputs_missing_on_last_day ?? [], fit: l.fit };
  }
  const st = (B.current ?? {})[sid];
  return { live: false, as_of: st.as_of, probs: st.probabilities_today, stress: st.stress_probability_today,
    labels: st.labels.map((x) => x.label), vol: st.equity_vol_ann_pct, dur: st.expected_duration_days, mask: st.stress_mask,
    fc: st.forecast_state_probabilities, missing: st.inputs_missing_on_last_day ?? [], fit: null };
}

export const REPO = "https://github.com/RasmusCodes/market-regime-oracle";
