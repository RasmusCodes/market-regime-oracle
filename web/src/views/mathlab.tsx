import React from "react";
import { REPO, fmt, fmtPct } from "../data";
import { Card, Plot, Range, Select, Table } from "../components/ui";
import { baseLayout, seqScale } from "../theme";
import * as H from "../engine/hmm";

const NAMES = ["calm", "normal", "stress"];

function MarkovCard() {
  const [s, setS] = React.useState([0.97, 0.92, 0.85]);
  const P = [[s[0], (1 - s[0]) * 0.8, (1 - s[0]) * 0.2], [(1 - s[1]) * 0.5, s[1], (1 - s[1]) * 0.5], [(1 - s[2]) * 0.3, (1 - s[2]) * 0.7, s[2]]];
  const pi = H.stationary(P), dur = H.expectedDurations(P), path = H.distributionPath(P, [0, 0, 1], 250);
  const set = (i: number) => (v: number): void => setS((old) => old.map((x, j) => (j === i ? v : x)));
  return (
    <Card title="1 · A Markov chain">
      <div className="controls">
        <Range label="Stay in calm" min={0.5} max={0.995} step={0.005} value={s[0]} onChange={set(0)} />
        <Range label="Stay in normal" min={0.5} max={0.995} step={0.005} value={s[1]} onChange={set(1)} />
        <Range label="Stay in stress" min={0.5} max={0.995} step={0.005} value={s[2]} onChange={set(2)} />
      </div>
      <div className="grid g2">
        <Plot className="chart short" deps={[s]} traces={(t) => NAMES.map((n, k) => ({ y: path.map((p) => p[k]), name: n, type: "scatter", mode: "lines", line: { color: t.s[k], width: 2 }, hovertemplate: "%{y:.3f}" }))}
          layout={(t) => baseLayout(t, { xaxis: { title: { text: "days after starting in stress" } }, yaxis: { range: [0, 1] } })} />
        <div>
          <Table head={["State", "Long-run share pi", "Expected stay, days"]} numeric={[1, 2]} rows={NAMES.map((n, k) => [n, fmtPct(pi[k], 1), fmt(dur[k], 1)])} />
          <p className="note">Transition matrix rows: {P.map((r) => "[" + r.map((x) => x.toFixed(3)).join(", ") + "]").join(" ")}</p>
        </div>
      </div>
      <div className="math">p(t+1) = p(t) P          pi = pi P, sum(pi) = 1          E[stay in i] = 1 / (1 - P_ii)</div>
    </Card>
  );
}

interface Params { K: number; p: number; vr: number; T: number; seed: number }
function makeModel(q: Params): H.Model {
  const { K, p, vr } = q;
  const A = H.matrix(K, K, (1 - p) / (K - 1));
  for (let k = 0; k < K; k++) A[k][k] = p;
  const mu = K === 2 ? [0.06, -0.2] : [0.06, 0.0, -0.25], base = 0.7;
  const v = K === 2 ? [base ** 2, (base * vr) ** 2] : [base ** 2, (base * Math.sqrt(vr)) ** 2, (base * vr) ** 2];
  return { A, pi: new Array<number>(K).fill(1 / K), mu, v };
}

interface EmState { ll: number[]; fit: H.Model | null; truth: H.Model | null; status: string; running: boolean }

export function MathLab() {
  const [q, setQ] = React.useState<Params>({ K: 3, p: 0.97, vr: 3.5, T: 1000, seed: 7 });
  const dq = React.useDeferredValue(q);
  const model = React.useMemo(() => makeModel(dq), [dq]);
  const sim = React.useMemo(() => H.simulate(model, dq.T, dq.seed), [model, dq.T, dq.seed]);
  const res = React.useMemo(() => {
    const logb = H.logEmissions(sim.x, model.mu, model.v);
    return { post: H.posterior(logb, model.A, model.pi), vit: H.viterbi(logb, model.A, model.pi) };
  }, [sim, model]);
  const K = model.A.length, hi = K - 1, x = sim.x, idx = x.map((_, i) => i);
  const top = Math.max(...x.map(Math.abs));
  const { post, vit } = res;
  const acc = (rows: number[][]): number => rows.filter((r, i) => r.indexOf(Math.max(...r)) === sim.s[i]).length / x.length;
  const accV = vit.path.filter((s, i) => s === sim.s[i]).length / x.length;
  const upd = (patch: Partial<Params>): void => setQ((old) => ({ ...old, ...patch }));

  const [em, setEm] = React.useState<EmState>({ ll: [], fit: null, truth: null, status: "", running: false });
  const timer = React.useRef<number | null>(null);
  React.useEffect(() => () => { if (timer.current !== null) window.clearTimeout(timer.current); }, []);
  const runEm = (): void => {
    const data = sim.x, truth = model, k = truth.A.length;
    let state = H.defaultInit(data, k, 0.8);
    const ll: number[] = [];
    let it = 0;
    const step = (): void => {
      const r = H.baumWelch(data, state, 1, 1e-6);
      // order states by variance so labels line up with the truth
      const ord = r.v.map((v, j): [number, number] => [v, j]).sort((a, b) => a[0] - b[0]).map((p) => p[1]);
      state = { A: ord.map((i) => ord.map((j) => r.A[i][j])), pi: ord.map((i) => r.pi[i]), mu: ord.map((i) => r.mu[i]), v: ord.map((i) => r.v[i]) };
      ll.push(r.history[0]);
      it++;
      const moving = ll.length < 3 || Math.abs(ll[ll.length - 1] - ll[ll.length - 2]) > 1e-6 * Math.abs(ll[ll.length - 1]);
      if (it < 300 && moving) {
        setEm({ ll: ll.slice(), fit: state, truth, status: ` iteration ${it}`, running: true });
        timer.current = window.setTimeout(step, 30);
        return;
      }
      const worst = ll.slice(1).reduce((m, v, i) => Math.min(m, v - ll[i]), Infinity);
      setEm({ ll: ll.slice(), fit: state, truth, running: false, status: ` ${moving ? `stopped at the ${it}-iteration cap` : `converged after ${it} iterations`}; ` +
        (worst >= -1e-8 ? "the log-likelihood never decreased" : `largest decrease ${worst.toExponential(1)} (round-off)`) });
    };
    setEm({ ll: [], fit: null, truth, status: "", running: true });
    step();
  };

  return (
    <>
      <p className="note">Everything on this tab is computed live in your browser by <span className="kbd">web/src/engine/hmm.ts</span>, a line-by-line TypeScript port of the Python engine that matches it to machine precision (reference checks run in CI). The derivations are in the <a href={`${REPO}/tree/main/docs/tutorial`}>tutorial</a>.</p>
      <MarkovCard />
      <Card top title="2 · A hidden Markov model: filter, smoother, Viterbi">
        <div className="controls">
          <Select label="States" value={String(q.K)} onChange={(v) => upd({ K: Number(v) })} options={[["2", "2"], ["3", "3"]]} />
          <Range label="Persistence" min={0.8} max={0.995} step={0.005} value={q.p} onChange={(v) => upd({ p: v })} />
          <Range label="Crisis vol x" min={1.5} max={6} step={0.5} value={q.vr} onChange={(v) => upd({ vr: v })} />
          <Select label="Days" value={String(q.T)} onChange={(v) => upd({ T: Number(v) })} options={[["250", "250"], ["500", "500"], ["1000", "1000"], ["2500", "2500"]]} />
          <label>Seed <input type="number" min={1} max={9999} step={1} value={q.seed} style={{ width: 70 }}
            onChange={(e) => { const v = Math.round(Number(e.target.value)); if (v >= 1 && v <= 9999) upd({ seed: v }); }} /></label>
          <button className="btn primary" onClick={() => upd({ seed: 1 + Math.floor(Math.random() * 9999) })}>Simulate</button>
        </div>
        <Plot className="chart short" deps={[sim]} traces={(t) => [
          { x: idx, y: x, type: "scatter", mode: "lines", line: { color: t.ink2, width: 0.8 }, name: "x_t", hovertemplate: "%{y:.2f}" },
          { x: idx, y: sim.s.map((s) => (s === hi ? top : null)), type: "bar", marker: { color: t.muted, opacity: 0.18 }, name: "true crisis state", hoverinfo: "skip" },
          { x: idx, y: sim.s.map((s) => (s === hi ? -top : null)), type: "bar", marker: { color: t.muted, opacity: 0.18 }, showlegend: false, hoverinfo: "skip" }]}
          layout={(t) => baseLayout(t, { barmode: "overlay", bargap: 0, yaxis: { title: { text: "simulated return" } } })} />
        <Plot deps={[res]} traces={(t) => [
          { x: idx, y: post.filtered.map((r) => r[hi]), name: "filtered Pr(crisis | x_1..x_t)", type: "scatter", mode: "lines", line: { color: t.s[0], width: 1.3 }, hovertemplate: "%{y:.2f}" },
          { x: idx, y: post.gamma.map((r) => r[hi]), name: "smoothed Pr(crisis | all data)", type: "scatter", mode: "lines", line: { color: t.s[1], width: 1.6 }, hovertemplate: "%{y:.2f}" },
          { x: idx, y: vit.path.map((s) => (s === hi ? 1.04 : null)), name: "Viterbi path = crisis", type: "scatter", mode: "markers", marker: { color: t.s[2], size: 4, symbol: "square" }, hoverinfo: "skip" }]}
          layout={(t) => baseLayout(t, { yaxis: { range: [-0.02, 1.08] } })} />
        <div className="grid g2">
          <Plot className="chart short" deps={[res]} traces={(t) => [{ z: Array.from({ length: K }, (_, k) => post.filtered.map((r) => r[k])), x: idx, y: Array.from({ length: K }, (_, k) => `S${k}`),
            type: "heatmap", zmin: 0, zmax: 1, colorscale: seqScale(t), showscale: false, hovertemplate: "t=%{x} %{y}: %{z:.2f}<extra></extra>" }]}
            layout={(t) => baseLayout(t, { title: { text: "forward: filtered alpha_hat_t(k)", font: { size: 12 } }, hovermode: "closest", margin: { t: 30, l: 40 } })} />
          <Plot className="chart short" deps={[res]} traces={(t) => [{ x: idx, y: post.beta.map((r) => Math.log(r[hi] / r[0])), type: "scatter", mode: "lines", line: { color: t.s[6], width: 1.2 }, name: "log beta ratio", hovertemplate: "%{y:.2f}<extra></extra>" }]}
            layout={(t) => baseLayout(t, { title: { text: "backward: log beta_t(crisis) / beta_t(calm)", font: { size: 12 } }, showlegend: false, margin: { t: 30 } })} />
        </div>
        <p className="note">True states recovered: filtered {fmtPct(acc(post.filtered), 0)}, smoothed {fmtPct(acc(post.gamma), 0)}, Viterbi {fmtPct(accV, 0)} of days. Log-likelihood {post.loglik.toFixed(2)} = sum of log c_t.</p>
      </Card>
      <Card top title="3 · Baum-Welch: learning the parameters">
        <div className="controls"><button className="btn primary" disabled={em.running} onClick={runEm}>Fit by EM from a rough start</button><span className="note">{em.status}</span></div>
        <div className="grid g2">
          {em.ll.length ? <Plot className="chart short" deps={[em.ll]} traces={(t) => [{ y: em.ll, x: em.ll.map((_, i) => i + 1), type: "scatter", mode: "lines+markers", line: { color: t.s[0], width: 2 }, marker: { size: 6 }, hovertemplate: "iteration %{x}: %{y:.2f}<extra></extra>" }]}
            layout={(t) => baseLayout(t, { xaxis: { title: { text: "EM iteration" } }, yaxis: { title: { text: "log-likelihood" } }, showlegend: false })} /> : <div />}
          {em.fit && em.truth ? <Table head={["State", "mu (true)", "mu (EM)", "sigma (true)", "sigma (EM)", "stay (true)", "stay (EM)"]} numeric={[1, 2, 3, 4, 5, 6]}
            rows={Array.from({ length: em.truth.A.length }, (_, k) => {
              const tr = em.truth as H.Model, f = em.fit as H.Model;
              return [`S${k}`, fmt(tr.mu[k], 3), fmt(f.mu[k], 3), fmt(Math.sqrt(tr.v[k]), 3), fmt(Math.sqrt(f.v[k]), 3), fmt(tr.A[k][k], 3), fmt(f.A[k][k], 3)];
            })} /> : <div />}
        </div>
        <div className="math">E-step: gamma_t(k), xi_t(i,j) by forward-backward      M-step: A_ij = sum xi / sum gamma,  mu_k, sigma_k^2 = weighted moments</div>
      </Card>
    </>
  );
}
