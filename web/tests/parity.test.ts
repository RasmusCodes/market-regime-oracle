// Parity of the TypeScript engine with the Python engine (reference values from scripts/make_web_golden.py).
// Run: python scripts/build_web.py --test
import * as H from "../src/engine/hmm";

declare const __GOLDEN: any;
declare const __RESULTS: { name: string; ok: boolean; detail?: string }[];

type Nested = number | Nested[];

function maxAbsDiff(a: Nested, b: Nested): number {
  if (Array.isArray(a)) {
    const bb = b as Nested[];
    if (!Array.isArray(bb) || bb.length !== a.length) return Infinity;
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, maxAbsDiff(a[i], bb[i]));
    return m;
  }
  return Math.abs(a - (b as number));
}

function check(name: string, got: Nested, want: Nested, tol: number): void {
  const d = maxAbsDiff(got, want);
  __RESULTS.push({ name, ok: d <= tol, detail: `max |diff| ${d.toExponential(2)} (tol ${tol})` });
}

const G = __GOLDEN;
const M = G.markov;
check("markov stationary", H.stationary(M.P), M.stationary, 1e-12);
check("markov durations", H.expectedDurations(M.P), M.durations, 1e-9);
check("markov P^5", H.nStep(M.P, 5), M.P5, 1e-12);
for (const key of ["hmm2", "hmm3"]) {
  const c = G[key];
  const logb = H.logEmissions(c.x, c.mu, c.v);
  const post = H.posterior(logb, c.A, c.pi);
  check(`${key} log-likelihood`, post.loglik, c.loglik, 1e-8);
  check(`${key} log c_t`, post.logc, c.logc, 1e-10);
  check(`${key} filtered`, post.filtered, c.filtered, 1e-10);
  check(`${key} smoothed`, post.gamma, c.gamma, 1e-10);
  check(`${key} xi sums`, post.xiSum, c.xiSum, 1e-8);
  const vit = H.viterbi(logb, c.A, c.pi);
  check(`${key} Viterbi path`, vit.path, c.viterbi, 0);
  check(`${key} Viterbi log-prob`, vit.logprob, c.viterbi_logprob, 1e-8);
  check(`${key} fixed-lag (L=3)`, H.fixedLag(logb, c.A, c.pi, 3), c.fixedLag3, 1e-10);
  const fit = H.baumWelch(c.x, c.em.init, c.em.n_iter, 1e-6);
  check(`${key} EM transition matrix`, fit.A, c.em.A, 1e-8);
  check(`${key} EM means`, fit.mu, c.em.mu, 1e-8);
  check(`${key} EM variances`, fit.v, c.em.v, 1e-8);
  check(`${key} EM log-likelihood`, fit.loglik, c.em.loglik, 1e-7);
  check(`${key} EM history`, fit.history, c.em.history, 1e-7);
}

// simulation and the demo's starting point are deterministic given the seed
const sim1 = H.simulate({ A: [[0.95, 0.05], [0.1, 0.9]], pi: [0.5, 0.5], mu: [0, 0], v: [1, 4] }, 400, 7);
const sim2 = H.simulate({ A: [[0.95, 0.05], [0.1, 0.9]], pi: [0.5, 0.5], mu: [0, 0], v: [1, 4] }, 400, 7);
check("seeded simulation is reproducible", sim1.x, sim2.x, 0);
const init = H.defaultInit(sim1.x, 3, 0.8);
check("default start: rows of A sum to 1", init.A.map((r) => r.reduce((a, b) => a + b, 0)), [1, 1, 1], 1e-12);
