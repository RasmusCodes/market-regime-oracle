// Shared parity checks: the browser engine against Python reference values (web/test/golden.json).
import * as H from "../js/hmm.js";

function maxAbsDiff(a, b) {
  if (Array.isArray(a)) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, maxAbsDiff(a[i], b[i])); return m; }
  return Math.abs(a - b);
}

export function runChecks(G) {
  const out = [];
  const check = (name, got, want, tol) => { const d = maxAbsDiff(got, want); out.push({ name, ok: d <= tol, maxAbsDiff: d, tol }); };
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
  return out;
}
