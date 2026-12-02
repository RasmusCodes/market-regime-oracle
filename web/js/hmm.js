// Market Regime Oracle - browser math engine (ES module, no dependencies).
// A line-by-line port of regime_oracle.markov and the univariate Gaussian HMM in regime_oracle.hmm
// (scaled forward pass, backward pass, smoothed and pair probabilities, Viterbi, Baum-Welch with the same MAP
// variance update, fixed-lag smoothing). web/test checks it against values computed in Python.

const LOG2PI = Math.log(2 * Math.PI);

// ------------------------------------------------------------------------------------------------ helpers
export function zeros(n) { return new Array(n).fill(0); }
export function matrix(r, c, v = 0) { return Array.from({ length: r }, () => new Array(c).fill(v)); }
function rowSums(M) { return M.map((r) => r.reduce((a, b) => a + b, 0)); }
export function matmul(A, B) {
  const n = A.length, m = B[0].length, k = B.length;
  const C = matrix(n, m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += A[i][t] * B[t][j]; C[i][j] = s; }
  return C;
}
export function vecmat(v, A) {
  const m = A[0].length, out = zeros(m);
  for (let j = 0; j < m; j++) { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * A[i][j]; out[j] = s; }
  return out;
}

// --------------------------------------------------------------------------------------------- Markov chains
/** Stationary distribution: solve (P^T - I) pi = 0 with the last equation replaced by sum(pi) = 1 (Gauss-Jordan). */
export function stationary(P) {
  const K = P.length;
  const M = matrix(K, K + 1);
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) M[i][j] = P[j][i] - (i === j ? 1 : 0);
  for (let j = 0; j < K; j++) M[K - 1][j] = 1;
  M[K - 1][K] = 1;
  for (let c = 0; c < K; c++) {
    let piv = c;
    for (let r = c + 1; r < K; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c];
    if (Math.abs(d) < 1e-300) continue;
    for (let j = c; j <= K; j++) M[c][j] /= d;
    for (let r = 0; r < K; r++) if (r !== c) { const f = M[r][c]; if (f) for (let j = c; j <= K; j++) M[r][j] -= f * M[c][j]; }
  }
  let pi = M.map((r) => Math.max(0, r[K]));
  const s = pi.reduce((a, b) => a + b, 0);
  return pi.map((x) => x / s);
}
export function nStep(P, n) { let R = P.map((r, i) => r.map((_, j) => (i === j ? 1 : 0))); for (let t = 0; t < n; t++) R = matmul(R, P); return R; }
export function expectedDurations(P) { return P.map((r, i) => (r[i] < 1 ? 1 / (1 - r[i]) : Infinity)); }
export function durationPmf(p, dMax) { const out = []; for (let d = 1; d <= dMax; d++) out.push((1 - p) * Math.pow(p, d - 1)); return out; }
export function distributionPath(P, p0, n) { const out = [p0.slice()]; let p = p0.slice(); for (let t = 0; t < n; t++) { p = vecmat(p, P); out.push(p); } return out; }

// ------------------------------------------------------------------------------------------------ randomness
/** Small seeded generator (mulberry32) and Box-Muller normals: reproducible simulations in the browser. */
export function rng(seed) {
  let a = seed >>> 0;
  const next = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  let spare = null;
  return {
    random: next,
    normal() { if (spare !== null) { const s = spare; spare = null; return s; } let u = 0; while (u === 0) u = next(); const v = next(); const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v); return r * Math.cos(2 * Math.PI * v); },
  };
}
export function simulate(model, T, seed = 1) {
  const g = rng(seed), K = model.A.length, s = new Array(T), x = new Array(T);
  const draw = (p) => { const u = g.random(); let c = 0; for (let k = 0; k < p.length; k++) { c += p[k]; if (u < c) return k; } return p.length - 1; };
  s[0] = draw(model.pi);
  for (let t = 1; t < T; t++) s[t] = draw(model.A[s[t - 1]]);
  for (let t = 0; t < T; t++) x[t] = model.mu[s[t]] + Math.sqrt(model.v[s[t]]) * g.normal();
  return { x, s, K };
}

// ------------------------------------------------------------------------------------------- HMM recursions
export function logEmissions(x, mu, v) {
  return x.map((xt) => mu.map((m, k) => (Number.isNaN(xt) ? 0 : -0.5 * (LOG2PI + Math.log(v[k]) + (xt - m) * (xt - m) / v[k]))));
}

/** Scaled forward pass: filtered[t] = Pr(s_t | x_1..x_t), predicted[t] = Pr(s_t | x_1..x_{t-1}),
 *  logc[t] = log p(x_t | x_1..x_{t-1}); emission rows are shifted by their maximum before exponentiating. */
export function forward(logb, A, pi) {
  const T = logb.length, K = A.length;
  const filtered = matrix(T, K), predicted = matrix(T, K), logc = zeros(T);
  let p = pi.slice();
  for (let t = 0; t < T; t++) {
    const m = Math.max(...logb[t]);
    let s = 0;
    for (let k = 0; k < K; k++) { predicted[t][k] = p[k]; const a = p[k] * Math.exp(logb[t][k] - m); filtered[t][k] = a; s += a; }
    for (let k = 0; k < K; k++) filtered[t][k] /= s;
    logc[t] = Math.log(s) + m;
    p = vecmat(filtered[t], A);
  }
  return { filtered, predicted, logc, loglik: logc.reduce((a, b) => a + b, 0) };
}

/** Backward pass with the forward scale factors; gamma = filtered * beta; xiSum = sum_t Pr(s_t = i, s_t+1 = j | x). */
export function posterior(logb, A, pi) {
  const fw = forward(logb, A, pi);
  const T = logb.length, K = A.length;
  const beta = matrix(T, K, 1), xiSum = matrix(K, K), tmp = zeros(K);
  for (let t = T - 2; t >= 0; t--) {
    const m = Math.max(...logb[t + 1]);
    const c = Math.exp(fw.logc[t + 1] - m);
    for (let j = 0; j < K; j++) tmp[j] = Math.exp(logb[t + 1][j] - m) * beta[t + 1][j] / c;
    for (let i = 0; i < K; i++) {
      let acc = 0;
      for (let j = 0; j < K; j++) { acc += A[i][j] * tmp[j]; xiSum[i][j] += fw.filtered[t][i] * A[i][j] * tmp[j]; }
      beta[t][i] = acc;
    }
  }
  const gamma = fw.filtered.map((row, t) => { const g = row.map((a, k) => a * beta[t][k]); const s = g.reduce((x, y) => x + y, 0); return g.map((x) => x / s); });
  return { ...fw, beta, gamma, xiSum };
}

/** Viterbi: most probable path by dynamic programming in log space. */
export function viterbi(logb, A, pi) {
  const T = logb.length, K = A.length;
  const logA = A.map((r) => r.map((a) => Math.log(a))), psi = matrix(T, K);
  let delta = pi.map((p, k) => Math.log(p) + logb[0][k]);
  for (let t = 1; t < T; t++) {
    const nd = zeros(K);
    for (let j = 0; j < K; j++) { let best = -Infinity, arg = 0; for (let i = 0; i < K; i++) { const v = delta[i] + logA[i][j]; if (v > best) { best = v; arg = i; } } psi[t][j] = arg; nd[j] = best + logb[t][j]; }
    delta = nd;
  }
  const path = new Array(T);
  let best = -Infinity;
  for (let k = 0; k < K; k++) if (delta[k] > best) { best = delta[k]; path[T - 1] = k; }
  for (let t = T - 1; t > 0; t--) path[t - 1] = psi[t][path[t]];
  return { path, logprob: best };
}

/** Pr(s_t | x_1..x_{t+L}) for every t: backward recursion started at t + L (vectorised over t as in Python). */
export function fixedLag(logb, A, pi, L) {
  const fw = forward(logb, A, pi), T = logb.length, K = A.length;
  if (L <= 0) return fw.filtered.map((r) => r.slice());
  const mx = logb.map((r) => Math.max(...r));
  const b = logb.map((r, t) => r.map((v) => Math.exp(v - mx[t])));
  const c = fw.logc.map((v, t) => Math.exp(v - mx[t]));
  const beta = matrix(T, K, 1);
  for (let l = L; l >= 1; l--) {
    for (let t = 0; t + l < T; t++) {
      const nb = beta[t].map((bv, j) => bv * b[t + l][j] / c[t + l]);
      for (let i = 0; i < K; i++) { let s = 0; for (let j = 0; j < K; j++) s += A[i][j] * nb[j]; beta[t][i] = s; }
    }
  }
  return fw.filtered.map((row, t) => { const g = row.map((a, k) => a * beta[t][k]); const s = g.reduce((x, y) => x + y, 0); return g.map((x) => x / s); });
}

// ----------------------------------------------------------------------------------------------- Baum-Welch
/** EM for a univariate Gaussian HMM, mirroring HiddenMarkovModel.fit with startprob_mode="fit", no transition
 *  prior and the MAP variance update v_k = (sum_t gamma_tk (x_t - mu_k)^2 + minCovar) / sum_t gamma_tk.
 *  Runs nIter E+M steps, then a final E-step; returns the parameters and the objective history. */
export function baumWelch(x, init, nIter = 50, minCovar = 1e-6, onIter = null) {
  let A = init.A.map((r) => r.slice()), pi = init.pi.slice(), mu = init.mu.slice(), v = init.v.slice();
  const K = A.length, T = x.length, history = [];
  const logPrior = () => -0.5 * minCovar * v.reduce((s, vk) => s + 1 / vk, 0);
  for (let it = 0; it < nIter; it++) {
    const post = posterior(logEmissions(x, mu, v), A, pi);
    history.push(post.loglik + logPrior());
    const rows = rowSums(post.xiSum);
    A = post.xiSum.map((r, i) => (rows[i] > 0 ? r.map((c) => c / rows[i]) : A[i]));
    let p0 = post.gamma[0].map((g) => Math.max(g, 1e-300)); const s0 = p0.reduce((a, b) => a + b, 0); pi = p0.map((g) => g / s0);
    for (let k = 0; k < K; k++) {
      let n = 0, sx = 0;
      for (let t = 0; t < T; t++) { n += post.gamma[t][k]; sx += post.gamma[t][k] * x[t]; }
      if (n < 1e-8) continue;
      mu[k] = sx / n;
      let ss = 0;
      for (let t = 0; t < T; t++) { const d = x[t] - mu[k]; ss += post.gamma[t][k] * d * d; }
      v[k] = (ss + minCovar) / n;
    }
    if (onIter) onIter({ iter: it + 1, A, pi, mu, v, objective: history[history.length - 1] });
  }
  const fin = forward(logEmissions(x, mu, v), A, pi);
  history.push(fin.loglik + logPrior());
  return { A, pi, mu, v, loglik: fin.loglik, history };
}

/** Starting point for the browser demo when regimes differ in volatility: common mean, variances spread
 *  geometrically around the sample variance (x 0.3 ... x 3), persistent transitions. */
export function defaultInit(x, K, persistence = 0.9) {
  const n = x.length;
  const mean = x.reduce((a, b) => a + b, 0) / n, varr = x.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  const mu = [], v = [];
  for (let k = 0; k < K; k++) { mu.push(mean); v.push(varr * Math.pow(10, K > 1 ? -0.5 + k / (K - 1) : 0)); }
  const A = matrix(K, K, K > 1 ? (1 - persistence) / (K - 1) : 1);
  for (let k = 0; k < K; k++) A[k][k] = K > 1 ? persistence : 1;
  return { A, pi: new Array(K).fill(1 / K), mu, v };
}
