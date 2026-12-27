/**
 * Gaussian process regression, small enough to solve in the browser.
 *
 * x is time in decimal years, y is self-reported confidence (0 to 1).
 * Everything the page draws comes from here: the curve is the posterior mean,
 * the static is made of posterior samples, and the forecast cone is simply what
 * the posterior does where there is no data.
 */

export interface Observation {
  x: number;
  y: number;
}

export interface GpParams {
  /** What the model believes before it has seen anything. */
  mean: number;
  /** Prior standard deviation. */
  signal: number;
  /** How far, in years, one observation carries. */
  length: number;
  /** Observation noise (standard deviation). */
  noise: number;
}

export const PARAMS: GpParams = { mean: 0.5, signal: 0.26, length: 0.55, noise: 0.045 };

export interface Posterior {
  mean: Float64Array;
  sd: Float64Array;
}

/** Matérn 5/2: smooth, but not implausibly so. */
export function kernel(a: number, b: number, p: GpParams = PARAMS): number {
  const r = (Math.sqrt(5) * Math.abs(a - b)) / p.length;
  return p.signal * p.signal * (1 + r + (r * r) / 3) * Math.exp(-r);
}

/** Lower-triangular Cholesky factor of a row-major symmetric n×n matrix. */
export function cholesky(a: Float64Array, n: number): Float64Array {
  const l = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * n + j]!;
      for (let k = 0; k < j; k++) sum -= l[i * n + k]! * l[j * n + k]!;
      if (i === j) {
        if (!(sum > 0)) throw new Error(`Matrix is not positive definite at row ${i}`);
        l[i * n + i] = Math.sqrt(sum);
      } else {
        l[i * n + j] = sum / l[j * n + j]!;
      }
    }
  }
  return l;
}

/**
 * Shared work for the posterior: V = L⁻¹ K(obs, grid) and w = L⁻¹ (y − mean).
 * Then mean* = mean + Vᵀw and cov* = K(grid, grid) − VᵀV.
 */
function solve(obs: readonly Observation[], grid: ArrayLike<number>, p: GpParams) {
  const n = obs.length;
  const m = grid.length;
  const k = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      k[i * n + j] = kernel(obs[i]!.x, obs[j]!.x, p) + (i === j ? p.noise * p.noise : 0);
    }
  }
  const l = cholesky(k, n);
  const v = new Float64Array(n * m);
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let wi = obs[i]!.y - p.mean;
    for (let q = 0; q < i; q++) wi -= l[i * n + q]! * w[q]!;
    w[i] = wi / l[i * n + i]!;
    for (let c = 0; c < m; c++) {
      let s = kernel(obs[i]!.x, grid[c]!, p);
      for (let q = 0; q < i; q++) s -= l[i * n + q]! * v[q * m + c]!;
      v[i * m + c] = s / l[i * n + i]!;
    }
  }
  return { n, m, v, w };
}

/** Posterior mean and standard deviation of the underlying curve on a grid. */
export function fit(
  obs: readonly Observation[],
  grid: ArrayLike<number>,
  p: GpParams = PARAMS,
): Posterior {
  const { n, m, v, w } = solve(obs, grid, p);
  const mean = new Float64Array(m);
  const sd = new Float64Array(m);
  for (let c = 0; c < m; c++) {
    let mu = p.mean;
    let variance = p.signal * p.signal;
    for (let i = 0; i < n; i++) {
      const vic = v[i * m + c]!;
      mu += vic * w[i]!;
      variance -= vic * vic;
    }
    mean[c] = mu;
    sd[c] = Math.sqrt(Math.max(variance, 0));
  }
  return { mean, sd };
}

/**
 * Whole curves drawn from the posterior, as offsets from its mean.
 * `z` holds one standard-normal vector of grid length per draw, row by row.
 * Reusing the same z after a new observation morphs each curve instead of
 * replacing it.
 */
export function drawOffsets(
  obs: readonly Observation[],
  grid: ArrayLike<number>,
  z: Float64Array,
  p: GpParams = PARAMS,
): Float64Array {
  const { n, m, v } = solve(obs, grid, p);
  const cov = new Float64Array(m * m);
  const jitter = p.signal * p.signal * 1e-6;
  for (let a = 0; a < m; a++) {
    for (let b = 0; b <= a; b++) {
      let s = kernel(grid[a]!, grid[b]!, p);
      for (let i = 0; i < n; i++) s -= v[i * m + a]! * v[i * m + b]!;
      cov[a * m + b] = s + (a === b ? jitter : 0);
      cov[b * m + a] = cov[a * m + b]!;
    }
  }
  const l = cholesky(cov, m);
  const count = z.length / m;
  const out = new Float64Array(z.length);
  for (let d = 0; d < count; d++) {
    for (let a = 0; a < m; a++) {
      let s = 0;
      for (let b = 0; b <= a; b++) s += l[a * m + b]! * z[d * m + b]!;
      out[d * m + a] = s;
    }
  }
  return out;
}

/** Average posterior standard deviation between two dates. */
export function averageSd(
  obs: readonly Observation[],
  from: number,
  to: number,
  p: GpParams = PARAMS,
  steps = 160,
): number {
  const grid = Float64Array.from({ length: steps }, (_, i) => from + ((to - from) * i) / (steps - 1));
  const { sd } = fit(obs, grid, p);
  return sd.reduce((a, b) => a + b, 0) / steps;
}

/** Decimal year, so that dates can sit on a linear axis. */
export function toYear(date: Date): number {
  const y = date.getUTCFullYear();
  const start = Date.UTC(y, 0, 1);
  return y + (date.getTime() - start) / (Date.UTC(y + 1, 0, 1) - start);
}

/** Small seeded generator, so the static is the same static on every visit. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal numbers (Box–Muller). */
export function gaussians(count: number, random: () => number): Float64Array {
  const out = new Float64Array(count);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - random()));
    const t = 2 * Math.PI * random();
    out[i] = r * Math.cos(t);
    if (i + 1 < count) out[i + 1] = r * Math.sin(t);
  }
  return out;
}
