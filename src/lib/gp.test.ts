import { describe, expect, it } from 'vitest';
import {
  PARAMS,
  averageSd,
  cholesky,
  drawOffsets,
  fit,
  gaussians,
  mulberry32,
  toYear,
  type Observation,
} from './gp';

const TODAY = 2026.98;
const obs: Observation[] = [
  { x: 2021.7, y: 0.22 },
  { x: 2022.2, y: 0.38 },
  { x: 2024.19, y: 0.62 },
  { x: 2024.58, y: 0.76 },
  { x: 2024.84, y: 0.42 },
  { x: 2025.13, y: 0.74 },
  { x: 2026.78, y: 0.5 },
];
const grid = Float64Array.from({ length: 192 }, (_, i) => 2021.3 + (8 * i) / 191);

describe('cholesky', () => {
  it('reproduces the matrix it factored', () => {
    const a = Float64Array.from([4, 2, 0.6, 2, 5, 1.5, 0.6, 1.5, 3]);
    const l = cholesky(a, 3);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += l[i * 3 + k]! * l[j * 3 + k]!;
        expect(s).toBeCloseTo(a[i * 3 + j]!, 10);
      }
    }
  });

  it('refuses a matrix that is not positive definite', () => {
    expect(() => cholesky(Float64Array.from([1, 2, 2, 1]), 2)).toThrow();
  });
});

describe('fit', () => {
  it('returns the prior when nothing has been observed', () => {
    const { mean, sd } = fit([], grid);
    for (const m of mean) expect(m).toBeCloseTo(PARAMS.mean, 12);
    for (const s of sd) expect(s).toBeCloseTo(PARAMS.signal, 12);
  });

  it('matches the closed form for a single observation', () => {
    const one = [{ x: 2024, y: 0.8 }];
    const { mean, sd } = fit(one, [2024]);
    const s2 = PARAMS.signal ** 2;
    const gain = s2 / (s2 + PARAMS.noise ** 2);
    expect(mean[0]).toBeCloseTo(PARAMS.mean + gain * (0.8 - PARAMS.mean), 12);
    expect(sd[0]).toBeCloseTo(Math.sqrt(s2 * (1 - gain)), 12);
  });

  it('passes near every observation', () => {
    const { mean } = fit(obs, obs.map((o) => o.x));
    obs.forEach((o, i) => expect(Math.abs(mean[i]! - o.y)).toBeLessThan(2 * PARAMS.noise));
  });

  it('never becomes less certain anywhere when a point is added', () => {
    for (let seed = 1; seed <= 20; seed++) {
      const random = mulberry32(seed);
      const order = [...obs].sort(() => random() - 0.5);
      let before = fit([], grid).sd;
      for (let k = 1; k <= order.length; k++) {
        const after = fit(order.slice(0, k), grid).sd;
        after.forEach((s, i) => expect(s).toBeLessThanOrEqual(before[i]! + 1e-9));
        before = after;
      }
    }
  });

  it('opens into a widening cone after today', () => {
    const ahead = Array.from({ length: 24 }, (_, i) => TODAY + i * 0.1);
    const { sd } = fit(obs, ahead);
    for (let i = 1; i < sd.length; i++) expect(sd[i]!).toBeGreaterThanOrEqual(sd[i - 1]! - 1e-12);
    expect(sd[0]!).toBeLessThan(0.6 * PARAMS.signal);
    expect(sd[sd.length - 1]!).toBeGreaterThan(0.99 * PARAMS.signal);
  });
});

describe('drawOffsets', () => {
  it('has the spread the posterior claims', () => {
    const coarse = Float64Array.from({ length: 48 }, (_, i) => 2021.3 + (8 * i) / 47);
    const count = 4000;
    const offsets = drawOffsets(obs, coarse, gaussians(count * 48, mulberry32(7)));
    const { sd } = fit(obs, coarse);
    for (let c = 0; c < 48; c++) {
      let sum = 0;
      for (let d = 0; d < count; d++) sum += offsets[d * 48 + c]! ** 2;
      expect(Math.sqrt(sum / count) / sd[c]!).toBeGreaterThan(0.93);
      expect(Math.sqrt(sum / count) / sd[c]!).toBeLessThan(1.07);
    }
  });

  it('works on the full page grid, with and without data', () => {
    const z = gaussians(192 * 4, mulberry32(3));
    for (const o of [[], obs]) {
      expect(drawOffsets(o, grid, z).every(Number.isFinite)).toBe(true);
    }
  });
});

describe('averageSd', () => {
  it('only ever falls as the visitor explores', () => {
    let last = averageSd([], 2021.7, TODAY);
    expect(last).toBeCloseTo(PARAMS.signal, 10);
    for (let k = 1; k <= obs.length; k++) {
      const next = averageSd(obs.slice(0, k), 2021.7, TODAY);
      expect(next).toBeLessThan(last);
      last = next;
    }
  });
});

describe('toYear', () => {
  it('puts dates on a linear axis', () => {
    expect(toYear(new Date('2024-01-01'))).toBe(2024);
    expect(toYear(new Date('2024-07-02'))).toBeCloseTo(2024.5, 2);
    expect(toYear(new Date('2025-12-31'))).toBeLessThan(2026);
  });
});
