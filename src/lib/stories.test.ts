import { describe, expect, it } from 'vitest';
import { FRUIT, mine, randomBaskets } from './baskets';
import { decode, KINDS, match, overlap, suppress, unpack, type Box } from './boxes';
import tiles from '../data/tiles.json';
import training from '../data/training.json';
import { mulberry32 } from './gp';
import { examplesNeeded, gapMargin, margin } from './margin';

const box = (kind: number, score: number, ...at: Box['at']): Box => ({ kind, score, at });

describe('boxes', () => {
  it('measures overlap', () => {
    expect(overlap([0, 0, 10, 10], [0, 0, 10, 10])).toBe(1);
    expect(overlap([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3);
    expect(overlap([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
  });

  it('drops weaker duplicates of the same kind only', () => {
    const kept = suppress([
      box(0, 0.5, 0, 0, 10, 10),
      box(0, 0.9, 0, 0, 10, 9),
      box(1, 0.4, 0, 0, 10, 10),
      box(0, 0.3, 40, 40, 50, 50),
    ]);
    expect(kept.map((b) => [b.kind, b.score])).toEqual([
      [0, 0.9],
      [1, 0.4],
      [0, 0.3],
    ]);
  });

  it('reads model output and corrects the class names', () => {
    // Two candidates: the first is the model's class 3, the second is too unsure.
    const raw = [100, 300, 50, 300, 20, 10, 40, 10, 0.1, 0.05, 0.2, 0.01, 0.0, 0.02, 0.8, 0.1];
    const found = decode(raw, 2, 0.25);
    expect(found).toHaveLength(1);
    expect(found[0]).toEqual({ kind: 1, score: 0.8, at: [90, 30, 110, 70] });
  });

  it('counts each hand-drawn building at most once', () => {
    const truth = [box(1, 1, 0, 0, 10, 10), box(1, 1, 50, 50, 60, 60), box(0, 1, 80, 80, 90, 90)];
    const guesses = [
      box(1, 0.9, 0, 0, 10, 10),
      box(1, 0.6, 0, 0, 10, 9),
      box(1, 0.5, 80, 80, 90, 90),
    ];
    const homes = match(guesses, truth, 1);
    expect([homes.found.length, homes.wrong.length, homes.missed.length]).toEqual([1, 2, 1]);
    const other = match(guesses, truth, 0);
    expect([other.found.length, other.wrong.length, other.missed.length]).toEqual([0, 0, 1]);
  });

  it('agrees with the scores worked out separately in Python', () => {
    // Damaged homes at 0.25 confidence: drawn, found, false alarms.
    const expected: Record<string, number[]> = {
      '9425': [9, 3, 6],
      '9202': [9, 2, 2],
      '9190': [15, 2, 3],
      '9103': [4, 2, 0],
      '9182': [7, 0, 3],
    };
    for (const [id, [drawn, found, wrong]] of Object.entries(expected)) {
      const tile = tiles.find((t) => t.id === id)!;
      const guesses = unpack(tile.saved).filter((b) => b.score > 0.25);
      const result = match(guesses, unpack(tile.truth), KINDS.indexOf('damaged home'));
      expect([result.found.length + result.missed.length, result.found.length, result.wrong.length]).toEqual([
        drawn,
        found,
        wrong,
      ]);
    }
  });
});

describe('baskets', () => {
  it('draws one to five different fruits', () => {
    for (const basket of randomBaskets(500, mulberry32(4))) {
      expect(basket.length).toBeGreaterThanOrEqual(1);
      expect(basket.length).toBeLessThanOrEqual(5);
      expect(new Set(basket).size).toBe(basket.length);
    }
  });

  it('mines a real pattern when there is one', () => {
    const top = mine([[0, 1], [0, 1], [0, 1], [2], [2, 3], [3]])[0]!;
    expect([top.if, top.then].sort()).toEqual([0, 1]);
    expect(top.confidence).toBe(1);
    expect(top.lift).toBe(2);
  });

  it('finds no pattern in random baskets, given enough of them', () => {
    const rules = mine(randomBaskets(200_000, mulberry32(9)));
    expect(rules).toHaveLength(FRUIT.length * (FRUIT.length - 1));
    for (const rule of rules) expect(Math.abs(rule.lift - 1)).toBeLessThan(0.03);
  });

  it('still finds convincing nonsense in 1,000 of them', () => {
    const winners = new Set<string>();
    for (let seed = 1; seed <= 20; seed++) {
      const top = mine(randomBaskets(1000, mulberry32(seed)))[0]!;
      expect(top.lift).toBeGreaterThan(1.05);
      winners.add([top.if, top.then].sort().join());
    }
    expect(winners.size).toBeGreaterThan(8);
  });
});

describe('margins', () => {
  it('gives about seven points for 200 reviews', () => {
    expect(margin(0.64, 200)).toBeCloseTo(0.0665, 3);
  });

  it('agrees with itself on how many examples are enough', () => {
    const n = examplesNeeded(0.64, 0.61);
    expect(gapMargin(0.64, 0.61, n)).toBeLessThanOrEqual(0.03);
    expect(gapMargin(0.64, 0.61, n - 1)).toBeGreaterThan(0.03);
    expect(n).toBeGreaterThan(1900);
    expect(n).toBeLessThan(2100);
  });
});

describe('training curves', () => {
  it('back the numbers quoted on the page', () => {
    expect(training.small).toHaveLength(50);
    expect(training.large).toHaveLength(36);
    expect(Math.max(...training.small)).toBeCloseTo(0.386, 3);
    expect(Math.max(...training.large)).toBeCloseTo(0.355, 3);
  });
});
