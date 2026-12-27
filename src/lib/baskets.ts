/** The shop app's recommendation engine, and the random baskets it learned from. */

export const FRUIT = [
  'apple',
  'banana',
  'orange',
  'grape',
  'strawberry',
  'peach',
  'kiwi',
  'mango',
  'pineapple',
] as const;

export type Basket = readonly number[];

export interface Rule {
  if: number;
  then: number;
  /** Baskets holding both. */
  both: number;
  /** Of the baskets with the first fruit, the share that also hold the second. */
  confidence: number;
  /** Confidence compared with how common the second fruit is anyway. 1 means no pattern. */
  lift: number;
}

/** One to five different fruits, all equally likely: what the original script did. */
export function randomBaskets(count: number, random: () => number): Basket[] {
  return Array.from({ length: count }, () => {
    const pool = FRUIT.map((_, i) => i);
    const size = 1 + Math.floor(random() * 5);
    return Array.from({ length: size }, () => pool.splice(Math.floor(random() * pool.length), 1)[0]!);
  });
}

/** Every "people who buy this also buy that" rule, most convincing first. */
export function mine(baskets: readonly Basket[]): Rule[] {
  const n = FRUIT.length;
  const alone = new Array<number>(n).fill(0);
  const together = new Array<number>(n * n).fill(0);
  for (const basket of baskets) {
    for (const a of basket) {
      alone[a]!++;
      for (const b of basket) if (a !== b) together[a * n + b]!++;
    }
  }
  const rules: Rule[] = [];
  for (let a = 0; a < n; a++) {
    for (let b = 0; b < n; b++) {
      const both = together[a * n + b]!;
      if (a === b || !both) continue;
      const confidence = both / alone[a]!;
      rules.push({ if: a, then: b, both, confidence, lift: confidence / (alone[b]! / baskets.length) });
    }
  }
  return rules.sort((p, q) => q.lift - p.lift || q.confidence - p.confidence);
}
