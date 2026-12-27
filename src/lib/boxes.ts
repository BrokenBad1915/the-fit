/** Turning raw YOLO output into boxes, and scoring those boxes honestly. */

export const KINDS = ['undamaged home', 'damaged home', 'undamaged commercial', 'damaged commercial'] as const;

/**
 * The trained model numbers its classes in a different order from KINDS, and the
 * names stored inside it are attached to the wrong numbers. This table comes from
 * matching the training labels to the original hand-drawn ones: the totals agree
 * exactly (278, 2767, 65 and 553 buildings).
 */
export const MODEL_TO_KIND = [2, 0, 3, 1] as const;

export interface Box {
  kind: number;
  /** How sure the model is, 0 to 1. Boxes drawn by people are 1. */
  score: number;
  /** Left, top, right, bottom, in pixels of the 512 px tile. */
  at: [number, number, number, number];
}

export function overlap(a: Box['at'], b: Box['at']): number {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const shared = w * h;
  const total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared;
  return total > 0 ? shared / total : 0;
}

/** Keep the surest box wherever several of the same kind pile up. */
export function suppress(boxes: readonly Box[], limit = 0.7): Box[] {
  const kept: Box[] = [];
  for (const box of [...boxes].sort((a, b) => b.score - a.score)) {
    if (kept.every((k) => k.kind !== box.kind || overlap(k.at, box.at) <= limit)) kept.push(box);
  }
  return kept;
}

/** YOLOv8 output is [centre x, centre y, width, height, ...class scores] × candidates. */
export function decode(output: ArrayLike<number>, candidates: number, least: number): Box[] {
  const classes = MODEL_TO_KIND.length;
  const found: Box[] = [];
  for (let i = 0; i < candidates; i++) {
    let best = 0;
    let score = -1;
    for (let c = 0; c < classes; c++) {
      const s = output[(4 + c) * candidates + i]!;
      if (s > score) [best, score] = [c, s];
    }
    if (score <= least) continue;
    const x = output[i]!;
    const y = output[candidates + i]!;
    const w = output[2 * candidates + i]! / 2;
    const h = output[3 * candidates + i]! / 2;
    found.push({ kind: MODEL_TO_KIND[best]!, score, at: [x - w, y - h, x + w, y + h] });
  }
  return suppress(found);
}

export interface Match {
  /** The model's boxes that sit on a building people drew. */
  found: Box[];
  /** The model's boxes that match nothing people drew. */
  wrong: Box[];
  /** Buildings people drew that the model didn't find. */
  missed: Box[];
}

/** Compare with the hand labels: same kind, at least half overlapping, each used once. */
export function match(guesses: readonly Box[], truth: readonly Box[], kind: number): Match {
  const missed = truth.filter((t) => t.kind === kind);
  const found: Box[] = [];
  const wrong: Box[] = [];
  for (const guess of guesses.filter((g) => g.kind === kind).sort((a, b) => b.score - a.score)) {
    let best = -1;
    let most = 0.5;
    missed.forEach((t, i) => {
      const o = overlap(guess.at, t.at);
      if (o >= most) [best, most] = [i, o];
    });
    if (best === -1) {
      wrong.push(guess);
    } else {
      found.push(guess);
      missed.splice(best, 1);
    }
  }
  return { found, wrong, missed };
}

/** Boxes are stored as [kind, score, left, top, right, bottom]. */
export function unpack(rows: readonly (readonly number[])[]): Box[] {
  return rows.map(([kind, score, l, t, r, b]) => ({ kind: kind!, score: score!, at: [l!, t!, r!, b!] }));
}
