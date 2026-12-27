import { X0, X1, Y_BOTTOM, Y_TOP, SINCE } from '../lib/domain';
import {
  PARAMS,
  averageSd,
  drawOffsets,
  fit,
  gaussians,
  mulberry32,
  toYear,
  type Observation,
} from '../lib/gp';
import { trace } from '../lib/trace';
import { Field } from './field';

const COLS = 192;
const DRAWS = 48;
const LEARN_SECONDS = 1.5;
/** News travels outwards from the new observation at this pace (seconds per year). */
const WAVE = 0.17;
const NARROW = 700;
const NARROW_WINDOW = 2.4;

type Side = 'right' | 'left' | 'top' | 'bottom' | 'none';

interface Speck {
  id: string;
  x: number;
  y: number;
  /** Where in the static this speck waits, in standard deviations. */
  z: number;
  item: HTMLElement;
  link: HTMLAnchorElement;
  label: HTMLElement;
  /** The line from what happened to what the model settled on. */
  miss: HTMLElement;
  known: boolean;
  /** Current height in pixels. */
  top: number;
}

const need = <T extends Element>(selector: string, from: ParentNode = document): T => {
  const found = from.querySelector<T>(selector);
  if (!found) throw new Error(`Missing ${selector}`);
  return found;
};

const plot = need<HTMLElement>('#plot');
const crosshair = need<HTMLElement>('#crosshair');
const meter = need<HTMLElement>('#uncertainty');
const verdict = need<HTMLElement>('#verdict');
const everything = need<HTMLButtonElement>('#everything');
const ahead = need<HTMLElement>('#contact');
const articles = [...document.querySelectorAll<HTMLElement>('.reader article')];
const placed = [...plot.querySelectorAll<HTMLElement>('[data-at]')];
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
const today = toYear(new Date());

const WAITING = [0.45, -0.7, 0.95, -1.0, 0.2, -0.5, 1.35, -1.3, 0.72, -0.2, 1.05, -0.65];
const specks: Speck[] = [...plot.querySelectorAll<HTMLElement>('.specks li')].map((item, i) => {
  const link = need<HTMLAnchorElement>('a', item);
  // The HTML shows everything as learned, for visitors without JavaScript.
  item.classList.remove('known');
  return {
    id: link.hash.slice(1),
    x: Number(item.dataset.x),
    y: Number(item.dataset.y),
    z: WAITING[i % WAITING.length]!,
    item,
    link,
    label: need<HTMLElement>('span', link),
    miss: need<HTMLElement>('i', item),
    known: false,
    top: Number.NaN,
  };
});

// ---------------------------------------------------------------- the model

const grid = Float64Array.from({ length: COLS }, (_, i) => X0 + ((X1 - X0) * i) / (COLS - 1));
const random = mulberry32(2003);
const zA = gaussians(COLS * DRAWS, random);
const zB = gaussians(COLS * DRAWS, random);

interface Shape {
  mean: Float32Array;
  sd: Float32Array;
  a: Float32Array;
  b: Float32Array;
}
const shape = (): Shape => ({
  mean: new Float32Array(COLS),
  sd: new Float32Array(COLS),
  a: new Float32Array(COLS * DRAWS),
  b: new Float32Array(COLS * DRAWS),
});
const from = shape();
const to = shape();
const now = shape();
const copy = (source: Shape, target: Shape) => {
  target.mean.set(source.mean);
  target.sd.set(source.sd);
  target.a.set(source.a);
  target.b.set(source.b);
};

const observations = (): Observation[] => specks.filter((s) => s.known).map(({ x, y }) => ({ x, y }));

let waveFrom = SINCE;
let waveStart = 0;
let settled = false;

function learn(origin: number, instantly = false): void {
  const obs = observations();
  const { mean, sd } = fit(obs, grid);
  copy(now, from);
  to.mean.set(mean);
  to.sd.set(sd);
  to.a.set(drawOffsets(obs, grid, zA));
  to.b.set(drawOffsets(obs, grid, zB));
  waveFrom = origin;
  waveStart = performance.now();
  settled = false;
  if (instantly || calm.matches) {
    copy(to, now);
    settled = true;
    field?.setModel(now.mean, now.sd, now.a, now.b);
  }
}

/** Overshoots a little, then settles exactly on 1. */
const spring = (p: number): number =>
  p <= 0 ? 0 : p >= 1 ? 1 : 1 - Math.exp(-6 * p) * Math.cos(5 * p) * (1 - p ** 6);

function advanceModel(time: number): void {
  if (settled) return;
  const elapsed = (time - waveStart) / 1000;
  let done = true;
  for (let c = 0; c < COLS; c++) {
    const p = (elapsed - Math.abs(grid[c]! - waveFrom) * WAVE) / LEARN_SECONDS;
    if (p < 1) done = false;
    const e = spring(p);
    now.mean[c] = from.mean[c]! + (to.mean[c]! - from.mean[c]!) * e;
    now.sd[c] = Math.max(0, from.sd[c]! + (to.sd[c]! - from.sd[c]!) * e);
    for (let d = 0; d < DRAWS; d++) {
      const i = d * COLS + c;
      now.a[i] = from.a[i]! + (to.a[i]! - from.a[i]!) * e;
      now.b[i] = from.b[i]! + (to.b[i]! - from.b[i]!) * e;
    }
  }
  settled = done;
  field?.setModel(now.mean, now.sd, now.a, now.b);
}

function sample(values: Float32Array, x: number): number {
  const t = Math.min(Math.max(((x - X0) / (X1 - X0)) * (COLS - 1), 0), COLS - 1.001);
  const i = Math.floor(t);
  return values[i]! + (values[i + 1]! - values[i]!) * (t - i);
}

// ------------------------------------------------------------------ the view

let width = 1;
let height = 1;
const view = { from: X0, to: X1 };
const viewTarget = { from: X0, to: X1 };
const left = (x: number, v = view) => ((x - v.from) / (v.to - v.from)) * width;
const top = (y: number) => ((Y_TOP - y) / (Y_TOP - Y_BOTTOM)) * height;
const timeAt = (px: number) => view.from + (px / width) * (view.to - view.from);

function look(centre: number | null): void {
  if (centre === null || width >= NARROW) {
    viewTarget.from = X0;
    viewTarget.to = X1;
  } else {
    const start = Math.min(Math.max(centre - NARROW_WINDOW / 2, X0), X1 - NARROW_WINDOW);
    viewTarget.from = start;
    viewTarget.to = start + NARROW_WINDOW;
  }
  if (calm.matches) Object.assign(view, viewTarget);
}

const css = (name: string): [number, number, number] => {
  const hex = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

let field: Field | null = null;
try {
  field = new Field(need<HTMLCanvasElement>('#field'), {
    cols: COLS,
    draws: DRAWS,
    specks: Math.round(Math.min(Math.max(window.innerWidth * 78, 26000), 200000)),
    priorSd: PARAMS.signal,
    ink: css('--ink'),
    bone: css('--bone'),
    fit: css('--fit'),
  });
} catch (error) {
  console.warn('Drawing without the particle field:', error);
  document.documentElement.classList.add('no-field');
}

function measure(): void {
  const box = plot.getBoundingClientRect();
  width = box.width;
  height = box.height;
  field?.resize(width, height);
  look(selected && selected !== 'start' ? (specks.find((s) => s.id === selected)?.x ?? null) : null);
  Object.assign(view, viewTarget);
  placeLabels();
}

/** Put each label on whichever side of its speck is freest. */
function placeLabels(): void {
  const dots = specks
    .filter((s) => s.known)
    .map((s) => ({ s, cx: left(s.x, viewTarget), cy: top(s.y) }));
  const plotBox = plot.getBoundingClientRect();
  const taken = [...ahead.querySelectorAll('a')].map((a) => {
    const b = a.getBoundingClientRect();
    return { l: b.left - plotBox.left, t: b.top - plotBox.top, r: b.right - plotBox.left, b: b.bottom - plotBox.top };
  });
  for (const { cx, cy } of dots) taken.push({ l: cx - 9, t: cy - 9, r: cx + 9, b: cy + 9 });

  const order = [...dots].sort((p, q) => Number(q.s.id === selected) - Number(p.s.id === selected));
  for (const { s, cx, cy } of order) {
    const w = s.label.offsetWidth;
    const h = s.label.offsetHeight;
    const options: [Side, number, number][] = [
      ['right', cx + 13, cy - h / 2],
      ['left', cx - 13 - w, cy - h / 2],
      ['top', cx - w / 2, cy - 13 - h],
      ['bottom', cx - w / 2, cy + 13],
    ];
    let best: Side = 'none';
    let bestCost = s.id === selected ? Infinity : 60;
    let bestBox = { l: 0, t: 0, r: 0, b: 0 };
    for (const [side, l, t] of options) {
      const box = { l, t, r: l + w, b: t + h };
      let cost = Math.max(0, 8 - l) * h + Math.max(0, box.r - width + 8) * h;
      for (const o of taken) {
        cost += Math.max(0, Math.min(box.r, o.r) - Math.max(l, o.l)) * Math.max(0, Math.min(box.b, o.b) - Math.max(t, o.t));
      }
      if (cost < bestCost) [best, bestCost, bestBox] = [side, cost, box];
    }
    s.item.dataset.side = best;
    if (best !== 'none') taken.push(bestBox);
  }
}

function placeSpecks(seconds: number, dt: number): void {
  const follow = calm.matches ? 1 : 1 - Math.exp(-dt * 9);
  const spots: { l: number; t: number }[] = specks
    .filter((s) => s.known)
    .map((s) => ({ l: left(s.x), t: top(s.y) }));
  for (const [i, s] of specks.entries()) {
    const l = left(s.x);
    let target: number;
    if (s.known) {
      target = top(s.y);
    } else {
      const sway = calm.matches ? 0 : 0.08 * Math.sin(seconds * 0.5 + i * 1.7);
      target = top(sample(now.mean, s.x) + (s.z + sway) * sample(now.sd, s.x));
      // Its height isn't data until it is observed, so it can make room.
      const push = s.z >= 0 ? -1 : 1;
      for (let tries = 0; tries < 8; tries++) {
        const clash = spots.find((o) => Math.hypot(o.l - l, o.t - target) < 30);
        if (!clash) break;
        target = clash.t + push * Math.sqrt(Math.max(0, 31 ** 2 - (clash.l - l) ** 2));
      }
      spots.push({ l, t: target });
    }
    s.top = Number.isNaN(s.top) ? target : s.top + (target - s.top) * follow;
    s.item.style.transform = `translate(${l.toFixed(1)}px, ${s.top.toFixed(1)}px)`;
    if (s.known) {
      const miss = top(sample(now.mean, s.x)) - s.top;
      s.miss.style.transform = `scaleY(${miss.toFixed(1)})`;
    }
  }
  for (const el of placed) {
    const l = left(Number(el.dataset.at));
    el.style.transform = `translateX(${l.toFixed(1)}px)`;
    if (el.dataset.to) el.style.width = `${(left(Number(el.dataset.to)) - l).toFixed(1)}px`;
  }
}

// ------------------------------------------------------------- the reading

let selected = 'start';
const two = (n: number) => n.toFixed(2);

function show(id: string): void {
  selected = id;
  for (const article of articles) article.hidden = article.id !== id;
  for (const s of specks) {
    if (s.id === id) s.link.setAttribute('aria-current', 'true');
    else s.link.removeAttribute('aria-current');
  }
  document.documentElement.dataset.open = id;
}

let meterShown = PARAMS.signal;
let meterRun = 0;
function updateMeter(): void {
  const goal = averageSd(observations(), SINCE, today);
  const start = meterShown;
  const began = performance.now();
  const run = ++meterRun;
  const step = (time: number) => {
    if (run !== meterRun) return;
    const p = calm.matches ? 1 : Math.min(1, (time - began) / 1100);
    meterShown = start + (goal - start) * (1 - (1 - p) ** 3);
    meter.textContent = `±${two(meterShown)}`;
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);

  const left = specks.filter((s) => !s.known).length;
  everything.textContent = left ? 'Fit everything' : 'Forget everything';
  verdict.textContent = left
    ? `${specks.length - left} of ${specks.length} moments learned`
    : 'It knows everything here, and still can’t see past today.';
}

function open(id: string, remember = true): void {
  const speck = specks.find((s) => s.id === id);
  if (speck && !speck.known) {
    const before = fit(observations(), [speck.x]);
    const surprise = document.querySelector(`#${CSS.escape(id)} .surprise`);
    if (surprise) {
      surprise.textContent = `The model expected ${two(before.mean[0]!)} ± ${two(before.sd[0]!)}. It got ${two(speck.y)}.`;
    }
    speck.known = true;
    speck.item.classList.add('known');
    learn(speck.x);
    updateMeter();
  }
  show(speck || id === 'ahead' ? id : 'start');
  look(id === 'ahead' ? X1 : (speck?.x ?? null));
  placeLabels();
  if (remember && location.hash.slice(1) !== selected) {
    history.pushState(null, '', selected === 'start' ? location.pathname : `#${selected}`);
  }
}

function fitEverything(): void {
  const waiting = specks.filter((s) => !s.known);
  if (!waiting.length) {
    for (const s of specks) {
      s.known = false;
      s.item.classList.remove('known');
    }
    learn(today);
    updateMeter();
    open('start');
    return;
  }
  for (const s of waiting) {
    s.known = true;
    s.item.classList.add('known');
  }
  learn(SINCE);
  updateMeter();
  open('ahead');
  look(null);
  placeLabels();
}

// ------------------------------------------------------------- interaction

plot.addEventListener('click', (event) => {
  if (event.metaKey || event.ctrlKey || event.shiftKey) return;
  const link = (event.target as Element).closest('a');
  if (link) {
    if (!link.hash) return;
    event.preventDefault();
    open(link.hash.slice(1));
    return;
  }
  if (panned) return;
  const box = plot.getBoundingClientRect();
  const px = event.clientX - box.left;
  const py = event.clientY - box.top;
  const near = nearest(px, py);
  if (near) open(near.id);
  else if (timeAt(px) > today) open('ahead');
});

/** The closest speck, so nobody has to hit a dot dead centre. */
function nearest(px: number, py: number): Speck | null {
  const limit = timeAt(px) > today ? 50 : Infinity;
  let best: Speck | null = null;
  let bestDistance = limit;
  for (const s of specks) {
    const d = Math.hypot(left(s.x) - px, s.top - py);
    if (d < bestDistance) [best, bestDistance] = [s, d];
  }
  return best;
}

const month = new Intl.DateTimeFormat('en-GB', { month: 'short', year: 'numeric', timeZone: 'UTC' });
let near: Speck | null = null;
let pointer: { x: number; y: number } | null = null;

function readCrosshair(): void {
  const next = pointer ? nearest(pointer.x, pointer.y) : null;
  if (next !== near) {
    near?.item.classList.remove('near');
    next?.item.classList.add('near');
    near = next;
  }
  crosshair.hidden = !pointer;
  if (!pointer) return;
  const x = timeAt(pointer.x);
  const year = Math.floor(x);
  const when = month.format(new Date(Date.UTC(year, Math.floor((x - year) * 12), 15)));
  crosshair.style.transform = `translateX(${pointer.x}px)`;
  crosshair.classList.toggle('flip', pointer.x > width - 230);
  need('output', crosshair).textContent = `${when}  ${two(sample(now.mean, x))} ± ${two(sample(now.sd, x))}`;
}

let grip: { x: number; from: number } | null = null;
let panned = false;
plot.addEventListener('pointerdown', (event) => {
  panned = false;
  if (event.pointerType !== 'mouse') grip = { x: event.clientX, from: viewTarget.from };
});
plot.addEventListener('pointermove', (event) => {
  if (event.pointerType === 'mouse') {
    const box = plot.getBoundingClientRect();
    pointer = { x: event.clientX - box.left, y: event.clientY - box.top };
    return;
  }
  const span = viewTarget.to - viewTarget.from;
  if (!grip || span > NARROW_WINDOW + 0.01) return;
  const dx = event.clientX - grip.x;
  if (Math.abs(dx) > 8) panned = true;
  if (!panned) return;
  viewTarget.from = Math.min(Math.max(grip.from - (dx / width) * span, X0), X1 - span);
  viewTarget.to = viewTarget.from + span;
  Object.assign(view, viewTarget);
});
for (const type of ['pointerup', 'pointercancel'] as const) {
  plot.addEventListener(type, () => {
    grip = null;
    if (panned) placeLabels();
  });
}
plot.addEventListener('pointerleave', () => (pointer = null));

document.addEventListener('keydown', (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
  const step = event.key === 'ArrowRight' ? 1 : -1;
  const at = specks.findIndex((s) => s.id === selected);
  const index = at === -1 ? (step === 1 ? 0 : specks.length - 1) : at + step;
  const next = specks[index];
  event.preventDefault();
  if (next) {
    open(next.id);
    if (plot.contains(document.activeElement)) next.link.focus();
  } else if (index >= specks.length) {
    open('ahead');
  }
});

everything.addEventListener('click', fitEverything);
need('#home').addEventListener('click', (event) => {
  event.preventDefault();
  open('start');
});
window.addEventListener('popstate', () => open(location.hash.slice(1) || 'start', false));
new ResizeObserver(measure).observe(plot);
document.fonts.ready.then(placeLabels);

// -------------------------------------------------------------------- start

let visible = true;
new IntersectionObserver(([entry]) => (visible = entry?.isIntersecting ?? true)).observe(plot);

learn(today, true);
measure();
open(location.hash.slice(1) || 'start', false);
updateMeter();
document.documentElement.classList.add('ready');

/** Draw fewer specks rather than stutter: measured once now, then watched. */
const FRAME_BUDGET = 8;
let share = field ? Math.min(1, Math.max(0.1, FRAME_BUDGET / field.cost())) : 1;
field?.thin(share);
let slow = 0;
function keepUp(milliseconds: number): void {
  if (milliseconds > 250) return;
  slow = Math.max(0, slow + (milliseconds > 24 ? 1 : -1));
  if (slow > 40 && share > 0.2) {
    share /= 2;
    slow = 0;
    field?.thin(share);
  }
}

/** Without WebGL, the same curve and band as plain lines. */
const still = field ? null : need<SVGSVGElement>('#still');
let drawn = '';
function drawStill(): void {
  if (!still) return;
  const state = `${settled} ${view.from} ${view.to} ${width} ${height}`;
  if (settled && state === drawn) return;
  drawn = state;
  still.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const { line, band } = trace(grid, now.mean, now.sd, left, top);
  need('.still-line', still).setAttribute('d', line);
  need('.still-band', still).setAttribute('d', band);
}

let last = performance.now();
function frame(time: number): void {
  requestAnimationFrame(frame);
  const elapsed = time - last;
  const dt = Math.min(elapsed / 1000, 0.1);
  last = time;
  if (!visible) return;
  keepUp(elapsed);
  const seconds = calm.matches ? 40 : 40 + time / 1000;
  advanceModel(time);
  const ease = 1 - Math.exp(-dt * 5);
  view.from += (viewTarget.from - view.from) * ease;
  view.to += (viewTarget.to - view.to) * ease;
  placeSpecks(seconds, dt);
  readCrosshair();
  drawStill();
  const u = (x: number) => (x - X0) / (X1 - X0);
  field?.render(seconds, u(view.from), u(view.to), pointer ? u(timeAt(pointer.x)) : -1);
}
requestAnimationFrame(frame);
