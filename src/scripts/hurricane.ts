import tiles from '../data/tiles.json';
import { KINDS, match, unpack, type Box } from '../lib/boxes';
import type { Reply, Request } from '../workers/detect';

const need = <T extends Element>(selector: string): T => {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`Missing ${selector}`);
  return found;
};

const lab = need<HTMLElement>('#lab');
const picture = need<HTMLImageElement>('#tile');
const drawing = need<SVGSVGElement>('#boxes');
const run = need<HTMLButtonElement>('#run');
const status = need<HTMLElement>('#status');
const finding = need<HTMLElement>('#finding');
const counts = need<HTMLElement>('#counts');
const least = need<HTMLInputElement>('#least');
const leastShown = need<HTMLOutputElement>('#least-shown');
const people = need<HTMLInputElement>('#people');

const truth = new Map(tiles.map((t) => [t.id, unpack(t.truth)]));
const guesses = new Map<string, Box[]>();
let tile = tiles[0]!.id;
let asked = false;
let broken = false;
const pending = new Set<string>();
let worker: Worker | null = null;

const chosen = (name: string) => need<HTMLInputElement>(`input[name="${name}"]:checked`).value;
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

function rectangle(box: Box, className: string, label: string): string {
  const [l, t, r, b] = box.at;
  const shape = `x="${l}" y="${t}" width="${r - l}" height="${b - t}"`;
  return `<g class="${className}"><title>${label}</title><rect class="halo" ${shape}/><rect ${shape}/></g>`;
}

function draw(): void {
  leastShown.textContent = Number(least.value).toFixed(2);
  const boxes = guesses.get(tile);
  lab.classList.toggle('answered', Boolean(boxes));
  if (!boxes) {
    drawing.innerHTML = '';
    counts.hidden = true;
    if (asked) finding.textContent = 'Looking for damage…';
    return;
  }
  const kind = Number(chosen('kind'));
  const name = KINDS[kind]!;
  const { found, wrong, missed } = match(
    boxes.filter((b) => b.score > Number(least.value)),
    truth.get(tile)!,
    kind,
  );
  const sure = (b: Box) => `${Math.round(b.score * 100)}% sure`;
  drawing.innerHTML = [
    ...(people.checked ? missed.map((b) => rectangle(b, 'missed', `Missed ${name}`)) : []),
    ...wrong.map((b) => rectangle(b, 'wrong', `False alarm, ${sure(b)}`)),
    ...found.map((b) => rectangle(b, 'found', `Found, ${sure(b)}`)),
  ].join('');

  const drawn = found.length + missed.length;
  finding.textContent = drawn
    ? `It found ${found.length} of the ${plural(drawn, `${name}${kind > 1 ? ' building' : ''}`)} we labelled here.`
    : `We labelled no ${name}${kind > 1 ? ' building' : ''}s here${wrong.length ? ', but it sees some anyway.' : ', and it agrees.'}`;
  for (const [key, list] of Object.entries({ found, wrong, missed })) {
    need(`#counts [data-count="${key}"]`).textContent = String(list.length);
  }
  counts.hidden = false;
}

/** Reads its own copy of the picture, so switching tiles can't interrupt it. */
async function pixels(id: string): Promise<Uint8ClampedArray> {
  const image = new Image();
  image.src = need<HTMLInputElement>(`input[name="tile"][value="${id}"]`).dataset.src!;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(image, 0, 0, 512, 512);
  return context.getImageData(0, 0, 512, 512).data;
}

/** The model can't run here. Stop trying, so nobody downloads it again for every tile. */
function giveUp(reason: unknown): void {
  console.warn('Using saved predictions:', reason);
  broken = true;
  for (const { id, saved } of tiles) if (!guesses.has(id)) guesses.set(id, unpack(saved));
  status.textContent = 'The model couldn’t run in this browser, so these are its saved answers from an earlier run.';
  finish();
}

function finish(): void {
  if (!guesses.has(tile)) return;
  run.hidden = true;
  draw();
}

function hear({ data }: MessageEvent<Reply>): void {
  if (broken) return;
  if (data.type === 'progress') {
    status.textContent =
      data.share < 1 ? `Downloading the model, ${Math.round(data.share * 100)}%` : 'Starting the model…';
  } else if (data.type === 'boxes') {
    guesses.set(data.tile, data.boxes);
    status.textContent = `Your device took ${(data.milliseconds / 1000).toFixed(2)} seconds.`;
    finish();
  } else {
    giveUp(data.message);
  }
}

async function ask(): Promise<void> {
  asked = true;
  const id = tile;
  draw();
  if (guesses.has(id) || pending.has(id)) return;
  pending.add(id);
  run.disabled = true;
  try {
    if (!worker) {
      worker = new Worker(new URL('../workers/detect.ts', import.meta.url), { type: 'module' });
      worker.addEventListener('message', hear);
      worker.addEventListener('error', (event) => giveUp(event.message));
      status.textContent = 'Downloading the model…';
    }
    const request: Request = { tile: id, model: lab.dataset.model!, pixels: await pixels(id) };
    worker.postMessage(request, [request.pixels.buffer]);
  } catch (error) {
    giveUp(error);
  }
}

run.addEventListener('click', ask);
for (const input of document.querySelectorAll<HTMLInputElement>('input[name="tile"]')) {
  input.addEventListener('change', () => {
    tile = input.value;
    picture.src = input.dataset.src!;
    draw();
    if (asked) ask();
  });
}
for (const input of document.querySelectorAll('input[name="kind"], #least, #people')) {
  input.addEventListener('input', draw);
}
draw();
