/** Runs the hurricane model off the main thread. Nothing here loads until a visitor asks for it. */
import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { decode, type Box } from '../lib/boxes';

export interface Request {
  tile: string;
  model: string;
  /** 512 × 512 RGBA pixels. */
  pixels: Uint8ClampedArray;
}
export type Reply =
  | { type: 'progress'; share: number }
  | { type: 'boxes'; tile: string; boxes: Box[]; milliseconds: number }
  | { type: 'error'; tile: string; message: string };

const SIZE = 512;
/** Size once unpacked. The server compresses the download, so its own figure would mislead. */
const MODEL_BYTES = 6_105_208;
/** Keep faint guesses too, so the confidence slider has something to reveal. */
const FAINTEST = 0.05;

const reply = (message: Reply) => self.postMessage(message);
let session: Promise<ort.InferenceSession> | null = null;

async function download(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`Model download failed (${response.status})`);
  const parts: Uint8Array[] = [];
  let received = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    reply({ type: 'progress', share: Math.min(1, received / MODEL_BYTES) });
  }
  const bytes = new Uint8Array(received);
  let at = 0;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.length;
  }
  return bytes;
}

async function start(model: string): Promise<ort.InferenceSession> {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.origin).href };
  return ort.InferenceSession.create(await download(model), { executionProviders: ['wasm'] });
}

self.addEventListener('message', async ({ data }: MessageEvent<Request>) => {
  const { tile, model, pixels } = data;
  try {
    session ??= start(model);
    const ready = await session;
    const area = SIZE * SIZE;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      for (let c = 0; c < 3; c++) input[c * area + i] = pixels[i * 4 + c]! / 255;
    }
    const began = performance.now();
    const result = await ready.run({
      [ready.inputNames[0]!]: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]),
    });
    const milliseconds = performance.now() - began;
    const output = result[ready.outputNames[0]!]!;
    const boxes = decode(output.data as Float32Array, output.dims[2]!, FAINTEST);
    reply({ type: 'boxes', tile, boxes, milliseconds });
  } catch (error) {
    session = null;
    reply({ type: 'error', tile, message: String(error) });
  }
});
