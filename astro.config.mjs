import { defineConfig } from 'astro/config';

export default defineConfig({
  devToolbar: { enabled: false },
  // The default drops the space between a word and a link on the next line.
  compressHTML: true,
  vite: {
    // The runtime finds its WebAssembly file by URL, which pre-bundling would break.
    optimizeDeps: { exclude: ['onnxruntime-web'] },
    worker: { format: 'es' },
  },
});
