import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    // Keep WASM loaders untouched so ONNX Runtime Web & web-audio-separation locate their binaries cleanly
    exclude: ['onnxruntime-web', 'web-audio-separation'],
  },
  build: {
    target: 'es2022',
  },
});
