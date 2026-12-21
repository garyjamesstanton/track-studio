import { defineConfig, defaultClientConditions } from 'vite';

export default defineConfig({
  resolve: {
    // Use onnxruntime-web's external WASM entrypoint (ort.min.mjs) since web-audio-separation
    // loads WASM binaries from jsDelivr CDN; avoids bundling a >25 MiB .wasm into dist/assets/
    // which exceeds Cloudflare Pages' 25 MiB per-file asset limit.
    conditions: [...defaultClientConditions, 'onnxruntime-web-use-extern-wasm'],
  },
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
