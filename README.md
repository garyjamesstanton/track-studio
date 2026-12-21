# Track Studio — Local AI Vocal Remover & Pitch Shifter

A 100% browser-local web app for PC and mobile phones that lets you:

1. **Strip vocals with AI** (`web-audio-separation` + `onnxruntime-web` MDX-Net models) while keeping the backing instruments clean — with a live **Vocal Level** slider (`0%` to `100%`) and quick presets (*No Vocals*, *Guide 15%*, *Original*).
2. **Show & adjust pitch live** (`signalsmith-stretch` WASM AudioWorklet) from `−12` to `+12` semitones (plus optional ±50¢ fine-tuning), with both **Song Key Detection** (`Original → Playing Key`) and a **Live Pitch Meter** (note, Hz, and tuning needle).
3. **Customize & save settings** automatically in `localStorage` (toggle Song Key, Live Pitch Meter, Fine-Tune slider, A/B Loop, AI model choice, Formant Compensation, and WAV/MP3 export).
4. **Export the final result** offline to **WAV** (lossless, instant) or **MP3 (192 kbps)**.

Everything runs locally on your device — no server backend and no audio uploads.

## Quick Start

Requires Node.js 18+.

```bash
npm install
npm run dev
```

Open the local URL shown by Vite in Chrome, Edge, Safari, or Firefox.

## Production Build & Static Hosting

```bash
npm run build
```

Upload the generated `dist/` folder to **Cloudflare Pages**, **Netlify**, or any static web server.

### Multi-Threaded CPU Acceleration (`_headers`)

`public/_headers` is already included with:

```text
/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
```

These headers unlock `SharedArrayBuffer` so devices without WebGPU run AI vocal removal **4–8× faster** via multi-threaded WASM.

## AI Models (Cached Locally After First Use)

- **`UVR_MDXNET_KARA_2`** (~30 MB, default) — Karaoke model: strips the lead vocal while keeping backing harmonies intact. Fastest on phones.
- **`UVR-MDX-NET-Voc_FT`** (~67 MB) — Strips both lead and backing vocals.
- **`Kim_Vocal_2`** (~67 MB) — Alternative full-removal model.

You can switch models or clear the local model cache anytime from the **Settings** drawer.
