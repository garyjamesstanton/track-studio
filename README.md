# Track Studio — Local AI Vocal Remover, Pitch Shifter & Tempo Controller

A 100% browser-local web app for desktop and mobile devices — no server backend, no accounts, and no audio uploads. Everything (AI vocal separation, audio processing, project storage, and WAV/MP3 export) runs directly on your device.

**Live App:** [https://music.burnshome.uk](https://music.burnshome.uk)

---

## Features

### 1. Local Projects & Folders Library
- **Home Library (IndexedDB):** Songs, separated lossless 16-bit PCM stems, detected musical keys, stem volumes, pitch/cents, speed, and A/B loop markers are saved locally on your device so you never have to re-run AI separation on the same track.
- **Folders & Organization:** Create nested folders, move projects between folders, search across folders/projects/keys, and easily rename projects and folders inline. Deleting a folder safely moves its contents up to the parent folder.

### 2. Resumable On-Device AI Vocal Separation
- **MDX-Net Models (`onnxruntime-web`):** Runs via WebGPU when available or multi-threaded WASM (`SharedArrayBuffer`).
- **Live Progress Bar & ETA:** Shows streaming model download progress (MB & %), chunk-by-chunk separation progress, elapsed time, and remaining ETA.
- **Background & Resumable Execution:**
  - Navigate back to **Projects** while separation continues in the background with a live progress banner.
  - Saves each completed chunk as a checkpoint in IndexedDB — if you close the tab or refresh mid-way (including during a **Re-run AI**), Track Studio remembers your progress and automatically resumes where it left off when reopened.
  - Uses the **Screen Wake Lock API** (where supported) to keep mobile screens awake during long runs and warns before closing the tab while a job is active.
- **Swap Stems:** One-tap stem swap in case an unusual mix reverses backing and vocal stems.

### 3. Per-Stem Volumes (`0%–150%`) & Auto-Level Shifted Vocals
- **Independent Stem Sliders:** Separate **Vocals** (`0%–150%`, presets: *No Vocals 0%*, *Guide 15%*, *Original 100%*) and **Backing Track** (`0%–150%`, presets: *Mute 0%*, *Half 50%*, *Original 100%*) sliders, plus a **Reset Levels** button. Mute the backing track to solo the isolated vocals.
- **Automatic Vocal Loudness Matching:** Formant-preserved pitch shifting can reduce vocal loudness; Track Studio continuously compares latency-aligned dry vs. wet vocal RMS during active singing passages and smoothly compensates any volume drop (with a live `Auto +X.X dB` indicator) without pumping during silences. Offline exports apply exact active-RMS loudness matching as well.
- **Safety Output Limiter:** A transparent ceiling limiter (`DynamicsCompressorNode`) prevents harsh digital clipping when boosting stems above `100%` or applying auto-level compensation.

### 4. Split-Stem Pitch Shifting, Key Detection & Live Tuner
- **Clean Dual-Stretcher DSP (`signalsmith-stretch` WASM AudioWorklet):** Uses two latency-matched stretcher nodes (`blockMs: 100`, `intervalMs: 25`, `splitComputation: true`):
  - **Backing track** always runs with `formantCompensation: false` so drums, guitars, bass, and keys stay crisp and natural.
  - **Separated vocals** optionally use **Vocal Formant Preservation** so voices keep their natural timbre.
  - **Bit-Transparent Dry Bypass:** At `0 st / 0¢` and `100%` speed, audio bypasses the stretchers completely while the stretcher nodes sleep to save battery.
- **Controls:** `−12` to `+12` semitone coarse stepper plus optional `±50¢` fine-tuning slider.
- **Musical Key & Live Pitch Meter:** Detects the song's key (`Original Key → Playing Key`) and tracks live vocal melody or full-mix pitch (note, Hz, and tuning needle) accurately at any pitch and speed.

### 5. Pitch-Preserving Speed & Tempo Control (`50%–150%`)
- **Coarse & Fine Controls:** `−5%` / `+5%` coarse stepper (`50%–150%`) plus a `±1%` fine-tune slider (`−5%` to `+5%`) with live multiplier readout (e.g., `87%` / `0.87× • Slower`) and **Reset Speed**.
- **Mobile-Friendly Real-Time Time-Stretching:** Combines `AudioBufferSourceNode.playbackRate` with inverse pitch and formant compensation on the dual `SignalsmithStretch` nodes — zero extra mobile RAM duplication, smooth live speed changes without playhead jumps, and natural vocal formants at every speed and pitch combination.

### 6. Offline Export & Practice Tools
- **Waveform Scrubber & A/B Looping:** Tap/drag the waveform, skip `±5s`, or set A/B loop markers (saved per project).
- **Offline WAV & MP3 Export:** Renders your exact stem volumes, auto vocal leveling, pitch shift, and speed offline to lossless **16-bit WAV** or **192 kbps MP3** (`@breezystack/lamejs`), with descriptive auto-generated filenames.
- **Customizable Settings:** All UI visibility toggles (Song Key, Live Pitch Meter & source, Fine-Tune Cents, Speed & Tempo, A/B Loop) and audio options (AI Model, Auto-Run AI, Vocal Formant Preservation, Auto-Level Shifted Vocals, Export Format) are saved automatically in `localStorage`.

---

## Project Structure

```text
├── index.html                  # App shell, Home Library, Studio workspace, and modals
├── public/
│   ├── _headers                # COOP/COEP headers for SharedArrayBuffer WASM threads
│   ├── icon.svg                # App icon
│   └── manifest.json           # PWA manifest
├── vite.config.ts              # Vite config (COOP/COEP dev headers + extern ONNX WASM)
└── src/
    ├── main.ts                 # UI controller, library/project state, background job manager
    ├── audioEngine.ts          # Dual-stretcher live DSP, stem mixer, speed control, auto-leveling
    ├── separator.ts            # Local MDX-Net AI separation, download/chunk progress, Wake Lock
    ├── storage.ts              # IndexedDB v2 store (folders, projects, PCM stems, checkpoints)
    ├── exporter.ts             # Offline pitch/speed rendering, RMS vocal matching, WAV/MP3 export
    ├── pitch.ts                # Musical key detection (Krumhansl-Schmuckler) & YIN live tuner
    ├── settings.ts             # Persistent user preferences (localStorage)
    ├── style.css               # Mobile-first dark UI styling
    └── types/
        └── signalsmith-stretch.d.ts
```

---

## Quick Start

Requires **Node.js 18+** (tested on Node 22).

```bash
npm install
npm run dev
```

Open the local URL shown by Vite in Chrome, Edge, Safari, or Firefox.

---

## Production Build & Cloudflare Pages Deployment

```bash
npm run build
```

This runs TypeScript type-checking (`tsc`) followed by `vite build`, outputting static assets to `dist/`.

### Cloudflare Pages Setup
- **Production branch:** `main` (auto-deploys on push)
- **Build command:** `npm run build`
- **Build output directory:** `dist`
- **Custom domain:** `https://music.burnshome.uk`

### Important Build & Header Details
1. **Multi-Threaded CPU Acceleration (`public/_headers`):**
   ```text
   /*
     Cross-Origin-Opener-Policy: same-origin
     Cross-Origin-Embedder-Policy: require-corp
   ```
   These headers enable `crossOriginIsolated` / `SharedArrayBuffer`, allowing devices without WebGPU to run AI vocal separation **4–8× faster** via multi-threaded WASM.
2. **Cloudflare Pages 25 MiB Asset Limit (`vite.config.ts`):**
   `vite.config.ts` enables the `onnxruntime-web-use-extern-wasm` export condition so Vite does not bundle the 28 MiB ONNX WASM binary into `dist/assets/`. Instead, `onnxruntime-web` loads its WASM runtime from jsDelivr CDN (which serves `Cross-Origin-Resource-Policy: cross-origin` headers compatible with COEP).

---

## AI Models (Cached Locally After First Use)

- **`UVR_MDXNET_KARA_2`** (~50 MB, default) — Karaoke model: strips the lead vocal while keeping backing harmonies intact. Fastest on phones.
- **`UVR-MDX-NET-Voc_FT`** (~67 MB) — Strips both lead and backing vocals.
- **`Kim_Vocal_2`** (~67 MB) — Alternative full vocal-removal model.

You can switch models, inspect device hardware/storage usage, or clear the local model cache anytime from the **Settings** drawer.
