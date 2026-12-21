# Track Studio — Local AI Vocal Remover, Pitch Shifter & Tempo Controller

A 100% browser-local web app for desktop and mobile devices — no server backend, no accounts, and no audio uploads. Everything (AI vocal separation, audio processing, project storage, and WAV/MP3 export) runs directly on your device.

**Live App:** [https://music.burnshome.uk](https://music.burnshome.uk)

---

## Features

### 1. Local Projects & Folders Library
- **Home Library (IndexedDB — Bit-Exact 32-bit Float):** Songs, separated **32-bit IEEE Float** stems (zero quantization noise, zero peak clipping), detected musical keys, stem volumes, pitch/cents, speed, and A/B loop markers are saved locally on your device so you never have to re-run AI separation on the same track.
- **Folders & Organization:** Create nested folders, move projects between folders, search across folders/projects/keys, and easily rename projects and folders inline. Deleting a folder safely moves its contents up to the parent folder.

### 2. Resumable On-Device AI Vocal Separation & Stem Manager
- **7 On-Device AI Models (`onnxruntime-web`):** Choose from fast mobile-friendly Karaoke, high-quality UVR MDX-Net instrumental & vocal specialists (`Inst HQ 4`, `Inst HQ 3`, `Voc FT`, `Kim Vocal 2`, `MDX-Net Main`), or Meta's **HT-Demucs** Hybrid Transformer flagship. Runs via WebGPU when available or multi-threaded WASM (`SharedArrayBuffer`).
- **Multi-Version Stem Library & Live A/B Switching:** Keep separated stems from multiple AI models on the same project in IndexedDB, switch between any saved stem version (or Original Only) live during playback without losing your playhead position, and delete individual stem versions anytime to reclaim storage.
- **Stem Manager Tab & Batch Queue:** View all 7 AI models in a single status table showing which models have saved stems (with quality & disk size), paused checkpoints, or are not yet generated. Tick multiple models, pick your quality tier, and queue them up to run automatically in sequence while you listen or work.
- **Bit-Exact Master Gain Reconstruction:** Restores the AI stem back to the exact original master gain domain and derives the complementary stem directly from the untouched original Float32 mix (`backing + vocals === original` bit-for-bit, with zero artificial re-normalization).
- **Selectable Separation Quality:** Choose **Balanced (25% overlap, faster)**, **High Fidelity (50% overlap, cleaner boundaries & lower bleed)**, or **Studio Ultra (50% overlap + UVR dual-pass phase-inverted denoise for the cleanest possible stems)**.
- **Live Progress Bar & ETA:** Shows streaming model download progress (MB & %), chunk-by-chunk separation progress, elapsed time, and remaining ETA.
- **Background, Pause/Stop & Per-Model Resumable Execution:**
  - **Pause** anytime (from Studio, Stem Manager, or the Home background banner) to finish & save the current chunk's **32-bit float checkpoint** per model in IndexedDB and resume later, or **Stop** to cancel and discard partial progress (while keeping all previously saved stems intact).
  - Navigate back to **Projects** while separation and queued models continue in the background with a live progress banner.
  - If you close the tab or refresh mid-way, Track Studio automatically resumes where it left off with zero precision loss.
  - Uses the **Screen Wake Lock API** (where supported) to keep mobile screens awake during long runs and warns before closing the tab while a job is active.
- **Swap Stems:** One-tap stem swap in case an unusual mix reverses backing and vocal stems.

### 3. Per-Stem Volumes (`0%–150%`) & Auto-Level Shifted Vocals
- **Independent Stem Sliders:** Separate **Vocals** (`0%–150%`, presets: *No Vocals 0%*, *Guide 15%*, *Original 100%*) and **Backing Track** (`0%–150%`, presets: *Mute 0%*, *Half 50%*, *Original 100%*) sliders, plus a **Reset Levels** button. Mute the backing track to solo the isolated vocals.
- **Automatic Vocal Loudness Matching:** Formant-preserved pitch shifting can reduce vocal loudness; Track Studio continuously compares latency-aligned dry vs. wet vocal RMS during active singing passages and smoothly compensates any volume drop (with a live `Auto +X.X dB` indicator) without pumping during silences. Offline exports apply exact active-RMS loudness matching as well.
- **Bit-Transparent Output & Conditional Limiter:** At `≤ 100%` stem levels with no auto-boost, audio routes directly to the output with **zero compression or coloration**. When boosting above `100%` or auto-leveling shifted vocals, a tight `-0.3 dB` hard-knee ceiling limiter engages automatically to catch clipping peaks cleanly.

### 4. Split-Stem Pitch Shifting, Key Detection & Live Tuner
- **Clean Dual-Stretcher DSP (`signalsmith-stretch` WASM AudioWorklet):** Uses two latency-matched stretcher nodes (`blockMs: 120`, `intervalMs: 30`, `splitComputation: true` live; **6× overlap `120 ms / 20 ms`** for offline export):
  - **Backing track** always runs with `formantCompensation: false` so drums, guitars, bass, and keys stay crisp and natural.
  - **Separated vocals** optionally use **Vocal Formant Preservation** so voices keep their natural timbre.
  - **Bit-Transparent Dry Bypass:** At `0 st / 0¢` and `100%` speed, audio bypasses the stretchers completely while the stretcher nodes sleep to save battery.
- **Controls:** `−12` to `+12` semitone coarse stepper plus optional `±50¢` fine-tuning slider.
- **Musical Key & Live Pitch Meter:** Detects the song's key (`Original Key → Playing Key`) and tracks live vocal melody or full-mix pitch (note, Hz, and tuning needle) accurately at any pitch and speed.

### 5. Pitch-Preserving Speed & Tempo Control (`50%–150%`)
- **Coarse & Fine Controls:** `−5%` / `+5%` coarse stepper (`50%–150%`) plus a `±1%` fine-tune slider (`−5%` to `+5%`) with live multiplier readout (e.g., `87%` / `0.87× • Slower`) and **Reset Speed**.
- **Mobile-Friendly Real-Time Time-Stretching:** Combines `AudioBufferSourceNode.playbackRate` with inverse pitch and formant compensation on the dual `SignalsmithStretch` nodes — zero extra mobile RAM duplication, smooth live speed changes without playhead jumps, and natural vocal formants at every speed and pitch combination.

### 6. Studio-Grade Offline Export & Per-Project Settings
- **Waveform Scrubber & A/B Looping:** Tap/drag the waveform, skip `±5s`, or set A/B loop markers (saved per project).
- **Lossless Studio & High-Quality Export:** Renders your exact stem volumes, auto vocal leveling, pitch shift, and speed offline (6× stretcher overlap) into:
  - **WAV 24-bit PCM** (default — 144 dB studio lossless, plays natively everywhere)
  - **WAV 32-bit IEEE Float** (bit-exact lossless master with full floating-point headroom and zero peak scaling)
  - **WAV 16-bit PCM** (CD quality with **TPDF dithering**)
  - **MP3 320 kbps** (maximum CBR MP3 quality with TPDF-dithered input via `@breezystack/lamejs`)
- **Project Settings vs. Global Default Settings:** Opening **Settings** from the Home screen edits **Default Settings** applied to all new projects (`localStorage`). Opening **Settings** inside a project edits **Project Settings** saved to that specific project in IndexedDB (with a one-tap switch to Global Defaults). Changing **AI Separation Model** or **AI Separation Quality** on a project that is separating, paused, or already separated asks for confirmation first and cleanly restarts/re-runs separation if confirmed.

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
    ├── separator.ts            # Local MDX-Net & HT-Demucs AI separation, Dual-Pass Denoise, Wake Lock
    ├── htdemucs.ts             # Browser-optimized HT-Demucs STFT/iSTFT & dual-branch reconstruction
    ├── storage.ts              # IndexedDB v2 store (folders, projects, 32-bit float stems, checkpoints)
    ├── exporter.ts             # Offline pitch/speed rendering, RMS vocal matching, WAV/MP3 export
    ├── pitch.ts                # Musical key detection (Krumhansl-Schmuckler) & YIN live tuner
    ├── settings.ts             # Persistent user preferences & AI model catalog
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

### Fast / Mobile-Friendly
- **`UVR_MDXNET_KARA_2`** (~50 MB, default) — Karaoke model: strips the lead vocal while keeping backing harmonies intact. Fastest on phones.

### High Quality — Full Vocal Removal (MDX-Net)
- **`UVR-MDX-NET-Inst_HQ_4`** (~56 MB) — UVR's latest HQ instrumental specialist for crisp, clean backing tracks with low vocal bleed.
- **`UVR-MDX-NET-Inst_HQ_3`** (~64 MB) — 6144-FFT HQ instrumental specialist tuned for natural instrument tone.
- **`UVR-MDX-NET-Voc_FT`** (~64 MB) — Fine-tuned 7680-FFT vocal specialist; strips both lead and backing vocals.
- **`Kim_Vocal_2`** (~64 MB) — High-accuracy 7680-FFT vocal specialist great for dense pop/rock mixes and clean acapellas.
- **`UVR_MDXNET_Main`** (~64 MB) — Classic all-rounder full vocal-removal model.

### Studio Flagship — Heavy / Slower on Phones (Resumable)
- **`HTDemucs`** (~172 MB, `htdemucs_embedded.onnx`) — Meta's Hybrid Transformer Demucs model. Processes both waveform and complex spectrogram branches through cross-domain Transformers for studio-grade vocal separation and natural drum/instrument preservation. Slower on mobile devices, with automatic per-chunk 32-bit float checkpointing so you can pause, resume across restarts, or stop and switch to a faster model anytime.

You can switch models or separation quality (`Balanced`, `High Fidelity`, `Studio Ultra`), inspect device hardware/storage usage, or clear the local model cache anytime from **Settings** (either globally from Home or per-project inside Studio).
