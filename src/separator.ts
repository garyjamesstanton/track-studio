import * as ort from 'onnxruntime-web';
import {
  AudioUtils,
  MDXSeparator,
  SeparationStage,
  type SeparationProgress as LibSeparationProgress,
} from 'web-audio-separation';
import {
  extractHtDemucsTrackWaveform,
  HTDEMUCS_SAMPLE_RATE,
  HTDEMUCS_SEGMENT_SAMPLES,
  HTDEMUCS_SPEC_BINS,
  HTDEMUCS_SPEC_FRAMES,
  HTDEMUCS_VOCALS_TRACK_INDEX,
  prepareHtDemucsInputs,
} from './htdemucs';
import {
  getAiModelInfo,
  type AiModelId,
  type AiModelInfo,
  type SeparationQuality,
} from './settings';
import {
  clearSeparationCheckpoint,
  decodeCheckpointChunkBlob,
  initSeparationCheckpoint,
  loadSeparationCheckpoint,
  saveSeparationCheckpointChunk,
} from './storage';

export type SeparationAbortReason = 'pause' | 'cancel' | 'restart';

export class SeparationAbortedError extends Error {
  public readonly reason: SeparationAbortReason;
  constructor(reason: SeparationAbortReason = 'cancel') {
    super(
      reason === 'pause'
        ? 'Vocal separation paused.'
        : reason === 'restart'
          ? 'Restarting vocal separation with updated settings.'
          : 'Vocal separation stopped.'
    );
    this.name = 'SeparationAbortedError';
    this.reason = reason;
  }
}

function getAbortReason(signal?: AbortSignal): SeparationAbortReason {
  const r = signal?.reason;
  if (r === 'pause' || r === 'cancel' || r === 'restart') return r;
  return 'cancel';
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new SeparationAbortedError(getAbortReason(signal));
  }
}

export interface SeparationResult {
  instrumental: AudioBuffer;
  vocals: AudioBuffer;
  modelId: AiModelId;
  separationQuality: SeparationQuality;
}

export interface SeparationProgress {
  stage: 'downloading-model' | 'initializing' | 'separating' | 'writing-output' | 'decoding';
  message: string;
  /** 0–100 determinate percentage, or null for indeterminate bar */
  percent: number | null;
  /** Optional secondary line such as MB downloaded or chunk count + ETA */
  detail?: string;
  /** Current chunk count when demixing */
  completedChunks?: number;
  totalChunks?: number;
}

export interface SeparateAudioOptions {
  file: File;
  modelId: AiModelId;
  separationQuality?: SeparationQuality;
  audioCtx: AudioContext;
  projectId?: string | null;
  /** When false, clears any existing partial checkpoint and starts from chunk 1. Default true. */
  resumeFromCheckpoint?: boolean;
  durationSeconds?: number;
  signal?: AbortSignal;
  onProgress?: (progress: SeparationProgress) => void;
}

const MODEL_CACHE_NAME = 'web-demix2-models';

function formatMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return 'almost done';
  const s = Math.ceil(seconds);
  if (s < 60) return `~${s}s left`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `~${m}m ${rem}s left` : `~${m}m left`;
}

async function detectWebGpuAvailable(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) return false;
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
    const adapter = await gpu?.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

interface WakeLockSentinelLike {
  released?: boolean;
  release: () => Promise<void>;
}

/**
 * Acquires a Screen Wake Lock while AI separation is running so mobile devices
 * don't sleep and suspend the tab mid-run. Automatically re-acquires when returning
 * to the tab and releases cleanly on finish.
 */
async function acquireWakeLockController(): Promise<{ release: () => void; active: boolean }> {
  const nav = navigator as Navigator & {
    wakeLock?: { request: (type: 'screen') => Promise<WakeLockSentinelLike> };
  };
  if (typeof navigator === 'undefined' || !nav.wakeLock) {
    return { release: () => {}, active: false };
  }

  let sentinel: WakeLockSentinelLike | null = null;
  let stopped = false;

  const tryAcquire = async (): Promise<boolean> => {
    if (stopped || document.visibilityState !== 'visible') return false;
    try {
      sentinel = await nav.wakeLock!.request('screen');
      return true;
    } catch {
      return false;
    }
  };

  const onVisibilityChange = () => {
    if (!stopped && document.visibilityState === 'visible') {
      void tryAcquire();
    }
  };

  document.addEventListener('visibilitychange', onVisibilityChange);
  const active = await tryAcquire();

  return {
    active,
    release: () => {
      stopped = true;
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (sentinel && !sentinel.released) {
        void sentinel.release().catch(() => {});
      }
      sentinel = null;
    },
  };
}

/**
 * Checks whether the model is already in CacheStorage.
 * If not, downloads it with streaming byte progress and stores it in CacheStorage
 * so future runs get an immediate cache hit without re-downloading.
 * Also returns the downloaded Blob if needed (e.g. when CacheStorage quota rejects a large model).
 */
async function ensureModelCachedWithProgress(
  modelInfo: AiModelInfo,
  onProgress?: (progress: SeparationProgress) => void,
  signal?: AbortSignal,
  returnBlobIfUncached = false
): Promise<{ downloadedNow: boolean; cached: boolean; blob: Blob | null }> {
  throwIfAborted(signal);
  const modelUrl = modelInfo.downloadUrl;
  const label = modelInfo.shortLabel;

  let cache: Cache | null = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const hit = await cache.match(modelUrl);
      if (hit) {
        return { downloadedNow: false, cached: true, blob: null };
      }
    } catch {
      cache = null;
    }
  } else if (!returnBlobIfUncached) {
    onProgress?.({
      stage: 'downloading-model',
      message: `Downloading ${label}…`,
      percent: null,
      detail: `First run downloads ~${modelInfo.sizeMb} MB model`,
    });
    return { downloadedNow: true, cached: false, blob: null };
  }

  onProgress?.({
    stage: 'downloading-model',
    message: `Downloading ${label}…`,
    percent: 0,
    detail: `Connecting… (~${modelInfo.sizeMb} MB, cached after first run)`,
  });

  let response: Response;
  try {
    response = await fetch(modelUrl, { signal });
  } catch (err) {
    if (signal?.aborted) {
      throw new SeparationAbortedError(getAbortReason(signal));
    }
    throw err;
  }
  if (!response.ok) {
    throw new Error(`Failed to download AI model (${response.status} ${response.statusText})`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes = contentLengthHeader ? Number(contentLengthHeader) : 0;

  let blob: Blob;
  if (!response.body) {
    const buf = await response.arrayBuffer();
    throwIfAborted(signal);
    blob = new Blob([buf], { type: 'application/octet-stream' });
  } else {
    const reader = response.body.getReader();
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    let loadedBytes = 0;
    let lastReportAt = 0;

    while (true) {
      throwIfAborted(signal);
      let readRes: ReadableStreamReadResult<Uint8Array>;
      try {
        readRes = await reader.read();
      } catch (err) {
        if (signal?.aborted) {
          throw new SeparationAbortedError(getAbortReason(signal));
        }
        throw err;
      }
      const { done, value } = readRes;
      if (done) break;
      if (value) {
        chunks.push(value as Uint8Array<ArrayBuffer>);
        loadedBytes += value.byteLength;

        const now = performance.now();
        if (now - lastReportAt >= 120) {
          lastReportAt = now;
          if (totalBytes > 0) {
            const frac = Math.min(1, loadedBytes / totalBytes);
            onProgress?.({
              stage: 'downloading-model',
              message: `Downloading ${label}…`,
              percent: Math.round(frac * 15),
              detail: `${formatMb(loadedBytes)} / ${formatMb(totalBytes)} (${Math.round(frac * 100)}%)`,
            });
          } else {
            onProgress?.({
              stage: 'downloading-model',
              message: `Downloading ${label}…`,
              percent: null,
              detail: `${formatMb(loadedBytes)} downloaded…`,
            });
          }
        }
      }
    }

    throwIfAborted(signal);
    blob = new Blob(chunks, { type: 'application/octet-stream' });
  }

  let cached = false;
  if (cache) {
    try {
      await cache.put(
        modelUrl,
        new Response(blob, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(blob.size),
          },
        })
      );
      cached = true;
    } catch {
      // Ignore storage quota errors; caller can still use returned blob
    }
  }

  onProgress?.({
    stage: 'downloading-model',
    message: `AI model downloaded (${formatMb(blob.size)})`,
    percent: 15,
    detail: cached ? 'Saved to device cache for future songs' : 'Loaded in memory for this run',
  });

  return {
    downloadedNow: true,
    cached,
    blob: returnBlobIfUncached || !cached ? blob : null,
  };
}

// ---------------- Audio Math Helpers ----------------

function peakAmplitude(channels: Float32Array[]): number {
  let max = 0;
  for (const ch of channels) {
    for (let i = 0; i < ch.length; i++) {
      const v = Math.abs(ch[i]);
      if (v > max) max = v;
    }
  }
  return max;
}

function scaleChannels(channels: Float32Array[], factor: number): Float32Array[] {
  return channels.map((ch) => {
    const out = new Float32Array(ch.length);
    for (let i = 0; i < ch.length; i++) {
      out[i] = ch[i] * factor;
    }
    return out;
  });
}

function subtractStem(mix: Float32Array[], primary: Float32Array[], compensate: number): Float32Array[] {
  const numCh = Math.max(mix.length, primary.length);
  const len = Math.max(mix[0]?.length ?? 0, primary[0]?.length ?? 0);
  const out: Float32Array[] = [];
  for (let c = 0; c < numCh; c++) {
    const m = mix[c];
    const p = primary[c];
    const dst = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      const mv = m && i < m.length ? m[i] : 0;
      const pv = p && i < p.length ? p[i] : 0;
      dst[i] = mv - pv * compensate;
    }
    out.push(dst);
  }
  return out;
}

function hannWindow(size: number): Float32Array {
  const parity = 1 - (size % 2);
  const win = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (size + parity - 1));
  }
  return win;
}

/**
 * Strictly positive triangular overlap-add window matching Meta Demucs's
 * apply_model() transition weighting (peaks at center of segment, tapers smoothly
 * toward boundaries without ever hitting zero at sample 0 or the final sample).
 */
function demucsTriangularWindow(size: number): Float32Array {
  const win = new Float32Array(size);
  const half = Math.floor(size / 2);
  for (let i = 0; i < half; i++) {
    win[i] = (i + 1) / half;
  }
  const rem = size - half;
  for (let i = half; i < size; i++) {
    win[i] = (size - i) / rem;
  }
  return win;
}

/**
 * Runs a single chunk through the model, optionally applying UVR dual-pass
 * phase-inverted denoising: 0.5 * (model(x) - model(-x)).
 * Cancels nonlinear neural artifacts/buzz while preserving true audio at unity gain.
 */
async function runChunkWithOptionalDenoise(
  runSinglePass: (input: Float32Array) => Promise<Float32Array>,
  chunkInput: Float32Array,
  useDenoise: boolean,
  signal?: AbortSignal
): Promise<Float32Array> {
  const outPos = await runSinglePass(chunkInput);
  if (!useDenoise) return outPos;

  // Respond promptly to Pause/Stop/Restart between the two passes
  throwIfAborted(signal);

  const inverted = new Float32Array(chunkInput.length);
  for (let i = 0; i < chunkInput.length; i++) {
    inverted[i] = -chunkInput[i];
  }
  const outNeg = await runSinglePass(inverted);

  const denoised = new Float32Array(outPos.length);
  for (let i = 0; i < outPos.length; i++) {
    denoised[i] = 0.5 * (outPos[i] - outNeg[i]);
  }
  return denoised;
}

function channelsToAudioBuffer(channels: Float32Array[], sampleRate: number): AudioBuffer {
  const numCh = Math.min(2, channels.length);
  const len = channels[0]?.length ?? 0;
  const buf = new AudioBuffer({ length: len, numberOfChannels: numCh, sampleRate });
  for (let c = 0; c < numCh; c++) {
    const dest = buf.getChannelData(c);
    dest.set(channels[c]);
  }
  return buf;
}

/**
 * Estimates low-frequency (<180 Hz) energy using a simple 1-pole low-pass filter.
 * Instrumental tracks consistently carry much stronger sub-bass energy (kick + bass)
 * than isolated vocal tracks, letting us verify stem assignment reliably.
 */
function measureLowBassEnergy(buffer: AudioBuffer): number {
  const ch = buffer.getChannelData(0);
  const rc = 1 / (2 * Math.PI * 180);
  const dt = 1 / buffer.sampleRate;
  const alpha = dt / (rc + dt);

  let lp = 0;
  let lowEnergy = 0;
  let totalEnergy = 0;
  const step = Math.max(1, Math.floor(ch.length / 400_000));
  for (let i = 0; i < ch.length; i += step) {
    const x = ch[i];
    lp = lp + alpha * (x - lp);
    lowEnergy += lp * lp;
    totalEnergy += x * x;
  }
  return totalEnergy > 1e-9 ? lowEnergy / totalEnergy : 0;
}

async function decodeBlobUrl(audioCtx: AudioContext, url: string): Promise<AudioBuffer> {
  const res = await fetch(url);
  const arrayBuf = await res.arrayBuffer();
  return audioCtx.decodeAudioData(arrayBuf);
}

function assignStems(
  bufA: AudioBuffer,
  bufB: AudioBuffer,
  modelId: AiModelId
): { instrumental: AudioBuffer; vocals: AudioBuffer } {
  const bassA = measureLowBassEnergy(bufA);
  const bassB = measureLowBassEnergy(bufB);

  if (Math.abs(bassA - bassB) > 0.015) {
    return bassA >= bassB
      ? { instrumental: bufA, vocals: bufB }
      : { instrumental: bufB, vocals: bufA };
  }

  // Fallback to model primary stem convention
  if (getAiModelInfo(modelId).primaryStem === 'Instrumental') {
    return { instrumental: bufA, vocals: bufB };
  }
  return { vocals: bufA, instrumental: bufB };
}

interface MdxInternalAccess {
  nFft: number;
  hopLength: number;
  segmentSize: number;
  overlap: number;
  compensate: number;
  sampleRate: number;
  model?: { release?: () => Promise<void> | void };
  runModel?: (
    batchData: Float32Array,
    batchSize: number,
    chunkSize: number,
    isMatchMix: boolean
  ) => Promise<Float32Array>;
}

function configureOrtWasm(): void {
  const ortVersion = ort.env.versions.web;
  if (ortVersion) {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ortVersion}/dist/`;
  }
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  if (isolated) {
    ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 1, 4);
  }
}

async function createOrtSessionWithFallback(
  modelBytes: Uint8Array,
  preferWebGpu: boolean
): Promise<{ session: ort.InferenceSession; usedWebGpu: boolean }> {
  configureOrtWasm();
  if (preferWebGpu) {
    try {
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'basic',
        logSeverityLevel: 3,
      });
      return { session, usedWebGpu: true };
    } catch (err) {
      console.warn('WebGPU session init failed for HT-Demucs, falling back to CPU WASM:', err);
    }
  }
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'basic',
    logSeverityLevel: 3,
  });
  return { session, usedWebGpu: false };
}

/**
 * Resumable 100% local in-browser Hybrid Transformer Demucs (HT-Demucs) engine.
 * Processes stereo 44.1 kHz audio in 7.8s (343,980-sample) overlapping chunks using
 * dual waveform + complex spectrogram Transformer branches, saves a bit-exact 32-bit
 * float checkpoint to IndexedDB after each chunk, and reconstructs
 * instrumental = original - vocals for exact lossless stem sum parity.
 */
async function separateWithHtDemucs(options: {
  file: File;
  modelInfo: AiModelInfo;
  separationQuality: SeparationQuality;
  projectId: string | null;
  resumeFromCheckpoint: boolean;
  hasWebGpu: boolean;
  wasmBackendLabel: string;
  signal?: AbortSignal;
  onProgress?: (progress: SeparationProgress) => void;
}): Promise<SeparationResult> {
  const {
    file,
    modelInfo,
    separationQuality,
    projectId,
    resumeFromCheckpoint,
    hasWebGpu,
    wasmBackendLabel,
    signal,
    onProgress,
  } = options;

  const SAMPLE_RATE = HTDEMUCS_SAMPLE_RATE;
  const SEGMENT_SAMPLES = HTDEMUCS_SEGMENT_SAMPLES; // 7.8 seconds at 44.1 kHz
  const VOCALS_STEM_INDEX = HTDEMUCS_VOCALS_TRACK_INDEX; // [drums, bass, other, vocals]
  const useDenoise = separationQuality === 'studio';
  const targetOverlap = separationQuality === 'balanced' ? 0.25 : 0.5;

  const { downloadedNow, blob: downloadedBlob } = await ensureModelCachedWithProgress(
    modelInfo,
    onProgress,
    signal,
    true
  );
  throwIfAborted(signal);

  const initPercent = downloadedNow ? 16 : 4;
  const demixStartPercent = downloadedNow ? 18 : 8;
  const demixEndPercent = 96;

  let activeBackendLabel = hasWebGpu ? 'WebGPU' : wasmBackendLabel;

  onProgress?.({
    stage: 'initializing',
    message: `Loading ${modelInfo.shortLabel} (${activeBackendLabel})…`,
    percent: initPercent,
    detail: downloadedNow
      ? `Initializing Hybrid Transformer engine (~${modelInfo.sizeMb} MB model)`
      : 'Loading cached Hybrid Transformer model into ONNX Runtime…',
  });

  // Read model bytes from downloaded blob or CacheStorage
  let modelBlob: Blob | null = downloadedBlob;
  if (!modelBlob && typeof caches !== 'undefined') {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const hit = await cache.match(modelInfo.downloadUrl);
    if (hit) {
      modelBlob = await hit.blob();
    }
  }
  if (!modelBlob) {
    const res = await fetch(modelInfo.downloadUrl, { signal });
    if (!res.ok) {
      throw new Error(`Failed to fetch ${modelInfo.shortLabel} (${res.status})`);
    }
    modelBlob = await res.blob();
  }
  throwIfAborted(signal);

  let modelBytes: Uint8Array | null = new Uint8Array(await modelBlob.arrayBuffer());
  modelBlob = null;
  throwIfAborted(signal);

  let { session, usedWebGpu } = await createOrtSessionWithFallback(modelBytes, hasWebGpu);
  activeBackendLabel = usedWebGpu ? 'WebGPU' : wasmBackendLabel;
  // Release JS copy of weights once ORT holds the compiled session (keep only if WebGPU might need CPU fallback on chunk 1)
  if (!usedWebGpu) {
    modelBytes = null;
  }

  const sourceObjectUrl = URL.createObjectURL(file);

  try {
    throwIfAborted(signal);
    const rawAudio = await AudioUtils.loadAudioFile(sourceObjectUrl, SAMPLE_RATE);
    throwIfAborted(signal);
    const mix: Float32Array[] =
      rawAudio.length >= 2 ? [rawAudio[0], rawAudio[1]] : [rawAudio[0], new Float32Array(rawAudio[0])];
    const origSamples = mix[0].length;

    const stepSize = Math.floor((1 - targetOverlap) * SEGMENT_SAMPLES);
    const chunkDefs: Array<{ index: number; start: number; actualChunkSize: number }> = [];
    const nChunks = Math.max(1, Math.ceil(Math.max(0, origSamples - SEGMENT_SAMPLES) / stepSize) + 1);
    for (let i = 0; i < nChunks; i++) {
      const start = i * stepSize;
      if (i > 0 && start >= origSamples) break;
      const end = Math.min(start + SEGMENT_SAMPLES, origSamples);
      chunkDefs.push({ index: chunkDefs.length, start, actualChunkSize: end - start });
    }
    const totalChunks = Math.max(1, chunkDefs.length);

    const accum = [new Float32Array(origSamples), new Float32Array(origSamples)];
    const divider = new Float32Array(origSamples);
    const win = demucsTriangularWindow(SEGMENT_SAMPLES);

    const overlapAddChunk = (chunkOut: Float32Array, start: number, actualChunkSize: number) => {
      for (let ch = 0; ch < 2; ch++) {
        const srcOffset = ch * SEGMENT_SAMPLES;
        const dst = accum[ch];
        for (let i = 0; i < actualChunkSize; i++) {
          dst[start + i] += chunkOut[srcOffset + i] * win[i];
        }
      }
      for (let i = 0; i < actualChunkSize; i++) {
        divider[start + i] += win[i];
      }
    };

    const completedSet = new Set<number>();
    if (projectId && resumeFromCheckpoint) {
      try {
        const saved = await loadSeparationCheckpoint(projectId, modelInfo.id);
        const m = saved.meta;
        const compatible =
          m !== null &&
          m.modelId === modelInfo.id &&
          (m.separationQuality ?? 'balanced') === separationQuality &&
          m.totalChunks === totalChunks &&
          m.chunkSize === SEGMENT_SAMPLES &&
          m.stepSize === stepSize &&
          m.paddedLength === origSamples &&
          m.originalSamples === origSamples;

        if (compatible && saved.chunks.size > 0) {
          for (const def of chunkDefs) {
            const rec = saved.chunks.get(def.index);
            if (rec) {
              const decoded = await decodeCheckpointChunkBlob(rec.blob, rec.scale, rec.encoding);
              overlapAddChunk(decoded, def.start, def.actualChunkSize);
              completedSet.add(def.index);
            }
          }
        } else if (m !== null) {
          await clearSeparationCheckpoint(projectId, modelInfo.id);
        }
      } catch (cpErr) {
        console.warn('Could not load HT-Demucs checkpoint:', cpErr);
      }
    }

    const initialCompleted = completedSet.size;
    if (projectId && initialCompleted === 0) {
      try {
        await initSeparationCheckpoint({
          projectId,
          modelId: modelInfo.id,
          separationQuality,
          totalChunks,
          chunkSize: SEGMENT_SAMPLES,
          stepSize,
          paddedLength: origSamples,
          originalSamples: origSamples,
          trim: 0,
        });
      } catch (cpInitErr) {
        console.warn('Could not init HT-Demucs checkpoint:', cpInitErr);
      }
    }
    throwIfAborted(signal);

    const startFrac = initialCompleted / totalChunks;
    const startPct = Math.round(demixStartPercent + startFrac * (demixEndPercent - demixStartPercent));
    const qualityTag = useDenoise ? ' • Dual-Pass Denoise' : '';

    onProgress?.({
      stage: 'separating',
      message: `Separating vocals (${modelInfo.shortLabel}, ${activeBackendLabel})…`,
      percent: startPct,
      detail:
        initialCompleted > 0
          ? `Resumed at chunk ${initialCompleted} of ${totalChunks}${qualityTag} — continuing…`
          : `Processing chunk 1 of ${totalChunks}${qualityTag} (saved after each chunk)…`,
      completedChunks: initialCompleted,
      totalChunks,
    });

    let sessionCompleted = 0;
    let completedTotal = initialCompleted;
    const sessionStartMs = performance.now();
    const chunkInput = new Float32Array(2 * SEGMENT_SAMPLES);
    let webGpuVerified = !usedWebGpu;

    const runSingleDemucsPass = async (inputFlat: Float32Array): Promise<Float32Array> => {
      const prepared = prepareHtDemucsInputs(inputFlat);
      const waveformTensor = new ort.Tensor('float32', prepared.waveform, [1, 2, SEGMENT_SAMPLES]);
      const magSpecTensor =
        session.inputNames.length > 1
          ? new ort.Tensor('float32', prepared.magSpec, [1, 4, HTDEMUCS_SPEC_BINS, HTDEMUCS_SPEC_FRAMES])
          : null;

      const feeds: Record<string, ort.Tensor> = {
        [session.inputNames[0]]: waveformTensor,
      };
      if (magSpecTensor && session.inputNames.length > 1) {
        feeds[session.inputNames[1]] = magSpecTensor;
      }

      let results: ort.InferenceSession.OnnxValueMapType;
      try {
        results = await session.run(feeds);
      } catch (runErr) {
        waveformTensor.dispose?.();
        magSpecTensor?.dispose?.();
        if (usedWebGpu && !webGpuVerified && modelBytes) {
          console.warn('HT-Demucs WebGPU inference failed, switching to CPU WASM:', runErr);
          await session.release?.();
          const fallback = await createOrtSessionWithFallback(modelBytes, false);
          session = fallback.session;
          usedWebGpu = false;
          webGpuVerified = true;
          modelBytes = null;
          activeBackendLabel = wasmBackendLabel;
          return runSingleDemucsPass(inputFlat);
        }
        throw runErr;
      }

      if (usedWebGpu && !webGpuVerified) {
        webGpuVerified = true;
        modelBytes = null;
      }

      let timeData: Float32Array | null = null;
      let freqData: Float32Array | null = null;
      for (const outName of session.outputNames) {
        const tensor = results[outName];
        if (tensor.dims.length === 4 && tensor.dims[2] === 2) {
          timeData = tensor.data as Float32Array;
        } else if (tensor.dims.length === 5 && tensor.dims[2] === 4) {
          freqData = tensor.data as Float32Array;
        }
      }

      if (!timeData) {
        waveformTensor.dispose?.();
        magSpecTensor?.dispose?.();
        for (const outName of session.outputNames) results[outName]?.dispose?.();
        throw new Error('HT-Demucs did not return expected waveform output tensor.');
      }

      const vocalsOut = extractHtDemucsTrackWaveform(timeData, freqData, VOCALS_STEM_INDEX);
      waveformTensor.dispose?.();
      magSpecTensor?.dispose?.();
      for (const outName of session.outputNames) {
        results[outName]?.dispose?.();
      }
      return vocalsOut;
    };

    for (const def of chunkDefs) {
      if (completedSet.has(def.index)) continue;
      throwIfAborted(signal);

      chunkInput.fill(0);
      for (let ch = 0; ch < 2; ch++) {
        chunkInput.set(mix[ch].subarray(def.start, def.start + def.actualChunkSize), ch * SEGMENT_SAMPLES);
      }

      const chunkOut = await runChunkWithOptionalDenoise(runSingleDemucsPass, chunkInput, useDenoise, signal);
      if (signal?.aborted && getAbortReason(signal) !== 'pause') {
        throwIfAborted(signal);
      }

      overlapAddChunk(chunkOut, def.start, def.actualChunkSize);
      sessionCompleted++;
      completedTotal++;

      if (projectId) {
        try {
          await saveSeparationCheckpointChunk({
            projectId,
            modelId: modelInfo.id,
            separationQuality,
            chunkIndex: def.index,
            completedChunks: completedTotal,
            totalChunks,
            chunkSize: SEGMENT_SAMPLES,
            stepSize,
            paddedLength: origSamples,
            originalSamples: origSamples,
            trim: 0,
            chunkOutput: chunkOut,
          });
        } catch (cpSaveErr) {
          console.warn('Could not save HT-Demucs chunk checkpoint:', cpSaveErr);
        }
      }

      throwIfAborted(signal);

      const frac = Math.min(1, completedTotal / totalChunks);
      const pct = Math.round(demixStartPercent + frac * (demixEndPercent - demixStartPercent));
      let etaStr = '';
      if (sessionCompleted > 0 && completedTotal < totalChunks) {
        const elapsedSec = (performance.now() - sessionStartMs) / 1000;
        const secPerChunk = elapsedSec / sessionCompleted;
        etaStr = ` • ${formatEta(secPerChunk * (totalChunks - completedTotal))}`;
      }

      onProgress?.({
        stage: 'separating',
        message: `Separating vocals (${modelInfo.shortLabel}, ${activeBackendLabel})…`,
        percent: pct,
        detail: `Chunk ${completedTotal} of ${totalChunks}${etaStr}`,
        completedChunks: completedTotal,
        totalChunks,
      });
    }

    throwIfAborted(signal);
    onProgress?.({
      stage: 'writing-output',
      message: 'Building lossless 32-bit float stems…',
      percent: 98,
      detail: 'Reconstructing exact master gain balance',
    });

    const vocalsChannels: Float32Array[] = [];
    for (let ch = 0; ch < 2; ch++) {
      const src = accum[ch];
      const out = new Float32Array(origSamples);
      for (let i = 0; i < origSamples; i++) {
        out[i] = src[i] / (divider[i] + 1e-8);
      }
      vocalsChannels.push(out);
    }

    // Exact lossless complement so instrumental + vocals === original mix bit-for-bit
    const instrumentalChannels = subtractStem(mix, vocalsChannels, 1.0);

    onProgress?.({
      stage: 'decoding',
      message: 'Preparing separated stems for live playback…',
      percent: 99,
      detail: 'Almost ready',
    });

    return {
      instrumental: channelsToAudioBuffer(instrumentalChannels, SAMPLE_RATE),
      vocals: channelsToAudioBuffer(vocalsChannels, SAMPLE_RATE),
      modelId: modelInfo.id,
      separationQuality,
    };
  } finally {
    URL.revokeObjectURL(sourceObjectUrl);
    modelBytes = null;
    try {
      await session.release?.();
    } catch {
      // Ignore cleanup errors
    }
  }
}

/**
 * Runs 100% local in-browser AI vocal separation (UVR MDX-Net & HT-Demucs FT Vocals)
 * with per-chunk 32-bit float IndexedDB checkpointing so long mobile runs resume cleanly
 * if interrupted, plus Screen Wake Lock and Pause/Stop/Restart support.
 */
export async function separateAudioLocally(options: SeparateAudioOptions): Promise<SeparationResult> {
  const {
    file,
    modelId,
    separationQuality = 'balanced',
    audioCtx,
    projectId = null,
    resumeFromCheckpoint = true,
    durationSeconds,
    signal,
    onProgress,
  } = options;

  const modelInfo = getAiModelInfo(modelId);
  const useDenoise = separationQuality === 'studio';
  const targetOverlap = separationQuality === 'balanced' ? 0.25 : 0.5;
  const wakeLock = await acquireWakeLockController();

  try {
    throwIfAborted(signal);
    const hasWebGpu = await detectWebGpuAvailable();
    const executionProviders: ('webgpu' | 'wasm')[] = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];
    const wasmBackendLabel =
      typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated
        ? 'Multi-threaded CPU WASM'
        : 'CPU WASM';
    const backendLabel = hasWebGpu ? 'WebGPU' : wasmBackendLabel;

    if (projectId && !resumeFromCheckpoint) {
      try {
        await clearSeparationCheckpoint(projectId, modelInfo.id);
      } catch {
        // Ignore checkpoint clear errors
      }
    }

    // Route Hybrid Transformer Demucs models to dedicated resumable waveform engine
    if (modelInfo.architecture === 'htdemucs') {
      return await separateWithHtDemucs({
        file,
        modelInfo,
        separationQuality,
        projectId,
        resumeFromCheckpoint,
        hasWebGpu,
        wasmBackendLabel,
        signal,
        onProgress,
      });
    }

    const mdxParams = modelInfo.mdxParams!;
    const { downloadedNow } = await ensureModelCachedWithProgress(modelInfo, onProgress, signal, false);
    throwIfAborted(signal);

    const initPercent = downloadedNow ? 16 : 4;
    const demixStartPercent = downloadedNow ? 18 : 8;
    const demixEndPercent = 96;

    onProgress?.({
      stage: 'initializing',
      message: `Starting ${modelInfo.shortLabel} (${backendLabel})…`,
      percent: initPercent,
      detail: downloadedNow
        ? 'Initializing ONNX Runtime (first run also loads WASM engine)'
        : 'Using cached AI model',
    });

    let fallbackDemixStartedAt = 0;
    const approxChunkSec = targetOverlap >= 0.5 ? 2.96 : 4.44;
    const estimatedChunks =
      durationSeconds && durationSeconds > 0 ? Math.max(1, Math.ceil(durationSeconds / approxChunkSec)) : null;

    const primaryStemName = modelInfo.primaryStem === 'Vocals' ? 'vocals' : 'instrumental';
    const secondaryStemName = primaryStemName === 'vocals' ? 'instrumental' : 'vocals';

    const separator = new MDXSeparator(
      {
        modelPath: modelInfo.downloadUrl,
        modelName: modelInfo.id,
        modelUrl: modelInfo.downloadUrl,
        modelData: {
          ...mdxParams,
          primary_stem: modelInfo.primaryStem,
          ...(modelInfo.isKaraoke ? { is_karaoke: true } : {}),
        },
        primaryStemName,
        secondaryStemName,
        logLevel: 'warn',
        onProgress: (libProg: LibSeparationProgress) => {
          if (libProg.stage === SeparationStage.Demixing) {
            const chunk = libProg.chunk ?? 0;
            const total = libProg.totalChunks ?? estimatedChunks ?? 0;
            const frac = Math.max(0, Math.min(1, libProg.fraction));
            const pct = Math.round(demixStartPercent + frac * (demixEndPercent - demixStartPercent));

            let etaStr = '';
            if (chunk > 0 && total > chunk && fallbackDemixStartedAt > 0) {
              const elapsedSec = (performance.now() - fallbackDemixStartedAt) / 1000;
              etaStr = ` • ${formatEta((elapsedSec / chunk) * (total - chunk))}`;
            }

            onProgress?.({
              stage: 'separating',
              message: `Separating vocals (${backendLabel})…`,
              percent: pct,
              detail: total > 0 ? `Chunk ${chunk} of ${total}${etaStr}` : `${Math.round(frac * 100)}%`,
              completedChunks: chunk,
              totalChunks: total,
            });
          } else if (libProg.stage === SeparationStage.WritingOutput) {
            const pct = Math.round(97 + Math.max(0, Math.min(1, libProg.fraction)) * 2);
            onProgress?.({
              stage: 'writing-output',
              message: 'Building separated audio stems…',
              percent: pct,
              detail: 'Mixing instrumental & vocal tracks',
            });
          }
        },
      },
      {
        segmentSize: 256,
        overlap: targetOverlap,
        batchSize: 1,
        hopLength: 1024,
        executionProviders,
      }
    );

    await separator.loadModel();
    throwIfAborted(signal);

    const sepInternal = separator as unknown as MdxInternalAccess;
    const sourceObjectUrl = URL.createObjectURL(file);

    try {
      // Resumable per-chunk demix path with lossless gain-domain reconstruction & optional Dual-Pass Denoise
      if (typeof sepInternal.runModel === 'function') {
        const runMdxModel = sepInternal.runModel.bind(separator);
        const sampleRate = sepInternal.sampleRate || 44100;
        const nFft = sepInternal.nFft || mdxParams.mdx_n_fft_scale_set;
        const hopLength = sepInternal.hopLength || 1024;
        const segmentSize = sepInternal.segmentSize || 256;
        const overlap = sepInternal.overlap ?? targetOverlap;
        const compensate = sepInternal.compensate || mdxParams.compensate || 1;

        const rawAudio = await AudioUtils.loadAudioFile(sourceObjectUrl, sampleRate);
        throwIfAborted(signal);
        const mix = await separator.prepareMix(rawAudio);
        const origPeak = peakAmplitude(mix);
        // Track exact linear gain applied before MDX-Net so we invert it cleanly afterward
        // and guarantee primary + secondary === original mix bit-for-bit.
        const normGain =
          origPeak > 0.9 ? 0.9 / origPeak : origPeak < 0.6 && origPeak > 1e-7 ? 0.6 / origPeak : 1.0;
        const normMix = normGain === 1.0 ? mix : scaleChannels(mix, normGain);

        const trim = Math.floor(nFft / 2);
        const chunkSize = hopLength * (segmentSize - 1);
        const genSize = chunkSize - 2 * trim;
        const origSamples = normMix[0].length;
        const padRight = genSize + trim - (origSamples % genSize);
        const paddedLength = trim + origSamples + padRight;

        const paddedMix = new Float32Array(2 * paddedLength);
        for (let ch = 0; ch < 2; ch++) {
          paddedMix.set(normMix[ch], ch * paddedLength + trim);
        }

        const stepSize = Math.floor((1 - overlap) * chunkSize);
        const effectiveLen = paddedLength - chunkSize;

        const chunkDefs: Array<{ index: number; start: number; actualChunkSize: number }> = [];
        for (let start = 0; start <= effectiveLen && start < paddedLength; start += stepSize) {
          const end = Math.min(start + chunkSize, paddedLength);
          const actualChunkSize = end - start;
          if (actualChunkSize < nFft) break;
          chunkDefs.push({ index: chunkDefs.length, start, actualChunkSize });
        }
        const totalChunks = Math.max(1, chunkDefs.length);

        const accum = [new Float32Array(paddedLength), new Float32Array(paddedLength)];
        const divider = new Float32Array(paddedLength);
        const windowCache = new Map<number, Float32Array>();
        const getWin = (len: number) => {
          let w = windowCache.get(len);
          if (!w) {
            w = overlap === 0 ? new Float32Array(len).fill(1) : hannWindow(len);
            windowCache.set(len, w);
          }
          return w;
        };

        const overlapAddChunk = (chunkOut: Float32Array, start: number, actualChunkSize: number) => {
          const win = getWin(actualChunkSize);
          for (let ch = 0; ch < 2; ch++) {
            const srcOffset = ch * chunkSize;
            const dst = accum[ch];
            for (let i = 0; i < actualChunkSize; i++) {
              dst[start + i] += chunkOut[srcOffset + i] * win[i];
            }
          }
          for (let i = 0; i < actualChunkSize; i++) {
            divider[start + i] += win[i];
          }
        };

        // Check for matching saved checkpoint in IndexedDB
        const completedSet = new Set<number>();
        if (projectId && resumeFromCheckpoint) {
          try {
            const saved = await loadSeparationCheckpoint(projectId, modelInfo.id);
            const m = saved.meta;
            const compatible =
              m !== null &&
              m.modelId === modelInfo.id &&
              (m.separationQuality ?? 'balanced') === separationQuality &&
              m.totalChunks === totalChunks &&
              m.chunkSize === chunkSize &&
              m.stepSize === stepSize &&
              m.paddedLength === paddedLength &&
              m.originalSamples === origSamples;

            if (compatible && saved.chunks.size > 0) {
              for (const def of chunkDefs) {
                const rec = saved.chunks.get(def.index);
                if (rec) {
                  const decoded = await decodeCheckpointChunkBlob(rec.blob, rec.scale, rec.encoding);
                  overlapAddChunk(decoded, def.start, def.actualChunkSize);
                  completedSet.add(def.index);
                }
              }
            } else if (m !== null) {
              // Stale or different-model/quality checkpoint; clear it cleanly
              await clearSeparationCheckpoint(projectId, modelInfo.id);
            }
          } catch (cpErr) {
            console.warn('Could not load separation checkpoint:', cpErr);
          }
        }

        const initialCompleted = completedSet.size;
        if (projectId && initialCompleted === 0) {
          try {
            await initSeparationCheckpoint({
              projectId,
              modelId: modelInfo.id,
              separationQuality,
              totalChunks,
              chunkSize,
              stepSize,
              paddedLength,
              originalSamples: origSamples,
              trim,
            });
          } catch (cpInitErr) {
            console.warn('Could not init separation checkpoint:', cpInitErr);
          }
        }
        throwIfAborted(signal);
        const startFrac = initialCompleted / totalChunks;
        const startPct = Math.round(demixStartPercent + startFrac * (demixEndPercent - demixStartPercent));
        const qualityTag = useDenoise ? ' • Dual-Pass Denoise' : '';

        onProgress?.({
          stage: 'separating',
          message: `Separating vocals (${modelInfo.shortLabel}, ${backendLabel})…`,
          percent: startPct,
          detail:
            initialCompleted > 0
              ? `Resumed at chunk ${initialCompleted} of ${totalChunks}${qualityTag} — continuing…`
              : `Processing chunk 1 of ${totalChunks}${qualityTag} (saved after each chunk)…`,
          completedChunks: initialCompleted,
          totalChunks,
        });

        let sessionCompleted = 0;
        let completedTotal = initialCompleted;
        const sessionStartMs = performance.now();
        const chunkInput = new Float32Array(2 * chunkSize);

        for (const def of chunkDefs) {
          if (completedSet.has(def.index)) continue;
          throwIfAborted(signal);

          chunkInput.fill(0);
          for (let ch = 0; ch < 2; ch++) {
            const srcStart = ch * paddedLength + def.start;
            chunkInput.set(
              paddedMix.subarray(srcStart, srcStart + def.actualChunkSize),
              ch * chunkSize
            );
          }

          const chunkOut = await runChunkWithOptionalDenoise(
            (inp) => runMdxModel(inp, 1, chunkSize, false),
            chunkInput,
            useDenoise,
            signal
          );
          // If user stopped/restarted mid-chunk, exit immediately without saving a discarded checkpoint
          if (signal?.aborted && getAbortReason(signal) !== 'pause') {
            throwIfAborted(signal);
          }

          overlapAddChunk(chunkOut, def.start, def.actualChunkSize);
          sessionCompleted++;
          completedTotal++;

          // Save bit-exact float32 checkpoint for this chunk (even if Pause was clicked mid-chunk so zero work is lost!)
          if (projectId) {
            try {
              await saveSeparationCheckpointChunk({
                projectId,
                modelId: modelInfo.id,
                separationQuality,
                chunkIndex: def.index,
                completedChunks: completedTotal,
                totalChunks,
                chunkSize,
                stepSize,
                paddedLength,
                originalSamples: origSamples,
                trim,
                chunkOutput: chunkOut,
              });
            } catch (cpSaveErr) {
              console.warn('Could not save chunk checkpoint:', cpSaveErr);
            }
          }

          // If Pause was requested while this chunk was running, pause cleanly right after saving it
          throwIfAborted(signal);

          const frac = Math.min(1, completedTotal / totalChunks);
          const pct = Math.round(demixStartPercent + frac * (demixEndPercent - demixStartPercent));
          let etaStr = '';
          if (sessionCompleted > 0 && completedTotal < totalChunks) {
            const elapsedSec = (performance.now() - sessionStartMs) / 1000;
            const secPerChunk = elapsedSec / sessionCompleted;
            etaStr = ` • ${formatEta(secPerChunk * (totalChunks - completedTotal))}`;
          }

          onProgress?.({
            stage: 'separating',
            message: `Separating vocals (${modelInfo.shortLabel}, ${backendLabel})…`,
            percent: pct,
            detail: `Chunk ${completedTotal} of ${totalChunks}${etaStr}`,
            completedChunks: completedTotal,
            totalChunks,
          });
        }

        throwIfAborted(signal);
        onProgress?.({
          stage: 'writing-output',
          message: 'Building lossless 32-bit float stems…',
          percent: 98,
          detail: 'Reconstructing exact master gain balance',
        });

        const demixed: Float32Array[] = [];
        for (let ch = 0; ch < 2; ch++) {
          const src = accum[ch];
          const out = new Float32Array(origSamples);
          for (let i = 0; i < origSamples; i++) {
            out[i] = src[trim + i] / (divider[trim + i] + 1e-8);
          }
          demixed.push(out);
        }

        // Return primary stem to exact original master gain domain (inverting normGain & applying MDX compensate),
        // then subtract from the untouched original Float32 mix so primary + secondary === mix bit-for-bit!
        const primarySource = scaleChannels(demixed, compensate / normGain);
        const secondarySource = subtractStem(mix, primarySource, 1.0);

        onProgress?.({
          stage: 'decoding',
          message: 'Preparing separated stems for live playback…',
          percent: 99,
          detail: 'Almost ready',
        });

        const primaryBuf = channelsToAudioBuffer(primarySource, sampleRate);
        const secondaryBuf = channelsToAudioBuffer(secondarySource, sampleRate);
        const { instrumental, vocals } = assignStems(primaryBuf, secondaryBuf, modelInfo.id);

        return { instrumental, vocals, modelId: modelInfo.id, separationQuality };
      }

      // Fallback path if upstream library ever removes runModel
      fallbackDemixStartedAt = performance.now();
      onProgress?.({
        stage: 'separating',
        message: `Separating vocals (${backendLabel})…`,
        percent: demixStartPercent,
        detail: estimatedChunks
          ? `Processing chunk 1 of ~${estimatedChunks}…`
          : 'Processing first chunk…',
      });

      const stemUrls = await separator.separate(sourceObjectUrl);
      throwIfAborted(signal);
      if (!Array.isArray(stemUrls) || stemUrls.length < 2) {
        throw new Error('AI separator did not return two audio stems.');
      }

      onProgress?.({
        stage: 'decoding',
        message: 'Preparing separated stems for live playback…',
        percent: 99,
        detail: 'Almost ready',
      });

      let bufA: AudioBuffer;
      let bufB: AudioBuffer;
      try {
        [bufA, bufB] = await Promise.all([
          decodeBlobUrl(audioCtx, stemUrls[0]),
          decodeBlobUrl(audioCtx, stemUrls[1]),
        ]);
      } finally {
        for (const u of stemUrls) {
          if (u.startsWith('blob:')) URL.revokeObjectURL(u);
        }
      }

      const { instrumental, vocals } = assignStems(bufA, bufB, modelInfo.id);
      return { instrumental, vocals, modelId: modelInfo.id, separationQuality };
    } finally {
      URL.revokeObjectURL(sourceObjectUrl);
      try {
        await sepInternal.model?.release?.();
      } catch {
        // Ignore cleanup errors
      }
    }
  } finally {
    wakeLock.release();
  }
}

export async function inspectModelCache(): Promise<{ count: number; entries: string[] }> {
  if (!('caches' in window)) return { count: 0, entries: [] };
  const names = await caches.keys();
  const entries: string[] = [];

  for (const name of names) {
    const cache = await caches.open(name);
    const reqs = await cache.keys();
    for (const req of reqs) {
      if (req.url.endsWith('.onnx') || req.url.includes('onnx') || req.url.includes('UVR') || req.url.includes('Kim_Vocal')) {
        const clean = req.url.split('/').pop() || req.url;
        entries.push(clean);
      }
    }
  }

  return { count: entries.length, entries };
}

export async function clearModelCache(): Promise<number> {
  if (!('caches' in window)) return 0;
  const names = await caches.keys();
  let deleted = 0;
  for (const name of names) {
    const ok = await caches.delete(name);
    if (ok) deleted++;
  }
  return deleted;
}

export function getHardwareCapabilitySummary(): string {
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
  const hasSab = typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated;

  if (hasWebGpu && hasSab) {
    return 'Acceleration: WebGPU + Multi-threaded WASM ready';
  }
  if (hasWebGpu) {
    return 'Acceleration: WebGPU ready (WASM fallback single-threaded)';
  }
  if (hasSab) {
    return 'Acceleration: Multi-threaded CPU WASM ready (SharedArrayBuffer active)';
  }
  return 'Acceleration: Standard single-threaded CPU WASM (add COOP/COEP headers for 4–8× faster CPU)';
}
