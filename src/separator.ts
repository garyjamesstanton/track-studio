import {
  AudioUtils,
  createSeparator,
  MODEL_REGISTRY,
  SeparationStage,
  type SeparationProgress as LibSeparationProgress,
} from 'web-audio-separation';
import type { AiModelId, SeparationQuality } from './settings';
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
 * Checks whether the model is already in web-audio-separation's CacheStorage.
 * If not, downloads it with streaming byte progress and stores it in the same cache
 * so separator.loadModel() gets an immediate cache hit without re-downloading.
 * Returns true if a network download was performed, false if already cached.
 */
async function ensureModelCachedWithProgress(
  modelUrl: string,
  modelId: AiModelId,
  onProgress?: (progress: SeparationProgress) => void,
  signal?: AbortSignal
): Promise<boolean> {
  throwIfAborted(signal);
  if (typeof caches === 'undefined') {
    onProgress?.({
      stage: 'downloading-model',
      message: `Downloading AI model (${modelId})…`,
      percent: null,
      detail: 'First run downloads ~50 MB model',
    });
    return true;
  }

  let cache: Cache;
  try {
    cache = await caches.open(MODEL_CACHE_NAME);
    const hit = await cache.match(modelUrl);
    if (hit) return false;
  } catch {
    return false;
  }

  onProgress?.({
    stage: 'downloading-model',
    message: `Downloading AI model (${modelId})…`,
    percent: 0,
    detail: 'Connecting… (cached after first run)',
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

  if (!response.body) {
    const buf = await response.arrayBuffer();
    throwIfAborted(signal);
    try {
      await cache.put(
        modelUrl,
        new Response(buf, {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream' },
        })
      );
    } catch {
      // Ignore cache quota errors; web-audio-separation will still fall back cleanly
    }
    return true;
  }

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
            message: `Downloading AI model (${modelId})…`,
            percent: Math.round(frac * 15),
            detail: `${formatMb(loadedBytes)} / ${formatMb(totalBytes)} (${Math.round(frac * 100)}%)`,
          });
        } else {
          onProgress?.({
            stage: 'downloading-model',
            message: `Downloading AI model (${modelId})…`,
            percent: null,
            detail: `${formatMb(loadedBytes)} downloaded…`,
          });
        }
      }
    }
  }

  throwIfAborted(signal);
  const blob = new Blob(chunks, { type: 'application/octet-stream' });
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
  } catch {
    // Ignore storage quota errors
  }

  onProgress?.({
    stage: 'downloading-model',
    message: `AI model downloaded (${formatMb(blob.size)})`,
    percent: 15,
    detail: 'Saved to device cache for future songs',
  });

  return true;
}

// ---------------- Audio Math Helpers (matching MDXSeparator) ----------------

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

  // Fallback to model primary stem convention:
  // UVR_MDXNET_KARA_2 primary = Instrumental; Voc_FT / Kim_Vocal_2 primary = Vocals
  if (modelId === 'UVR_MDXNET_KARA_2') {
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
  runModel?: (
    batchData: Float32Array,
    batchSize: number,
    chunkSize: number,
    isMatchMix: boolean
  ) => Promise<Float32Array>;
}

/**
 * Runs 100% local in-browser AI vocal separation using web-audio-separation (MDX-Net + ONNX Runtime Web),
 * with per-chunk IndexedDB checkpointing so long mobile runs resume cleanly if interrupted,
 * plus Screen Wake Lock to keep the device awake while processing.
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

  const targetOverlap = separationQuality === 'high' ? 0.5 : 0.25;
  const wakeLock = await acquireWakeLockController();

  try {
    throwIfAborted(signal);
    const hasWebGpu = await detectWebGpuAvailable();
    const executionProviders: ('webgpu' | 'wasm')[] = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];
    const backendLabel = hasWebGpu
      ? 'WebGPU'
      : typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated
        ? 'Multi-threaded CPU WASM'
        : 'CPU WASM';

    if (projectId && !resumeFromCheckpoint) {
      try {
        await clearSeparationCheckpoint(projectId);
      } catch {
        // Ignore checkpoint clear errors
      }
    }

    const modelDef = MODEL_REGISTRY[modelId];
    const downloadedNow = await ensureModelCachedWithProgress(
      modelDef.downloadUrl,
      modelId,
      onProgress,
      signal
    );
    throwIfAborted(signal);

    const initPercent = downloadedNow ? 16 : 4;
    const demixStartPercent = downloadedNow ? 18 : 8;
    const demixEndPercent = 96;

    onProgress?.({
      stage: 'initializing',
      message: `Starting AI engine (${backendLabel})…`,
      percent: initPercent,
      detail: downloadedNow
        ? 'Initializing ONNX Runtime (first run also loads WASM engine)'
        : 'Using cached AI model',
    });

    let fallbackDemixStartedAt = 0;
    const approxChunkSec = targetOverlap >= 0.5 ? 2.96 : 4.44;
    const estimatedChunks =
      durationSeconds && durationSeconds > 0 ? Math.max(1, Math.ceil(durationSeconds / approxChunkSec)) : null;

    const separator = createSeparator(modelId, {
      common: {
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
      mdx: {
        segmentSize: 256,
        overlap: targetOverlap,
        batchSize: 1,
        hopLength: 1024,
        executionProviders,
      },
    });

    await separator.loadModel();
    throwIfAborted(signal);

    const sepInternal = separator as unknown as MdxInternalAccess;
    const sourceObjectUrl = URL.createObjectURL(file);

    try {
      // Resumable per-chunk demix path with lossless gain-domain reconstruction
      if (typeof sepInternal.runModel === 'function') {
        const sampleRate = sepInternal.sampleRate || 44100;
        const nFft = sepInternal.nFft || modelDef.modelData.mdx_n_fft_scale_set;
        const hopLength = sepInternal.hopLength || 1024;
        const segmentSize = sepInternal.segmentSize || 256;
        const overlap = sepInternal.overlap ?? targetOverlap;
        const compensate = sepInternal.compensate || modelDef.modelData.compensate || 1;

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
            const saved = await loadSeparationCheckpoint(projectId);
            const m = saved.meta;
            const compatible =
              m !== null &&
              m.modelId === modelId &&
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
              await clearSeparationCheckpoint(projectId);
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
              modelId,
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

        onProgress?.({
          stage: 'separating',
          message: `Separating vocals (${backendLabel})…`,
          percent: startPct,
          detail:
            initialCompleted > 0
              ? `Resumed at chunk ${initialCompleted} of ${totalChunks} — continuing…`
              : `Processing chunk 1 of ${totalChunks} (saved after each chunk)…`,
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

          const chunkOut = await sepInternal.runModel(chunkInput, 1, chunkSize, false);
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
                modelId,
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
            message: `Separating vocals (${backendLabel})…`,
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
        const { instrumental, vocals } = assignStems(primaryBuf, secondaryBuf, modelId);

        return { instrumental, vocals, modelId, separationQuality };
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

      const { instrumental, vocals } = assignStems(bufA, bufB, modelId);
      return { instrumental, vocals, modelId, separationQuality };
    } finally {
      URL.revokeObjectURL(sourceObjectUrl);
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
