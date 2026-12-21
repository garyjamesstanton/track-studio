import {
  createSeparator,
  MODEL_REGISTRY,
  SeparationStage,
  type SeparationProgress as LibSeparationProgress,
} from 'web-audio-separation';
import type { AiModelId } from './settings';

export interface SeparationResult {
  instrumental: AudioBuffer;
  vocals: AudioBuffer;
  modelId: AiModelId;
}

export interface SeparationProgress {
  stage: 'downloading-model' | 'initializing' | 'separating' | 'writing-output' | 'decoding';
  message: string;
  /** 0–100 determinate percentage, or null for indeterminate bar */
  percent: number | null;
  /** Optional secondary line such as MB downloaded or chunk count + ETA */
  detail?: string;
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

/**
 * Checks whether the model is already in web-audio-separation's CacheStorage.
 * If not, downloads it with streaming byte progress and stores it in the same cache
 * so separator.loadModel() gets an immediate cache hit without re-downloading.
 * Returns true if a network download was performed, false if already cached.
 */
async function ensureModelCachedWithProgress(
  modelUrl: string,
  modelId: AiModelId,
  onProgress?: (progress: SeparationProgress) => void
): Promise<boolean> {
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

  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to download AI model (${response.status} ${response.statusText})`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes = contentLengthHeader ? Number(contentLengthHeader) : 0;

  if (!response.body) {
    const buf = await response.arrayBuffer();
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
    const { done, value } = await reader.read();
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
  // Subsample stride for speed on long tracks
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

/**
 * Runs 100% local in-browser AI vocal separation using web-audio-separation (MDX-Net + ONNX Runtime Web).
 * Models are downloaded once from Hugging Face and cached automatically in browser CacheStorage.
 */
export async function separateAudioLocally(
  file: File,
  modelId: AiModelId,
  audioCtx: AudioContext,
  onProgress?: (progress: SeparationProgress) => void,
  durationSeconds?: number
): Promise<SeparationResult> {
  const hasWebGpu = await detectWebGpuAvailable();
  const executionProviders: ('webgpu' | 'wasm')[] = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];
  const backendLabel = hasWebGpu
    ? 'WebGPU'
    : typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated
      ? 'Multi-threaded CPU WASM'
      : 'CPU WASM';

  const modelDef = MODEL_REGISTRY[modelId];
  const downloadedNow = await ensureModelCachedWithProgress(modelDef.downloadUrl, modelId, onProgress);

  const initPercent = downloadedNow ? 16 : 4;
  const demixStartPercent = downloadedNow ? 18 : 8;
  const demixEndPercent = 95;

  onProgress?.({
    stage: 'initializing',
    message: `Starting AI engine (${backendLabel})…`,
    percent: initPercent,
    detail: downloadedNow
      ? 'Initializing ONNX Runtime (first run also loads WASM engine)'
      : 'Using cached AI model',
  });

  let demixStartedAt = 0;
  const estimatedChunks =
    durationSeconds && durationSeconds > 0 ? Math.max(1, Math.ceil(durationSeconds / 4.44)) : null;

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
          if (chunk > 0 && total > chunk && demixStartedAt > 0) {
            const elapsedSec = (performance.now() - demixStartedAt) / 1000;
            const secPerChunk = elapsedSec / chunk;
            etaStr = ` • ${formatEta(secPerChunk * (total - chunk))}`;
          }

          onProgress?.({
            stage: 'separating',
            message: `Separating vocals (${backendLabel})…`,
            percent: pct,
            detail: total > 0 ? `Chunk ${chunk} of ${total}${etaStr}` : `${Math.round(frac * 100)}%`,
          });
        } else if (libProg.stage === SeparationStage.WritingOutput) {
          const pct = Math.round(96 + Math.max(0, Math.min(1, libProg.fraction)) * 2);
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
      overlap: 0.25,
      batchSize: 1,
      hopLength: 1024,
      executionProviders,
    },
  });

  await separator.loadModel();

  demixStartedAt = performance.now();
  onProgress?.({
    stage: 'separating',
    message: `Separating vocals (${backendLabel})…`,
    percent: demixStartPercent,
    detail: estimatedChunks
      ? `Processing chunk 1 of ~${estimatedChunks} (first chunk warms up engine)…`
      : 'Processing first chunk…',
  });

  const sourceObjectUrl = URL.createObjectURL(file);
  let stemUrls: string[] = [];

  try {
    stemUrls = await separator.separate(sourceObjectUrl);
  } finally {
    URL.revokeObjectURL(sourceObjectUrl);
  }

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

  // Determine which stem is Instrumental vs Vocals using low-bass spectral ratio
  // (with model primary-stem default as tie-breaker)
  const bassA = measureLowBassEnergy(bufA);
  const bassB = measureLowBassEnergy(bufB);

  let instrumental: AudioBuffer;
  let vocals: AudioBuffer;

  if (Math.abs(bassA - bassB) > 0.015) {
    if (bassA >= bassB) {
      instrumental = bufA;
      vocals = bufB;
    } else {
      instrumental = bufB;
      vocals = bufA;
    }
  } else {
    // Fallback to model primary stem convention:
    // UVR_MDXNET_KARA_2 primary = Instrumental; Voc_FT / Kim_Vocal_2 primary = Vocals
    if (modelId === 'UVR_MDXNET_KARA_2') {
      instrumental = bufA;
      vocals = bufB;
    } else {
      vocals = bufA;
      instrumental = bufB;
    }
  }

  return { instrumental, vocals, modelId };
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
