import { createSeparator } from 'web-audio-separation';
import type { AiModelId } from './settings';

export interface SeparationResult {
  instrumental: AudioBuffer;
  vocals: AudioBuffer;
  modelId: AiModelId;
}

export interface SeparationProgress {
  stage: 'loading-model' | 'separating' | 'decoding';
  message: string;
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
  onProgress?: (progress: SeparationProgress) => void
): Promise<SeparationResult> {
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
  const executionProviders: ('webgpu' | 'wasm')[] = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];

  onProgress?.({
    stage: 'loading-model',
    message: `Loading AI model (${modelId})… first run downloads & caches locally`,
  });

  const separator = createSeparator(modelId, {
    common: { logLevel: 'warn' },
    mdx: {
      segmentSize: 256,
      overlap: 0.25,
      batchSize: 1,
      hopLength: 1024,
      executionProviders,
    },
  });

  await separator.loadModel();

  onProgress?.({
    stage: 'separating',
    message: `Separating vocals locally (${hasWebGpu ? 'WebGPU' : 'CPU WASM'})…`,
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
