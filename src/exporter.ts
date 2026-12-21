import SignalsmithStretch from 'signalsmith-stretch';
import * as lamejs from '@breezystack/lamejs';
import type { ExportFormat } from './settings';

export interface ExportOptions {
  instrumental: AudioBuffer;
  vocals: AudioBuffer | null;
  backingLevel: number; // 0..1.5
  vocalLevel: number; // 0..1.5
  totalSemitones: number;
  playbackRate: number; // 0.5..1.5
  formantCompensation: boolean;
  autoLevelVocals: boolean;
  format: ExportFormat;
  onStatus?: (msg: string) => void;
}

/**
 * Computes active-passage RMS across stereo channels (ignoring silence below -40 dBFS)
 * so loudness comparison between original and pitch-shifted/stretched stems is unaffected by gaps.
 */
function computeActiveRms(buffer: AudioBuffer): number {
  const ch0 = buffer.getChannelData(0);
  const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : ch0;
  const blockSize = 1024;
  const thresholdSq = 0.01 * 0.01; // -40 dBFS

  let activeSumSq = 0;
  let activeCount = 0;
  let totalSumSq = 0;

  for (let start = 0; start < ch0.length; start += blockSize) {
    const end = Math.min(ch0.length, start + blockSize);
    let blockSumSq = 0;
    for (let i = start; i < end; i++) {
      const s0 = ch0[i];
      const s1 = ch1[i];
      blockSumSq += 0.5 * (s0 * s0 + s1 * s1);
    }
    const len = end - start;
    totalSumSq += blockSumSq;
    if (len > 0 && blockSumSq / len >= thresholdSq) {
      activeSumSq += blockSumSq;
      activeCount += len;
    }
  }

  if (activeCount > 0) {
    return Math.sqrt(activeSumSq / activeCount);
  }
  return ch0.length > 0 ? Math.sqrt(totalSumSq / ch0.length) : 0;
}

/**
 * Scales an AudioBuffer in place to match the original buffer's active RMS loudness.
 */
function matchBufferLoudness(
  original: AudioBuffer,
  processed: AudioBuffer,
  minGain: number,
  maxGain: number
): void {
  const origRms = computeActiveRms(original);
  const procRms = computeActiveRms(processed);
  if (origRms < 0.004 || procRms < 0.001) return;

  const gain = Math.max(minGain, Math.min(maxGain, origRms / procRms));
  if (Math.abs(gain - 1.0) < 0.02) return;

  for (let ch = 0; ch < processed.numberOfChannels; ch++) {
    const data = processed.getChannelData(ch);
    for (let i = 0; i < data.length; i++) {
      data[i] *= gain;
    }
  }
}

/**
 * Mixes instrumental and vocal buffers into stereo Float32Arrays, preventing digital clipping.
 */
function mixStemsToStereo(
  instrumental: AudioBuffer,
  vocals: AudioBuffer | null,
  backingLevel: number,
  vocalLevel: number
): { left: Float32Array<ArrayBuffer>; right: Float32Array<ArrayBuffer>; sampleRate: number } {
  const length = vocals
    ? Math.max(instrumental.length, vocals.length)
    : instrumental.length;
  const sampleRate = instrumental.sampleRate;

  const left = new Float32Array(length);
  const right = new Float32Array(length);

  const instL = instrumental.getChannelData(0);
  const instR = instrumental.numberOfChannels > 1 ? instrumental.getChannelData(1) : instL;

  const vocL = vocals ? vocals.getChannelData(0) : null;
  const vocR = vocals
    ? vocals.numberOfChannels > 1
      ? vocals.getChannelData(1)
      : vocL
    : null;

  let peak = 0;
  for (let i = 0; i < length; i++) {
    let l = i < instL.length && backingLevel > 0 ? instL[i] * backingLevel : 0;
    let r = i < instR.length && backingLevel > 0 ? instR[i] * backingLevel : 0;

    if (vocL && vocR && vocalLevel > 0) {
      if (i < vocL.length) l += vocL[i] * vocalLevel;
      if (i < vocR.length) r += vocR[i] * vocalLevel;
    }

    left[i] = l;
    right[i] = r;
    const absMax = Math.max(Math.abs(l), Math.abs(r));
    if (absMax > peak) peak = absMax;
  }

  // Gentle headroom normalization only if mix exceeds 0 dBFS
  if (peak > 0.99) {
    const scale = 0.98 / peak;
    for (let i = 0; i < length; i++) {
      left[i] *= scale;
      right[i] *= scale;
    }
  }

  return { left, right, sampleRate };
}

async function processBufferOffline(
  buffer: AudioBuffer,
  totalSemitones: number,
  playbackRate: number,
  formantCompensation: boolean
): Promise<AudioBuffer> {
  const length = buffer.length;
  const sampleRate = buffer.sampleRate;
  const rate = Math.max(0.5, Math.min(1.5, playbackRate));
  const outputLength = Math.max(1, Math.round(length / rate));

  const left = new Float32Array(length);
  const right = new Float32Array(length);
  left.set(buffer.getChannelData(0));
  right.set(buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : buffer.getChannelData(0));

  const offlineCtx = new OfflineAudioContext(2, outputLength, sampleRate);
  const stretch = await SignalsmithStretch(offlineCtx, {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
  });
  await stretch.configure({
    blockMs: 100,
    intervalMs: 25,
    splitComputation: false,
  });

  await stretch.addBuffers([left, right]);
  stretch.connect(offlineCtx.destination);
  await stretch.schedule({
    output: 0,
    active: true,
    input: 0,
    rate,
    semitones: totalSemitones,
    tonalityHz: 8000,
    formantSemitones: 0,
    formantCompensation,
  });

  return offlineCtx.startRendering();
}

/**
 * Renders the final mixed, pitch-shifted, and speed-adjusted track offline into an AudioBuffer.
 */
async function renderProcessedBuffer(opts: ExportOptions): Promise<AudioBuffer> {
  const rate = Math.max(0.5, Math.min(1.5, opts.playbackRate || 1.0));
  const needsPitch = Math.abs(opts.totalSemitones) >= 0.001;
  const needsSpeed = Math.abs(rate - 1.0) >= 0.001;

  // Fast path: no pitch shift or speed change needed (100% untouched audio)
  if (!needsPitch && !needsSpeed) {
    opts.onStatus?.('Mixing stems…');
    const { left, right, sampleRate } = mixStemsToStereo(
      opts.instrumental,
      opts.vocals,
      opts.backingLevel,
      opts.vocalLevel
    );
    const out = new AudioBuffer({
      length: left.length,
      numberOfChannels: 2,
      sampleRate,
    });
    out.copyToChannel(left, 0);
    out.copyToChannel(right, 1);
    return out;
  }

  const actionLabel =
    needsPitch && needsSpeed
      ? 'Pitch & speed-shifting'
      : needsSpeed
        ? 'Speed-adjusting'
        : 'Pitch-shifting';

  // Backing track ALWAYS uses formantCompensation=false so instruments stay clean & natural
  let processedInst: AudioBuffer;
  if (opts.backingLevel > 0.001) {
    opts.onStatus?.(`${actionLabel} backing track offline…`);
    processedInst = await processBufferOffline(
      opts.instrumental,
      opts.totalSemitones,
      rate,
      false
    );
  } else {
    processedInst = new AudioBuffer({
      length: Math.max(1, Math.round(opts.instrumental.length / rate)),
      numberOfChannels: 2,
      sampleRate: opts.instrumental.sampleRate,
    });
  }

  let processedVocals: AudioBuffer | null = null;
  if (opts.vocals && opts.vocalLevel > 0.001) {
    opts.onStatus?.(`${actionLabel} vocal stem offline…`);
    processedVocals = await processBufferOffline(
      opts.vocals,
      opts.totalSemitones,
      rate,
      opts.formantCompensation
    );
    if (opts.autoLevelVocals) {
      matchBufferLoudness(opts.vocals, processedVocals, 0.85, 2.25);
    }
  }

  opts.onStatus?.('Mixing final stems…');
  const { left, right, sampleRate } = mixStemsToStereo(
    processedInst,
    processedVocals,
    opts.backingLevel,
    opts.vocalLevel
  );
  const out = new AudioBuffer({
    length: left.length,
    numberOfChannels: 2,
    sampleRate,
  });
  out.copyToChannel(left, 0);
  out.copyToChannel(right, 1);
  return out;
}

function floatToInt16(sample: number): number {
  const s = Math.max(-1, Math.min(1, sample));
  return s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
}

/**
 * Encodes a stereo AudioBuffer as 16-bit PCM WAV.
 */
function encodeWav(buffer: AudioBuffer): Blob {
  const numChannels = Math.min(2, buffer.numberOfChannels);
  const sampleRate = buffer.sampleRate;
  const length = buffer.length;
  const bytesPerSample = 2;
  const dataSize = length * numChannels * bytesPerSample;
  const arrayBuf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuf);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, 16, true); // Bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  const ch0 = buffer.getChannelData(0);
  const ch1 = numChannels > 1 ? buffer.getChannelData(1) : ch0;

  let offset = 44;
  for (let i = 0; i < length; i++) {
    view.setInt16(offset, floatToInt16(ch0[i]), true);
    offset += 2;
    if (numChannels > 1) {
      view.setInt16(offset, floatToInt16(ch1[i]), true);
      offset += 2;
    }
  }

  return new Blob([arrayBuf], { type: 'audio/wav' });
}

/**
 * Encodes a stereo AudioBuffer as 192 kbps MP3 using @breezystack/lamejs.
 */
function encodeMp3(buffer: AudioBuffer, kbps = 192): Blob {
  const channels = Math.min(2, buffer.numberOfChannels);
  const sampleRate = buffer.sampleRate;
  const encoder = new lamejs.Mp3Encoder(channels, sampleRate, kbps);

  const ch0 = buffer.getChannelData(0);
  const ch1 = channels > 1 ? buffer.getChannelData(1) : ch0;

  const left16 = new Int16Array(buffer.length);
  const right16 = new Int16Array(buffer.length);
  for (let i = 0; i < buffer.length; i++) {
    left16[i] = floatToInt16(ch0[i]);
    right16[i] = floatToInt16(ch1[i]);
  }

  const mp3Chunks: BlobPart[] = [];
  const blockSize = 1152;
  for (let i = 0; i < buffer.length; i += blockSize) {
    const lChunk = left16.subarray(i, i + blockSize);
    const rChunk = right16.subarray(i, i + blockSize);
    const encoded =
      channels === 2
        ? encoder.encodeBuffer(lChunk, rChunk)
        : encoder.encodeBuffer(lChunk);
    if (encoded.length > 0) {
      mp3Chunks.push(new Uint8Array(encoded));
    }
  }

  const flushed = encoder.flush();
  if (flushed.length > 0) {
    mp3Chunks.push(new Uint8Array(flushed));
  }

  return new Blob(mp3Chunks, { type: 'audio/mpeg' });
}

export async function exportFinalTrack(opts: ExportOptions): Promise<Blob> {
  const rendered = await renderProcessedBuffer(opts);
  if (opts.format === 'mp3') {
    opts.onStatus?.('Encoding MP3 (192 kbps)…');
    return encodeMp3(rendered, 192);
  }
  opts.onStatus?.('Encoding WAV…');
  return encodeWav(rendered);
}

export function buildExportFilename(
  originalFilename: string,
  hasSeparated: boolean,
  vocalPercent: number,
  backingPercent: number,
  semitones: number,
  cents: number,
  speedPercent: number,
  transposedKey: string | null,
  format: ExportFormat
): string {
  const base = originalFilename
    .replace(/\.[^/.]+$/, '')
    .replace(/[^a-zA-Z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '') || 'Track';

  const parts = [base];
  if (hasSeparated) {
    if (backingPercent === 0 && vocalPercent > 0) {
      parts.push('VocalsOnly');
    } else {
      if (vocalPercent === 0) parts.push('NoVocals');
      else if (vocalPercent !== 100) parts.push(`Vocals${vocalPercent}pct`);
      if (backingPercent !== 100) parts.push(`Backing${backingPercent}pct`);
    }
  } else if (backingPercent !== 100) {
    parts.push(`Vol${backingPercent}pct`);
  }

  if (semitones !== 0) {
    parts.push(`${semitones > 0 ? '+' : ''}${semitones}st`);
  }
  if (cents !== 0) {
    parts.push(`${cents > 0 ? '+' : ''}${cents}c`);
  }
  if (speedPercent !== 100) {
    parts.push(`${speedPercent}pctSpeed`);
  }
  if (transposedKey && transposedKey !== '—') {
    parts.push(`Key_${transposedKey.replace(/\s+/g, '')}`);
  }

  return `${parts.join('_')}.${format}`;
}
