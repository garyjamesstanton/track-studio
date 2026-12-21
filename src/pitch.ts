export interface KeyDetectionResult {
  rootIndex: number; // 0 = C, 1 = C#/Db, ..., 11 = B
  mode: 'major' | 'minor';
  label: string;
  confidence: number;
}

export interface PitchReading {
  hz: number;
  midi: number;
  noteName: string;
  cents: number; // -50 to +50
}

const SHARP_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const FLAT_NOTES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];

// Prefer common singer-friendly key spellings (e.g. Bb Major instead of A# Major)
const MAJOR_KEY_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
const MINOR_KEY_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B'];

// Temperley / Krumhansl-Kessler perceptual pitch-class key profiles
const MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

export function formatKey(rootIndex: number, mode: 'major' | 'minor'): string {
  const idx = ((rootIndex % 12) + 12) % 12;
  const name = mode === 'major' ? MAJOR_KEY_NAMES[idx] : MINOR_KEY_NAMES[idx];
  return `${name} ${mode === 'major' ? 'Major' : 'Minor'}`;
}

export function transposeKey(key: KeyDetectionResult | null, semitones: number): string {
  if (!key) return '—';
  const rounded = Math.round(semitones);
  return formatKey(key.rootIndex + rounded, key.mode);
}

/**
 * In-place iterative Cooley-Tukey Radix-2 FFT.
 */
function fft(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < halfSize; k++) {
        const angle = step * k;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const idx1 = i + k;
        const idx2 = idx1 + halfSize;
        const tr = wr * real[idx2] - wi * imag[idx2];
        const ti = wr * imag[idx2] + wi * real[idx2];
        real[idx2] = real[idx1] - tr;
        imag[idx2] = imag[idx1] - ti;
        real[idx1] += tr;
        imag[idx1] += ti;
      }
    }
  }
}

function pearsonCorrelation(a: number[], b: number[]): number {
  const n = a.length;
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;

  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const denom = Math.sqrt(denA * denB);
  return denom > 0 ? num / denom : 0;
}

/**
 * Estimates musical key (e.g. "G Major") locally using a 12-bin Pitch Class Profile (Chroma)
 * and Krumhansl-Kessler correlation across sampled frames of the audio buffer.
 */
export function detectMusicalKey(audioBuffer: AudioBuffer): KeyDetectionResult {
  const sampleRate = audioBuffer.sampleRate;
  const ch0 = audioBuffer.getChannelData(0);
  const ch1 = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : null;
  const totalSamples = audioBuffer.length;

  const fftSize = 4096;
  const real = new Float32Array(fftSize);
  const imag = new Float32Array(fftSize);
  const windowFn = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    windowFn[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
  }

  // Sample up to 60 evenly-spaced frames from the middle 80% of the song
  const startSample = Math.floor(totalSamples * 0.1);
  const endSample = Math.max(startSample + fftSize, Math.floor(totalSamples * 0.9));
  const usable = Math.max(0, endSample - startSample - fftSize);
  const numFrames = Math.min(60, Math.max(1, Math.floor(usable / fftSize)));
  const stride = numFrames > 1 ? Math.floor(usable / (numFrames - 1)) : 0;

  const chroma = new Array<number>(12).fill(0);
  const minBin = Math.max(1, Math.floor((80 * fftSize) / sampleRate));
  const maxBin = Math.min(fftSize / 2 - 1, Math.floor((3500 * fftSize) / sampleRate));

  for (let frame = 0; frame < numFrames; frame++) {
    const offset = Math.min(totalSamples - fftSize, startSample + frame * stride);
    if (offset < 0) break;

    let frameEnergy = 0;
    for (let i = 0; i < fftSize; i++) {
      const sample = ch1 ? 0.5 * (ch0[offset + i] + ch1[offset + i]) : ch0[offset + i];
      frameEnergy += sample * sample;
      real[i] = sample * windowFn[i];
      imag[i] = 0;
    }

    // Skip near-silent frames
    if (frameEnergy / fftSize < 1e-5) continue;

    fft(real, imag);

    for (let bin = minBin; bin <= maxBin; bin++) {
      const mag = Math.hypot(real[bin], imag[bin]);
      if (mag <= 0) continue;
      const freq = (bin * sampleRate) / fftSize;
      const midi = 69 + 12 * Math.log2(freq / 440);
      const pitchClass = ((Math.round(midi) % 12) + 12) % 12;
      // Weight slightly toward mid-harmonic range where chords live
      chroma[pitchClass] += mag;
    }
  }

  let bestScore = -Infinity;
  let secondScore = -Infinity;
  let bestRoot = 0;
  let bestMode: 'major' | 'minor' = 'major';

  for (let root = 0; root < 12; root++) {
    const rotated = new Array<number>(12);
    for (let i = 0; i < 12; i++) {
      rotated[i] = chroma[(i + root) % 12];
    }

    const majorCorr = pearsonCorrelation(rotated, MAJOR_PROFILE);
    if (majorCorr > bestScore) {
      secondScore = bestScore;
      bestScore = majorCorr;
      bestRoot = root;
      bestMode = 'major';
    } else if (majorCorr > secondScore) {
      secondScore = majorCorr;
    }

    const minorCorr = pearsonCorrelation(rotated, MINOR_PROFILE);
    if (minorCorr > bestScore) {
      secondScore = bestScore;
      bestScore = minorCorr;
      bestRoot = root;
      bestMode = 'minor';
    } else if (minorCorr > secondScore) {
      secondScore = minorCorr;
    }
  }

  const confidence = Math.max(0, Math.min(1, (bestScore - Math.max(0, secondScore)) * 4 + bestScore * 0.5));

  return {
    rootIndex: bestRoot,
    mode: bestMode,
    label: formatKey(bestRoot, bestMode),
    confidence,
  };
}

/**
 * Converts a frequency in Hz to musical note name, MIDI number, and cents offset.
 */
export function hzToPitchReading(hz: number, preferFlats = false): PitchReading {
  const exactMidi = 69 + 12 * Math.log2(hz / 440);
  const nearestMidi = Math.round(exactMidi);
  const cents = Math.round((exactMidi - nearestMidi) * 100);
  const noteIdx = ((nearestMidi % 12) + 12) % 12;
  const octave = Math.floor(nearestMidi / 12) - 1;
  const names = preferFlats ? FLAT_NOTES : SHARP_NOTES;

  return {
    hz,
    midi: nearestMidi,
    noteName: `${names[noteIdx]}${octave}`,
    cents: Math.max(-50, Math.min(50, cents)),
  };
}

/**
 * Lightweight YIN pitch detector for real-time AnalyserNode frames.
 */
export function detectLivePitchYIN(
  buffer: Float32Array,
  sampleRate: number,
  semitoneShift = 0
): PitchReading | null {
  // Check RMS signal gate first
  let rms = 0;
  for (let i = 0; i < buffer.length; i++) {
    rms += buffer[i] * buffer[i];
  }
  rms = Math.sqrt(rms / buffer.length);
  if (rms < 0.012) return null;

  const halfLen = Math.floor(buffer.length / 2);
  const minTau = Math.max(2, Math.floor(sampleRate / 1100)); // ~C6
  const maxTau = Math.min(halfLen - 1, Math.floor(sampleRate / 65)); // ~C2
  if (maxTau <= minTau) return null;

  const diff = new Float32Array(maxTau + 1);
  for (let tau = minTau; tau <= maxTau; tau++) {
    let sum = 0;
    for (let i = 0; i < halfLen; i++) {
      const delta = buffer[i] - buffer[i + tau];
      sum += delta * delta;
    }
    diff[tau] = sum;
  }

  // Cumulative mean normalized difference function (CMNDF)
  const cmndf = new Float32Array(maxTau + 1);
  cmndf[0] = 1;
  let runningSum = 0;
  for (let tau = 1; tau <= maxTau; tau++) {
    runningSum += diff[tau];
    cmndf[tau] = runningSum > 0 ? (diff[tau] * tau) / runningSum : 1;
  }

  const threshold = 0.16;
  let tauEstimate = -1;
  for (let tau = minTau; tau <= maxTau; tau++) {
    if (cmndf[tau] < threshold) {
      while (tau + 1 <= maxTau && cmndf[tau + 1] < cmndf[tau]) {
        tau++;
      }
      tauEstimate = tau;
      break;
    }
  }

  if (tauEstimate === -1) return null;

  // Parabolic interpolation around tauEstimate for sub-sample precision
  let betterTau = tauEstimate;
  if (tauEstimate > minTau && tauEstimate < maxTau) {
    const s0 = cmndf[tauEstimate - 1];
    const s1 = cmndf[tauEstimate];
    const s2 = cmndf[tauEstimate + 1];
    const denom = 2 * (2 * s1 - s2 - s0);
    if (Math.abs(denom) > 1e-6) {
      betterTau = tauEstimate + (s2 - s0) / denom;
    }
  }

  const rawHz = sampleRate / betterTau;
  if (!Number.isFinite(rawHz) || rawHz < 60 || rawHz > 1200) return null;

  const shiftedHz = rawHz * Math.pow(2, semitoneShift / 12);
  return hzToPitchReading(shiftedHz);
}
