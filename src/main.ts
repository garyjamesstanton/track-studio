import { TrackAudioEngine, type PlaybackSnapshot } from './audioEngine';
import { buildExportFilename, exportFinalTrack } from './exporter';
import { detectMusicalKey, transposeKey, type KeyDetectionResult } from './pitch';
import {
  clearModelCache,
  getHardwareCapabilitySummary,
  inspectModelCache,
  separateAudioLocally,
} from './separator';
import {
  loadSettings,
  resetSettings,
  saveSettings,
  type AiModelId,
  type AppSettings,
  type ExportFormat,
  type LivePitchSource,
} from './settings';

const engine = new TrackAudioEngine();
let settings: AppSettings = loadSettings();

let currentFile: File | null = null;
let detectedKey: KeyDetectionResult | null = null;
let waveformPeaks: Float32Array | null = null;
let semitones = 0;
let cents = 0;
let isSeparating = false;
let isExporting = false;
let lastSnapshot: PlaybackSnapshot = {
  currentTime: 0,
  duration: 0,
  isPlaying: false,
  loopStart: null,
  loopEnd: null,
  livePitch: null,
};

// DOM references
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const dropZone = $<HTMLElement>('dropZone');
const fileInput = $<HTMLInputElement>('fileInput');
const chooseFileBtn = $<HTMLButtonElement>('chooseFileBtn');
const changeTrackBtn = $<HTMLButtonElement>('changeTrackBtn');

const trackBanner = $<HTMLElement>('trackBanner');
const trackNameEl = $<HTMLElement>('trackName');
const trackSubEl = $<HTMLElement>('trackSub');
const memoryWarning = $<HTMLElement>('memoryWarning');

const aiBadge = $<HTMLElement>('aiBadge');
const aiMessage = $<HTMLElement>('aiMessage');
const runAiBtn = $<HTMLButtonElement>('runAiBtn');
const swapStemsBtn = $<HTMLButtonElement>('swapStemsBtn');
const aiProgressWrap = $<HTMLElement>('aiProgressWrap');
const aiProgressDetail = $<HTMLElement>('aiProgressDetail');
const aiProgressMeta = $<HTMLElement>('aiProgressMeta');
const aiProgressTrack = $<HTMLElement>('aiProgressTrack');
const aiProgressBar = $<HTMLElement>('aiProgressBar');

const playerCard = $<HTMLElement>('playerCard');
const waveformCanvas = $<HTMLCanvasElement>('waveformCanvas');
const currentTimeLabel = $<HTMLElement>('currentTimeLabel');
const durationLabel = $<HTMLElement>('durationLabel');
const skipBackBtn = $<HTMLButtonElement>('skipBackBtn');
const playPauseBtn = $<HTMLButtonElement>('playPauseBtn');
const skipFwdBtn = $<HTMLButtonElement>('skipFwdBtn');

const loopRow = $<HTMLElement>('loopRow');
const setLoopABtn = $<HTMLButtonElement>('setLoopABtn');
const setLoopBBtn = $<HTMLButtonElement>('setLoopBBtn');
const clearLoopBtn = $<HTMLButtonElement>('clearLoopBtn');
const loopStatus = $<HTMLElement>('loopStatus');

const vocalCard = $<HTMLElement>('vocalCard');
const vocalPercentLabel = $<HTMLElement>('vocalPercentLabel');
const vocalNotReadyHint = $<HTMLElement>('vocalNotReadyHint');
const vocalSlider = $<HTMLInputElement>('vocalSlider');
const presetNoVocals = $<HTMLButtonElement>('presetNoVocals');
const presetGuide = $<HTMLButtonElement>('presetGuide');
const presetOriginal = $<HTMLButtonElement>('presetOriginal');

const pitchCard = $<HTMLElement>('pitchCard');
const resetPitchBtn = $<HTMLButtonElement>('resetPitchBtn');
const keyDisplayRow = $<HTMLElement>('keyDisplayRow');
const originalKeyValue = $<HTMLElement>('originalKeyValue');
const transposedKeyValue = $<HTMLElement>('transposedKeyValue');

const pitchDownBtn = $<HTMLButtonElement>('pitchDownBtn');
const pitchUpBtn = $<HTMLButtonElement>('pitchUpBtn');
const semitoneValue = $<HTMLElement>('semitoneValue');
const semitoneHint = $<HTMLElement>('semitoneHint');

const fineTuneRow = $<HTMLElement>('fineTuneRow');
const centsSlider = $<HTMLInputElement>('centsSlider');
const centsValue = $<HTMLElement>('centsValue');

const livePitchRow = $<HTMLElement>('livePitchRow');
const livePitchSourceLabel = $<HTMLElement>('livePitchSourceLabel');
const liveNoteValue = $<HTMLElement>('liveNoteValue');
const liveHzValue = $<HTMLElement>('liveHzValue');
const liveCentsLabel = $<HTMLElement>('liveCentsLabel');
const tunerNeedle = $<HTMLElement>('tunerNeedle');

const exportCard = $<HTMLElement>('exportCard');
const saveTrackBtn = $<HTMLButtonElement>('saveTrackBtn');
const exportFormatBadge = $<HTMLElement>('exportFormatBadge');
const exportProgressText = $<HTMLElement>('exportProgressText');

// Settings modal elements
const openSettingsBtn = $<HTMLButtonElement>('openSettingsBtn');
const closeSettingsBtn = $<HTMLButtonElement>('closeSettingsBtn');
const settingsOverlay = $<HTMLElement>('settingsOverlay');

const settingShowKey = $<HTMLInputElement>('settingShowKey');
const settingShowLivePitch = $<HTMLInputElement>('settingShowLivePitch');
const settingLivePitchSource = $<HTMLSelectElement>('settingLivePitchSource');
const settingShowFineTune = $<HTMLInputElement>('settingShowFineTune');
const settingShowLoop = $<HTMLInputElement>('settingShowLoop');
const settingAiModel = $<HTMLSelectElement>('settingAiModel');
const settingAutoSeparate = $<HTMLInputElement>('settingAutoSeparate');
const settingFormantComp = $<HTMLInputElement>('settingFormantComp');
const settingExportFormat = $<HTMLSelectElement>('settingExportFormat');

const hardwareStatus = $<HTMLElement>('hardwareStatus');
const cacheStatus = $<HTMLElement>('cacheStatus');
const clearCacheBtn = $<HTMLButtonElement>('clearCacheBtn');
const resetSettingsBtn = $<HTMLButtonElement>('resetSettingsBtn');
const toastEl = $<HTMLElement>('toast');

let toastTimer: number | null = null;
function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 3200);
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function buildWaveformPeaks(buffer: AudioBuffer, bars = 180): Float32Array {
  const ch = buffer.getChannelData(0);
  const blockSize = Math.max(1, Math.floor(ch.length / bars));
  const peaks = new Float32Array(bars);
  let maxPeak = 0.01;

  for (let b = 0; b < bars; b++) {
    const start = b * blockSize;
    const end = Math.min(ch.length, start + blockSize);
    let max = 0;
    const stride = Math.max(1, Math.floor((end - start) / 128));
    for (let i = start; i < end; i += stride) {
      const v = Math.abs(ch[i]);
      if (v > max) max = v;
    }
    peaks[b] = max;
    if (max > maxPeak) maxPeak = max;
  }

  for (let b = 0; b < bars; b++) {
    peaks[b] /= maxPeak;
  }
  return peaks;
}

function drawWaveform(snap: PlaybackSnapshot): void {
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = waveformCanvas.clientWidth || 300;
  const cssHeight = waveformCanvas.clientHeight || 96;
  const targetW = Math.round(cssWidth * dpr);
  const targetH = Math.round(cssHeight * dpr);

  if (waveformCanvas.width !== targetW || waveformCanvas.height !== targetH) {
    waveformCanvas.width = targetW;
    waveformCanvas.height = targetH;
  }

  const ctx = waveformCanvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const dur = snap.duration || 1;
  const progress = Math.max(0, Math.min(1, snap.currentTime / dur));

  // Draw A/B loop highlight
  if (snap.loopStart !== null) {
    const xA = (snap.loopStart / dur) * cssWidth;
    const xB = snap.loopEnd !== null ? (snap.loopEnd / dur) * cssWidth : cssWidth;
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.fillRect(xA, 0, Math.max(2, xB - xA), cssHeight);
  }

  if (waveformPeaks) {
    const count = waveformPeaks.length;
    const step = cssWidth / count;
    const barW = Math.max(1.5, step - 1.2);
    const midY = cssHeight / 2;

    for (let i = 0; i < count; i++) {
      const x = i * step;
      const barH = Math.max(4, waveformPeaks[i] * (cssHeight - 16));
      const frac = i / count;
      ctx.fillStyle = frac <= progress ? '#38bdf8' : '#334155';
      ctx.fillRect(x, midY - barH / 2, barW, barH);
    }
  }

  // Playhead line
  const playX = progress * cssWidth;
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(Math.max(0, playX - 1), 0, 2, cssHeight);

  ctx.restore();
}

function syncSettingsUI(): void {
  settingShowKey.checked = settings.showKey;
  settingShowLivePitch.checked = settings.showLivePitch;
  settingLivePitchSource.value = settings.livePitchSource;
  settingShowFineTune.checked = settings.showFineTune;
  settingShowLoop.checked = settings.showLoop;
  settingAiModel.value = settings.aiModel;
  settingAutoSeparate.checked = settings.autoSeparate;
  settingFormantComp.checked = settings.formantCompensation;
  settingExportFormat.value = settings.exportFormat;

  keyDisplayRow.classList.toggle('hidden', !settings.showKey);
  livePitchRow.classList.toggle('hidden', !settings.showLivePitch);
  fineTuneRow.classList.toggle('hidden', !settings.showFineTune);
  loopRow.classList.toggle('hidden', !settings.showLoop);

  livePitchSourceLabel.textContent =
    settings.livePitchSource === 'vocals' && engine.hasSeparatedStems()
      ? 'Vocal Melody'
      : 'Full Mix';

  exportFormatBadge.textContent = settings.exportFormat.toUpperCase();
  engine.setLivePitchSource(settings.livePitchSource);
  engine.setPitch(semitones, cents, settings.formantCompensation);
}

function updateVocalUI(): void {
  const pct = Math.round(engine.getVocalLevel() * 100);
  vocalSlider.value = String(pct);
  vocalPercentLabel.textContent = `${pct}%`;

  const ready = engine.hasSeparatedStems();
  vocalSlider.disabled = !ready;
  presetNoVocals.disabled = !ready;
  presetGuide.disabled = !ready;
  presetOriginal.disabled = !ready;
  vocalNotReadyHint.classList.toggle('hidden', ready);

  presetNoVocals.classList.toggle('active-preset', ready && pct === 0);
  presetGuide.classList.toggle('active-preset', ready && pct === 15);
  presetOriginal.classList.toggle('active-preset', ready && pct === 100);
}

function updatePitchUI(): void {
  const sign = semitones > 0 ? '+' : '';
  semitoneValue.textContent = `${sign}${semitones} st`;

  if (semitones === 0 && cents === 0) {
    semitoneHint.textContent = 'Original pitch';
  } else {
    const dir = semitones + cents / 100 > 0 ? 'Higher' : 'Lower';
    semitoneHint.textContent = cents !== 0 ? `${dir} (${cents > 0 ? '+' : ''}${cents}¢)` : dir;
  }

  centsSlider.value = String(cents);
  centsValue.textContent = `${cents > 0 ? '+' : ''}${cents}¢`;

  originalKeyValue.textContent = detectedKey ? detectedKey.label : '—';
  transposedKeyValue.textContent = detectedKey
    ? transposeKey(detectedKey, semitones)
    : '—';

  engine.setPitch(semitones, cents, settings.formantCompensation);
}

let aiStartTimeMs: number | null = null;
let aiElapsedTimer: number | null = null;
let aiLastPercent: number | null = null;

function updateAiMetaText(): void {
  const parts: string[] = [];
  if (aiLastPercent !== null) {
    parts.push(`${aiLastPercent}%`);
  }
  if (aiStartTimeMs !== null) {
    const elapsedSec = Math.max(0, Math.floor((performance.now() - aiStartTimeMs) / 1000));
    parts.push(formatTime(elapsedSec));
  }
  aiProgressMeta.textContent = parts.join(' • ');
}

function stopAiElapsedTimer(): void {
  if (aiElapsedTimer !== null) {
    window.clearInterval(aiElapsedTimer);
    aiElapsedTimer = null;
  }
  aiStartTimeMs = null;
  aiLastPercent = null;
}

function setAiStatus(
  badgeText: string,
  badgeClass: 'badge-neutral' | 'badge-working' | 'badge-ready' | 'badge-error',
  message: string,
  progress: false | { percent: number | null; detail?: string } = false
): void {
  aiBadge.textContent = badgeText;
  aiBadge.className = `badge ${badgeClass}`;
  aiMessage.textContent = message;

  if (progress === false) {
    aiProgressWrap.classList.add('hidden');
    aiProgressBar.classList.remove('indeterminate', 'active-shimmer');
    aiProgressBar.style.width = '0%';
    aiProgressDetail.textContent = '';
    aiProgressMeta.textContent = '';
    aiProgressTrack.setAttribute('aria-valuenow', '0');
    return;
  }

  aiProgressWrap.classList.remove('hidden');
  aiProgressDetail.textContent = progress.detail ?? '';
  aiLastPercent = progress.percent;

  if (progress.percent === null) {
    aiProgressBar.style.width = '';
    aiProgressBar.classList.add('indeterminate');
    aiProgressBar.classList.remove('active-shimmer');
    aiProgressTrack.removeAttribute('aria-valuenow');
  } else {
    const clamped = Math.max(0, Math.min(100, Math.round(progress.percent)));
    aiLastPercent = clamped;
    aiProgressBar.classList.remove('indeterminate');
    aiProgressBar.classList.add('active-shimmer');
    aiProgressBar.style.width = `${clamped}%`;
    aiProgressTrack.setAttribute('aria-valuenow', String(clamped));
  }

  updateAiMetaText();
}

async function refreshDeviceAndCacheInfo(): Promise<void> {
  hardwareStatus.textContent = getHardwareCapabilitySummary();
  try {
    const info = await inspectModelCache();
    if (info.count === 0) {
      cacheStatus.textContent = 'No AI models cached yet (downloads automatically on first separation).';
    } else {
      cacheStatus.textContent = `Cached locally (${info.count}): ${info.entries.join(', ')}`;
    }
  } catch {
    cacheStatus.textContent = 'Cache info unavailable in this browser context.';
  }
}

async function runAiSeparation(): Promise<void> {
  if (!currentFile || isSeparating) return;
  isSeparating = true;
  runAiBtn.disabled = true;
  saveTrackBtn.disabled = true;

  aiStartTimeMs = performance.now();
  aiLastPercent = 0;
  aiElapsedTimer = window.setInterval(updateAiMetaText, 1000);

  try {
    const ctx = await engine.ensureContext();
    const result = await separateAudioLocally(
      currentFile,
      settings.aiModel,
      ctx,
      (prog) => {
        const badgeLabel = prog.percent !== null ? `Working ${prog.percent}%` : 'Working…';
        setAiStatus(badgeLabel, 'badge-working', prog.message, {
          percent: prog.percent,
          detail: prog.detail,
        });
      },
      engine.getDuration()
    );

    const totalSec = aiStartTimeMs !== null ? Math.round((performance.now() - aiStartTimeMs) / 1000) : 0;
    stopAiElapsedTimer();

    engine.setSeparatedStems(result.instrumental, result.vocals);
    // Default straight to 0% vocals after separation so Dad hears the backing track immediately
    engine.setVocalLevel(0);
    updateVocalUI();
    syncSettingsUI();

    const modelLabel =
      result.modelId === 'UVR_MDXNET_KARA_2' ? 'Karaoke (backing kept)' : result.modelId;
    setAiStatus(
      'AI Ready',
      'badge-ready',
      `Separated with ${modelLabel} in ${formatTime(totalSec)}`,
      false
    );
    runAiBtn.textContent = 'Re-run AI';
    swapStemsBtn.classList.remove('hidden');
    showToast('Vocals separated! Slide Vocal Level live while playing.');
    void refreshDeviceAndCacheInfo();
  } catch (err) {
    stopAiElapsedTimer();
    const msg = err instanceof Error ? err.message : 'Separation failed';
    setAiStatus('AI Error', 'badge-error', msg, false);
    showToast(`AI separation failed: ${msg}`);
  } finally {
    stopAiElapsedTimer();
    isSeparating = false;
    runAiBtn.disabled = false;
    saveTrackBtn.disabled = false;
  }
}

async function handleFileSelected(file: File): Promise<void> {
  if (!file) return;
  currentFile = file;
  detectedKey = null;
  semitones = 0;
  cents = 0;
  engine.setVocalLevel(1.0);

  dropZone.classList.add('hidden');
  trackBanner.classList.remove('hidden');
  playerCard.classList.remove('hidden');
  vocalCard.classList.remove('hidden');
  pitchCard.classList.remove('hidden');
  exportCard.classList.remove('hidden');

  trackNameEl.textContent = file.name;
  trackSubEl.textContent = 'Decoding audio…';
  originalKeyValue.textContent = 'Detecting…';
  transposedKeyValue.textContent = '—';
  swapStemsBtn.classList.add('hidden');
  runAiBtn.textContent = 'Strip Vocals (AI)';

  try {
    const decoded = await engine.loadFile(file);
    waveformPeaks = buildWaveformPeaks(decoded);
    const durMin = decoded.duration / 60;
    const isMobile = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
    memoryWarning.classList.toggle('hidden', !(isMobile && durMin > 7));

    trackSubEl.textContent = `${formatTime(decoded.duration)} • ${(decoded.sampleRate / 1000).toFixed(1)} kHz • ${decoded.numberOfChannels}ch`;
    durationLabel.textContent = formatTime(decoded.duration);

    // Detect musical key locally
    detectedKey = detectMusicalKey(decoded);
    updatePitchUI();
    updateVocalUI();
    drawWaveform(lastSnapshot);

    if (settings.autoSeparate) {
      await runAiSeparation();
    } else {
      setAiStatus('Original Only', 'badge-neutral', 'Tap "Strip Vocals (AI)" when ready', false);
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Could not decode audio file';
    trackSubEl.textContent = msg;
    showToast(`Could not load track: ${msg}`);
  }
}

// Playback tick updates
engine.setTickListener((snap) => {
  lastSnapshot = snap;
  currentTimeLabel.textContent = formatTime(snap.currentTime);
  durationLabel.textContent = formatTime(snap.duration);
  playPauseBtn.textContent = snap.isPlaying ? 'Pause' : 'Play';

  // Loop UI
  const hasLoop = snap.loopStart !== null;
  clearLoopBtn.disabled = !hasLoop;
  if (snap.loopStart !== null && snap.loopEnd !== null) {
    loopStatus.textContent = `Loop ${formatTime(snap.loopStart)} – ${formatTime(snap.loopEnd)}`;
  } else if (snap.loopStart !== null) {
    loopStatus.textContent = `A: ${formatTime(snap.loopStart)} (tap Set B)`;
  } else {
    loopStatus.textContent = '';
  }

  // Live pitch meter
  if (settings.showLivePitch) {
    const p = snap.livePitch;
    if (p && snap.isPlaying) {
      liveNoteValue.textContent = p.noteName;
      liveHzValue.textContent = `${p.hz.toFixed(1)} Hz`;
      liveCentsLabel.textContent = `${p.cents > 0 ? '+' : ''}${p.cents}¢`;
      const pct = 50 + (p.cents / 50) * 46;
      tunerNeedle.style.left = `${Math.max(4, Math.min(96, pct))}%`;
      tunerNeedle.classList.add('active');
      tunerNeedle.classList.toggle('in-tune', Math.abs(p.cents) <= 8);
    } else {
      liveNoteValue.textContent = '--';
      liveHzValue.textContent = '— Hz';
      liveCentsLabel.textContent = '—';
      tunerNeedle.style.left = '50%';
      tunerNeedle.classList.remove('active', 'in-tune');
    }
  }

  drawWaveform(snap);
});

// File picker & drag/drop
chooseFileBtn.addEventListener('click', () => fileInput.click());
changeTrackBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (file) void handleFileSelected(file);
  fileInput.value = '';
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) void handleFileSelected(file);
});

// Waveform scrubbing (mouse + touch)
let isScrubbing = false;
function scrubFromClientX(clientX: number): void {
  const rect = waveformCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  engine.seek(frac * engine.getDuration());
}

waveformCanvas.addEventListener('pointerdown', (e) => {
  isScrubbing = true;
  waveformCanvas.setPointerCapture(e.pointerId);
  scrubFromClientX(e.clientX);
});
waveformCanvas.addEventListener('pointermove', (e) => {
  if (isScrubbing) scrubFromClientX(e.clientX);
});
waveformCanvas.addEventListener('pointerup', () => {
  isScrubbing = false;
});
waveformCanvas.addEventListener('pointercancel', () => {
  isScrubbing = false;
});

// Transport
playPauseBtn.addEventListener('click', () => {
  if (engine.getIsPlaying()) {
    engine.pause();
  } else {
    void engine.play();
  }
});
skipBackBtn.addEventListener('click', () => engine.skipBy(-5));
skipFwdBtn.addEventListener('click', () => engine.skipBy(5));
setLoopABtn.addEventListener('click', () => engine.setLoopA());
setLoopBBtn.addEventListener('click', () => engine.setLoopB());
clearLoopBtn.addEventListener('click', () => engine.clearLoop());

// AI controls
runAiBtn.addEventListener('click', () => void runAiSeparation());
swapStemsBtn.addEventListener('click', () => {
  if (engine.swapStems()) {
    showToast('Swapped vocal and backing stems.');
  }
});

// Vocal controls
vocalSlider.addEventListener('input', () => {
  const pct = Number(vocalSlider.value);
  engine.setVocalLevel(pct / 100);
  updateVocalUI();
});
presetNoVocals.addEventListener('click', () => {
  engine.setVocalLevel(0);
  updateVocalUI();
});
presetGuide.addEventListener('click', () => {
  engine.setVocalLevel(0.15);
  updateVocalUI();
});
presetOriginal.addEventListener('click', () => {
  engine.setVocalLevel(1.0);
  updateVocalUI();
});

// Pitch controls
pitchDownBtn.addEventListener('click', () => {
  if (semitones > -12) {
    semitones -= 1;
    updatePitchUI();
  }
});
pitchUpBtn.addEventListener('click', () => {
  if (semitones < 12) {
    semitones += 1;
    updatePitchUI();
  }
});
centsSlider.addEventListener('input', () => {
  cents = Number(centsSlider.value);
  updatePitchUI();
});
resetPitchBtn.addEventListener('click', () => {
  semitones = 0;
  cents = 0;
  updatePitchUI();
});

// Save / Export
saveTrackBtn.addEventListener('click', async () => {
  if (!engine.instrumentalBuffer || !currentFile || isExporting) return;
  isExporting = true;
  saveTrackBtn.disabled = true;
  exportProgressText.classList.remove('hidden');

  try {
    const blob = await exportFinalTrack({
      instrumental: engine.instrumentalBuffer,
      vocals: engine.vocalsBuffer,
      vocalLevel: engine.getVocalLevel(),
      totalSemitones: engine.getTotalSemitones(),
      formantCompensation: settings.formantCompensation,
      format: settings.exportFormat,
      onStatus: (msg) => {
        exportProgressText.textContent = msg;
      },
    });

    const filename = buildExportFilename(
      currentFile.name,
      engine.hasSeparatedStems(),
      Math.round(engine.getVocalLevel() * 100),
      semitones,
      cents,
      detectedKey ? transposeKey(detectedKey, semitones) : null,
      settings.exportFormat
    );

    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);

    exportProgressText.textContent = `Saved: ${filename}`;
    showToast(`Saved ${filename}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Export failed';
    exportProgressText.textContent = `Error: ${msg}`;
    showToast(`Export failed: ${msg}`);
  } finally {
    isExporting = false;
    saveTrackBtn.disabled = false;
  }
});

// Settings modal open/close
openSettingsBtn.addEventListener('click', () => {
  settingsOverlay.classList.remove('hidden');
  void refreshDeviceAndCacheInfo();
});
closeSettingsBtn.addEventListener('click', () => settingsOverlay.classList.add('hidden'));
settingsOverlay.addEventListener('click', (e) => {
  if (e.target === settingsOverlay) settingsOverlay.classList.add('hidden');
});

// Settings auto-save listeners
const updateSetting = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
  settings = { ...settings, [key]: value };
  saveSettings(settings);
  syncSettingsUI();
};

settingShowKey.addEventListener('change', () => updateSetting('showKey', settingShowKey.checked));
settingShowLivePitch.addEventListener('change', () =>
  updateSetting('showLivePitch', settingShowLivePitch.checked)
);
settingLivePitchSource.addEventListener('change', () =>
  updateSetting('livePitchSource', settingLivePitchSource.value as LivePitchSource)
);
settingShowFineTune.addEventListener('change', () =>
  updateSetting('showFineTune', settingShowFineTune.checked)
);
settingShowLoop.addEventListener('change', () => updateSetting('showLoop', settingShowLoop.checked));
settingAiModel.addEventListener('change', () =>
  updateSetting('aiModel', settingAiModel.value as AiModelId)
);
settingAutoSeparate.addEventListener('change', () =>
  updateSetting('autoSeparate', settingAutoSeparate.checked)
);
settingFormantComp.addEventListener('change', () =>
  updateSetting('formantCompensation', settingFormantComp.checked)
);
settingExportFormat.addEventListener('change', () =>
  updateSetting('exportFormat', settingExportFormat.value as ExportFormat)
);

clearCacheBtn.addEventListener('click', async () => {
  await clearModelCache();
  showToast('Cached AI models cleared.');
  void refreshDeviceAndCacheInfo();
});

resetSettingsBtn.addEventListener('click', () => {
  settings = resetSettings();
  syncSettingsUI();
  showToast('Settings reset to defaults.');
});

window.addEventListener('resize', () => drawWaveform(lastSnapshot));

// Keyboard shortcuts on desktop
window.addEventListener('keydown', (e) => {
  if (!currentFile || !settingsOverlay.classList.contains('hidden')) return;
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (engine.getIsPlaying()) engine.pause();
    else void engine.play();
  } else if (e.code === 'ArrowLeft') {
    engine.skipBy(-5);
  } else if (e.code === 'ArrowRight') {
    engine.skipBy(5);
  }
});

// Initial sync
syncSettingsUI();
updatePitchUI();
updateVocalUI();
