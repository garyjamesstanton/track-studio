import SignalsmithStretch, { type SignalsmithStretchNode } from 'signalsmith-stretch';
import { detectLivePitchYIN, type PitchReading } from './pitch';
import type { LivePitchSource } from './settings';

export interface PlaybackSnapshot {
  currentTime: number;
  duration: number;
  isPlaying: boolean;
  loopStart: number | null;
  loopEnd: number | null;
  livePitch: PitchReading | null;
  vocalAutoGainDb: number;
}

const LIVE_STRETCH_CONFIG = {
  blockMs: 120,
  intervalMs: 30,
  splitComputation: true,
} as const;

const MIN_PLAYBACK_RATE = 0.5;
const MAX_PLAYBACK_RATE = 1.5;
const MAX_STEM_LEVEL = 1.5;

function computeRms(buf: Float32Array): number {
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    sumSq += v * v;
  }
  return Math.sqrt(sumSq / buf.length);
}

export class TrackAudioEngine {
  private ctx: AudioContext | null = null;
  private instStretchNode: SignalsmithStretchNode | null = null;
  private vocalStretchNode: SignalsmithStretchNode | null = null;

  private instInputGain: GainNode | null = null;
  private vocalInputGain: GainNode | null = null;
  private instDryGain: GainNode | null = null;
  private instWetGain: GainNode | null = null;
  private vocalDryGain: GainNode | null = null;
  private vocalWetGain: GainNode | null = null;
  private vocalMakeupGain: GainNode | null = null;
  private instVolumeGain: GainNode | null = null;
  private vocalVolumeGain: GainNode | null = null;
  private masterGain: GainNode | null = null;
  private directOutGain: GainNode | null = null;
  private limitedOutGain: GainNode | null = null;
  private outputLimiter: DynamicsCompressorNode | null = null;

  private vocalAnalyser: AnalyserNode | null = null;
  private vocalPostAnalyser: AnalyserNode | null = null;
  private mixAnalyser: AnalyserNode | null = null;

  private pitchFrameBuf: Float32Array<ArrayBuffer> = new Float32Array(2048);
  private dryVocalRmsBuf: Float32Array<ArrayBuffer> = new Float32Array(2048);
  private wetVocalRmsBuf: Float32Array<ArrayBuffer> = new Float32Array(2048);

  private instSource: AudioBufferSourceNode | null = null;
  private vocalSource: AudioBufferSourceNode | null = null;

  public originalBuffer: AudioBuffer | null = null;
  public instrumentalBuffer: AudioBuffer | null = null;
  public vocalsBuffer: AudioBuffer | null = null;

  private backingLevel = 1.0; // 0..1.5
  private vocalLevel = 1.0; // 0..1.5
  private semitones = 0; // -12..+12
  private cents = 0; // -50..+50
  private playbackRate = 1.0; // 0.5..1.5
  private formantCompensation = true;
  private autoLevelVocals = true;
  private livePitchSource: LivePitchSource = 'vocals';

  // Latency-aligned automatic vocal loudness matching state
  private stretchLatencySec = 0.1;
  private dryRmsHistory: Array<{ time: number; rms: number }> = [];
  private dryVocalEnergyAvg = 0;
  private wetVocalEnergyAvg = 0;
  private vocalMakeupLinear = 1.0;

  private isPlaying = false;
  // Speed-anchored playhead tracking so live speed adjustments never cause position jumps
  private rateAnchorCtxTime = 0;
  private rateAnchorSongTime = 0;
  private activeRate = 1.0;
  private pausedOffset = 0;
  private loopStart: number | null = null;
  private loopEnd: number | null = null;
  private rafId: number | null = null;
  private onTick: ((snap: PlaybackSnapshot) => void) | null = null;

  public async ensureContext(requireRunning = false): Promise<AudioContext> {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      if (requireRunning) {
        await this.ctx.resume();
      } else {
        void this.ctx.resume().catch(() => {});
      }
    }

    if (!this.instStretchNode || !this.vocalStretchNode) {
      this.instInputGain = this.ctx.createGain();
      this.vocalInputGain = this.ctx.createGain();
      this.instDryGain = this.ctx.createGain();
      this.instWetGain = this.ctx.createGain();
      this.vocalDryGain = this.ctx.createGain();
      this.vocalWetGain = this.ctx.createGain();
      this.vocalMakeupGain = this.ctx.createGain();
      this.instVolumeGain = this.ctx.createGain();
      this.vocalVolumeGain = this.ctx.createGain();
      this.masterGain = this.ctx.createGain();
      this.directOutGain = this.ctx.createGain();
      this.limitedOutGain = this.ctx.createGain();

      // Hard-knee true-ceiling safety limiter — bypassed completely unless stem boost or auto-leveling is active
      this.outputLimiter = this.ctx.createDynamicsCompressor();
      this.outputLimiter.threshold.value = -0.3;
      this.outputLimiter.knee.value = 0;
      this.outputLimiter.ratio.value = 20;
      this.outputLimiter.attack.value = 0.001;
      this.outputLimiter.release.value = 0.08;

      this.vocalAnalyser = this.ctx.createAnalyser();
      this.vocalAnalyser.fftSize = 2048;

      this.vocalPostAnalyser = this.ctx.createAnalyser();
      this.vocalPostAnalyser.fftSize = 2048;

      this.mixAnalyser = this.ctx.createAnalyser();
      this.mixAnalyser.fftSize = 2048;

      // Two latency-matched Signalsmith Stretch nodes so backing instruments NEVER suffer
      // vocal formant warping while separated vocals preserve natural voice timbre.
      const nodeOpts = {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      };
      const [instNode, vocalNode] = await Promise.all([
        SignalsmithStretch(this.ctx, nodeOpts),
        SignalsmithStretch(this.ctx, nodeOpts),
      ]);
      await Promise.all([
        instNode.configure(LIVE_STRETCH_CONFIG),
        vocalNode.configure(LIVE_STRETCH_CONFIG),
      ]);
      this.instStretchNode = instNode;
      this.vocalStretchNode = vocalNode;
      const lat = await vocalNode.latency();
      if (Number.isFinite(lat) && lat > 0) {
        this.stretchLatencySec = lat;
      }

      // Pre-stretch mix analyser tap (receives unity-gain source streams)
      this.instInputGain.connect(this.mixAnalyser);
      this.vocalInputGain.connect(this.mixAnalyser);

      // Backing track: dry bypass + wet stretch -> backing volume (0..150%) -> master
      this.instInputGain.connect(this.instDryGain);
      this.instDryGain.connect(this.instVolumeGain);
      this.instInputGain.connect(this.instStretchNode);
      this.instStretchNode.connect(this.instWetGain);
      this.instWetGain.connect(this.instVolumeGain);
      this.instVolumeGain.connect(this.masterGain);

      // Vocals: dry bypass + wet stretch -> post-stretch RMS tap -> auto makeup gain -> vocal volume (0..150%) -> master
      this.vocalInputGain.connect(this.vocalDryGain);
      this.vocalDryGain.connect(this.vocalVolumeGain);
      this.vocalInputGain.connect(this.vocalStretchNode);
      this.vocalStretchNode.connect(this.vocalPostAnalyser);
      this.vocalStretchNode.connect(this.vocalMakeupGain);
      this.vocalMakeupGain.connect(this.vocalWetGain);
      this.vocalWetGain.connect(this.vocalVolumeGain);
      this.vocalVolumeGain.connect(this.masterGain);

      // Bit-transparent direct output (0 compression/coloration when no gain boost is active)
      this.masterGain.connect(this.directOutGain);
      this.directOutGain.connect(this.ctx.destination);

      // Safety ceiling limiter path (engaged only when boosting >100% or auto-leveling shifted vocals)
      this.masterGain.connect(this.outputLimiter);
      this.outputLimiter.connect(this.limitedOutGain);
      this.limitedOutGain.connect(this.ctx.destination);

      this.instVolumeGain.gain.setValueAtTime(this.backingLevel, this.ctx.currentTime);
      this.vocalVolumeGain.gain.setValueAtTime(this.vocalLevel, this.ctx.currentTime);
      this.vocalMakeupGain.gain.setValueAtTime(this.vocalMakeupLinear, this.ctx.currentTime);

      this.syncProcessingRouting(true);
    }

    return this.ctx;
  }

  private needsSafetyLimiter(): boolean {
    return (
      this.backingLevel > 1.001 ||
      this.vocalLevel > 1.001 ||
      this.isVocalAutoLevelActive()
    );
  }

  private syncOutputLimiter(immediate = false): void {
    if (!this.ctx || !this.directOutGain || !this.limitedOutGain) return;
    const now = this.ctx.currentTime;
    const useLimiter = this.needsSafetyLimiter();
    const direct = useLimiter ? 0 : 1;
    const limited = useLimiter ? 1 : 0;
    if (immediate) {
      this.directOutGain.gain.setValueAtTime(direct, now);
      this.limitedOutGain.gain.setValueAtTime(limited, now);
    } else {
      this.directOutGain.gain.setTargetAtTime(direct, now, 0.015);
      this.limitedOutGain.gain.setTargetAtTime(limited, now, 0.015);
    }
  }

  private getSpeedSemitones(): number {
    return 12 * Math.log2(this.playbackRate);
  }

  /**
   * The semitone shift that SignalsmithStretch must apply on top of AudioBufferSourceNode.playbackRate
   * so the final heard pitch equals getTotalSemitones() at any playback speed.
   */
  private getStretchSemitones(): number {
    return this.getTotalSemitones() - this.getSpeedSemitones();
  }

  private isProcessingNeeded(): boolean {
    return (
      Math.abs(this.getTotalSemitones()) >= 0.001 ||
      Math.abs(this.playbackRate - 1.0) >= 0.001
    );
  }

  private isVocalAutoLevelActive(): boolean {
    return (
      this.autoLevelVocals &&
      this.isProcessingNeeded() &&
      this.vocalsBuffer !== null &&
      this.vocalLevel > 0.001
    );
  }

  private resetVocalMakeupTracking(seedForCurrentShift = true): void {
    this.dryRmsHistory = [];
    this.dryVocalEnergyAvg = 0;
    this.wetVocalEnergyAvg = 0;

    if (seedForCurrentShift && this.isVocalAutoLevelActive()) {
      // Gentle initial estimate for formant-preserved vocal shift before live RMS converges
      const absShift = Math.abs(this.getTotalSemitones());
      this.vocalMakeupLinear =
        this.formantCompensation && absShift >= 0.5 ? 1.12 : 1.0;
    } else {
      this.vocalMakeupLinear = 1.0;
    }

    if (this.ctx && this.vocalMakeupGain) {
      this.vocalMakeupGain.gain.setTargetAtTime(
        this.vocalMakeupLinear,
        this.ctx.currentTime,
        0.04
      );
    }
  }

  private syncProcessingRouting(immediate = false): void {
    if (
      !this.ctx ||
      !this.instStretchNode ||
      !this.vocalStretchNode ||
      !this.instDryGain ||
      !this.instWetGain ||
      !this.vocalDryGain ||
      !this.vocalWetGain
    ) {
      return;
    }

    const now = this.ctx.currentTime;
    const speedSt = this.getSpeedSemitones();
    const stretchSt = this.getStretchSemitones();
    const processing = this.isProcessingNeeded();

    const instActive = this.isPlaying && processing && this.backingLevel > 0.001;
    const vocalsNeedStretch =
      this.isPlaying && processing && this.vocalsBuffer !== null && this.vocalLevel > 0.001;

    const dryLevel = processing ? 0 : 1;
    const wetLevel = processing ? 1 : 0;

    if (immediate) {
      this.instDryGain.gain.setValueAtTime(dryLevel, now);
      this.instWetGain.gain.setValueAtTime(wetLevel, now);
      this.vocalDryGain.gain.setValueAtTime(dryLevel, now);
      this.vocalWetGain.gain.setValueAtTime(wetLevel, now);
    } else {
      this.instDryGain.gain.setTargetAtTime(dryLevel, now, 0.015);
      this.instWetGain.gain.setTargetAtTime(wetLevel, now, 0.015);
      this.vocalDryGain.gain.setTargetAtTime(dryLevel, now, 0.015);
      this.vocalWetGain.gain.setTargetAtTime(wetLevel, now, 0.015);
    }

    if (!this.isVocalAutoLevelActive()) {
      this.vocalMakeupLinear = 1.0;
      this.vocalMakeupGain?.gain.setTargetAtTime(1.0, now, 0.03);
    }

    this.syncOutputLimiter(immediate);

    const scheduleAt = immediate ? now : now + 0.015;

    // Backing track ALWAYS uses formantCompensation: false to keep drums, guitars, keys, and bass clean.
    // At 0 st + 0.80x speed, playbackRate shifts pitch+formants by -3.86 st and stretch shifts both back by +3.86 st -> 0 st net!
    void this.instStretchNode.schedule({
      output: scheduleAt,
      active: instActive,
      semitones: stretchSt,
      tonalityHz: 8000,
      formantSemitones: 0,
      formantCompensation: false,
    });

    // Separated vocals with formantCompensation=true cancel playbackRate's formant shift via formantSemitones = -speedSt,
    // preserving exact original voice timbre at ANY combination of speed and pitch!
    void this.vocalStretchNode.schedule({
      output: scheduleAt,
      active: vocalsNeedStretch,
      semitones: stretchSt,
      tonalityHz: 8000,
      formantSemitones: this.formantCompensation ? -speedSt : 0,
      formantCompensation: this.formantCompensation,
    });
  }

  public setTickListener(cb: (snap: PlaybackSnapshot) => void): void {
    this.onTick = cb;
  }

  public async loadFile(file: File): Promise<AudioBuffer> {
    this.stop();
    this.clearLoop();
    this.pausedOffset = 0;
    this.originalBuffer = null;
    this.instrumentalBuffer = null;
    this.vocalsBuffer = null;
    this.resetVocalMakeupTracking(false);

    const ctx = await this.ensureContext();
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuffer);

    this.originalBuffer = decoded;
    this.instrumentalBuffer = decoded;
    this.vocalsBuffer = null;
    this.syncProcessingRouting(true);
    this.emitSnapshot(null);
    return decoded;
  }

  public async loadBuffers(params: {
    original: AudioBuffer | null;
    instrumental: AudioBuffer;
    vocals: AudioBuffer | null;
  }): Promise<void> {
    this.stop();
    this.clearLoop();
    this.pausedOffset = 0;

    await this.ensureContext(false);
    this.originalBuffer = params.original;
    this.instrumentalBuffer = params.instrumental;
    this.vocalsBuffer = params.vocals;
    this.resetVocalMakeupTracking(true);
    this.syncProcessingRouting(true);
    this.emitSnapshot(null);
  }

  public setSeparatedStems(instrumental: AudioBuffer, vocals: AudioBuffer): void {
    const wasPlaying = this.isPlaying;
    const pos = this.getCurrentTime();
    if (wasPlaying) {
      this.stopSourcesOnly();
      this.isPlaying = false;
    }

    this.instrumentalBuffer = instrumental;
    this.vocalsBuffer = vocals;
    this.pausedOffset = Math.min(pos, this.getDuration());
    this.resetVocalMakeupTracking(true);
    this.syncProcessingRouting(true);

    if (wasPlaying) {
      void this.play();
    } else {
      this.emitSnapshot(null);
    }
  }

  public setOriginalOnly(original: AudioBuffer): void {
    const wasPlaying = this.isPlaying;
    const pos = this.getCurrentTime();
    if (wasPlaying) {
      this.stopSourcesOnly();
      this.isPlaying = false;
    }

    this.originalBuffer = original;
    this.instrumentalBuffer = original;
    this.vocalsBuffer = null;
    this.pausedOffset = Math.min(pos, this.getDuration());
    this.resetVocalMakeupTracking(true);
    this.syncProcessingRouting(true);

    if (wasPlaying) {
      void this.play();
    } else {
      this.emitSnapshot(null);
    }
  }

  public swapStems(): boolean {
    if (!this.instrumentalBuffer || !this.vocalsBuffer) return false;
    const prevInst = this.instrumentalBuffer;
    const prevVoc = this.vocalsBuffer;
    this.setSeparatedStems(prevVoc, prevInst);
    return true;
  }

  public hasSeparatedStems(): boolean {
    return this.vocalsBuffer !== null && this.instrumentalBuffer !== null;
  }

  public getDuration(): number {
    return this.instrumentalBuffer?.duration ?? this.originalBuffer?.duration ?? 0;
  }

  public getCurrentTime(): number {
    if (!this.isPlaying || !this.ctx) {
      return this.pausedOffset;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.rateAnchorCtxTime);
    const pos = this.rateAnchorSongTime + elapsed * this.activeRate;
    const dur = this.getDuration();
    return Math.min(pos, dur);
  }

  public getTotalSemitones(): number {
    return this.semitones + this.cents / 100;
  }

  public getBackingLevel(): number {
    return this.backingLevel;
  }

  public getVocalLevel(): number {
    return this.vocalLevel;
  }

  public getPlaybackRate(): number {
    return this.playbackRate;
  }

  public getVocalAutoGainDb(): number {
    if (!this.isVocalAutoLevelActive()) return 0;
    const db = 20 * Math.log10(Math.max(0.01, this.vocalMakeupLinear));
    return Math.abs(db) < 0.15 ? 0 : db;
  }

  public getIsPlaying(): boolean {
    return this.isPlaying;
  }

  public setBackingLevel(level: number): void {
    const prevWasActive = this.backingLevel > 0.001;
    this.backingLevel = Math.max(0, Math.min(MAX_STEM_LEVEL, level));
    const nowActive = this.backingLevel > 0.001;
    if (this.ctx && this.instVolumeGain) {
      this.instVolumeGain.gain.setTargetAtTime(this.backingLevel, this.ctx.currentTime, 0.015);
    }
    if (prevWasActive !== nowActive) {
      this.syncProcessingRouting(false);
    } else {
      this.syncOutputLimiter(false);
    }
  }

  public setVocalLevel(level: number): void {
    const prevWasActive = this.vocalLevel > 0.001;
    this.vocalLevel = Math.max(0, Math.min(MAX_STEM_LEVEL, level));
    const nowActive = this.vocalLevel > 0.001;
    if (this.ctx && this.vocalVolumeGain) {
      this.vocalVolumeGain.gain.setTargetAtTime(this.vocalLevel, this.ctx.currentTime, 0.015);
    }
    if (prevWasActive !== nowActive) {
      this.resetVocalMakeupTracking(nowActive);
      this.syncProcessingRouting(false);
    } else {
      this.syncOutputLimiter(false);
    }
  }

  public setPitch(semitones: number, cents: number, formantCompensation: boolean): void {
    const nextSt = Math.max(-12, Math.min(12, Math.round(semitones)));
    const nextCents = Math.max(-50, Math.min(50, Math.round(cents)));
    const changed =
      nextSt !== this.semitones ||
      nextCents !== this.cents ||
      formantCompensation !== this.formantCompensation;
    this.semitones = nextSt;
    this.cents = nextCents;
    this.formantCompensation = formantCompensation;
    if (changed) {
      this.resetVocalMakeupTracking(true);
    }
    this.syncProcessingRouting(false);
  }

  public setPlaybackRate(rate: number): void {
    const clamped = Math.max(MIN_PLAYBACK_RATE, Math.min(MAX_PLAYBACK_RATE, rate));
    if (Math.abs(clamped - this.playbackRate) < 0.0005) return;

    if (this.isPlaying && this.ctx) {
      const now = this.ctx.currentTime;
      // Re-anchor playhead position before applying new playbackRate
      this.rateAnchorSongTime = this.getCurrentTime();
      this.rateAnchorCtxTime = now;
      this.activeRate = clamped;
      this.instSource?.playbackRate.setValueAtTime(clamped, now);
      this.vocalSource?.playbackRate.setValueAtTime(clamped, now);
    }

    this.playbackRate = clamped;
    this.resetVocalMakeupTracking(true);
    this.syncProcessingRouting(false);
  }

  public setAutoLevelVocals(enabled: boolean): void {
    if (this.autoLevelVocals === enabled) return;
    this.autoLevelVocals = enabled;
    this.resetVocalMakeupTracking(enabled);
    this.syncProcessingRouting(false);
  }

  public setLivePitchSource(source: LivePitchSource): void {
    this.livePitchSource = source;
  }

  public setLoopA(): number {
    const t = this.getCurrentTime();
    this.loopStart = t;
    if (this.loopEnd !== null && this.loopEnd <= this.loopStart) {
      this.loopEnd = null;
    }
    this.emitSnapshot(null);
    return t;
  }

  public setLoopB(): number {
    const t = this.getCurrentTime();
    if (this.loopStart === null) {
      this.loopStart = 0;
    }
    if (t > this.loopStart + 0.25) {
      this.loopEnd = t;
    }
    this.emitSnapshot(null);
    return t;
  }

  public clearLoop(): void {
    this.loopStart = null;
    this.loopEnd = null;
    this.emitSnapshot(null);
  }

  public setLoopRange(loopStart: number | null, loopEnd: number | null): void {
    this.loopStart = loopStart;
    this.loopEnd = loopEnd;
    this.emitSnapshot(null);
  }

  public getLoopRange(): { loopStart: number | null; loopEnd: number | null } {
    return { loopStart: this.loopStart, loopEnd: this.loopEnd };
  }

  public async play(): Promise<void> {
    if (!this.instrumentalBuffer) return;
    const ctx = await this.ensureContext(true);
    if (this.isPlaying) return;

    const dur = this.getDuration();
    if (this.pausedOffset >= dur - 0.05) {
      this.pausedOffset = 0;
    }

    this.stopSourcesOnly();

    const instSrc = ctx.createBufferSource();
    instSrc.buffer = this.instrumentalBuffer;
    instSrc.playbackRate.setValueAtTime(this.playbackRate, ctx.currentTime);
    instSrc.connect(this.instInputGain!);
    this.instVolumeGain!.gain.setValueAtTime(this.backingLevel, ctx.currentTime);

    let vocSrc: AudioBufferSourceNode | null = null;
    if (this.vocalsBuffer) {
      vocSrc = ctx.createBufferSource();
      vocSrc.buffer = this.vocalsBuffer;
      vocSrc.playbackRate.setValueAtTime(this.playbackRate, ctx.currentTime);
      // Pre-fader tap for clean vocal melody pitch tracking & dry loudness reference even when vocals are 0%
      vocSrc.connect(this.vocalAnalyser!);
      vocSrc.connect(this.vocalInputGain!);
      this.vocalVolumeGain!.gain.setValueAtTime(this.vocalLevel, ctx.currentTime);
    }

    const startWhen = ctx.currentTime + 0.02;
    instSrc.start(startWhen, this.pausedOffset);
    vocSrc?.start(startWhen, this.pausedOffset);

    this.instSource = instSrc;
    this.vocalSource = vocSrc;
    this.rateAnchorCtxTime = startWhen;
    this.rateAnchorSongTime = this.pausedOffset;
    this.activeRate = this.playbackRate;
    this.isPlaying = true;
    this.dryRmsHistory = [];
    this.syncProcessingRouting(true);

    instSrc.onended = () => {
      // Only handle natural end-of-track (not manual stop/seek)
      if (this.instSource === instSrc && this.isPlaying) {
        if (this.loopStart !== null && this.loopEnd !== null) {
          this.seek(this.loopStart);
        } else {
          this.isPlaying = false;
          this.pausedOffset = 0;
          this.syncProcessingRouting(true);
          this.stopRaf();
          this.emitSnapshot(null);
        }
      }
    };

    this.startRaf();
  }

  public pause(): void {
    if (!this.isPlaying) return;
    this.pausedOffset = this.getCurrentTime();
    this.stopSourcesOnly();
    this.isPlaying = false;
    this.syncProcessingRouting(true);
    this.stopRaf();
    this.emitSnapshot(null);
  }

  public stop(): void {
    this.stopSourcesOnly();
    this.isPlaying = false;
    this.pausedOffset = 0;
    this.syncProcessingRouting(true);
    this.stopRaf();
    this.emitSnapshot(null);
  }

  public seek(seconds: number): void {
    const dur = this.getDuration();
    if (dur <= 0) return;
    const clamped = Math.max(0, Math.min(dur - 0.02, seconds));
    const wasPlaying = this.isPlaying;
    if (wasPlaying) {
      this.stopSourcesOnly();
      this.isPlaying = false;
    }
    this.pausedOffset = clamped;
    this.dryRmsHistory = [];
    if (wasPlaying) {
      void this.play();
    } else {
      this.emitSnapshot(null);
    }
  }

  public skipBy(deltaSeconds: number): void {
    this.seek(this.getCurrentTime() + deltaSeconds);
  }

  private stopSourcesOnly(): void {
    if (this.instSource) {
      const old = this.instSource;
      this.instSource = null;
      old.onended = null;
      try {
        old.stop();
        old.disconnect();
      } catch {
        // Ignore already-stopped source
      }
    }
    if (this.vocalSource) {
      const old = this.vocalSource;
      this.vocalSource = null;
      try {
        old.stop();
        old.disconnect();
      } catch {
        // Ignore already-stopped source
      }
    }
  }

  private updateLiveVocalMakeup(): void {
    if (
      !this.ctx ||
      !this.vocalAnalyser ||
      !this.vocalPostAnalyser ||
      !this.vocalMakeupGain ||
      !this.isVocalAutoLevelActive()
    ) {
      return;
    }

    const now = this.ctx.currentTime;
    this.vocalAnalyser.getFloatTimeDomainData(this.dryVocalRmsBuf);
    this.vocalPostAnalyser.getFloatTimeDomainData(this.wetVocalRmsBuf);

    const dryRmsNow = computeRms(this.dryVocalRmsBuf);
    const wetRmsNow = computeRms(this.wetVocalRmsBuf);

    this.dryRmsHistory.push({ time: now, rms: dryRmsNow });
    // Keep last 400ms of dry RMS samples
    while (this.dryRmsHistory.length > 0 && now - this.dryRmsHistory[0].time > 0.4) {
      this.dryRmsHistory.shift();
    }

    // Find the dry RMS sample aligned with the stretcher's output latency (~100ms earlier)
    const targetTime = now - this.stretchLatencySec;
    let alignedDryRms: number | null = null;
    for (let i = this.dryRmsHistory.length - 1; i >= 0; i--) {
      if (this.dryRmsHistory[i].time <= targetTime) {
        alignedDryRms = this.dryRmsHistory[i].rms;
        break;
      }
    }

    if (alignedDryRms === null) return;

    // Only adapt during real vocal passages (above ~ -35 dBFS) so silence gaps never cause pumping
    if (alignedDryRms > 0.018 && wetRmsNow > 0.004) {
      if (this.dryVocalEnergyAvg <= 0) {
        this.dryVocalEnergyAvg = alignedDryRms;
        this.wetVocalEnergyAvg = wetRmsNow;
      } else {
        this.dryVocalEnergyAvg = this.dryVocalEnergyAvg * 0.94 + alignedDryRms * 0.06;
        this.wetVocalEnergyAvg = this.wetVocalEnergyAvg * 0.94 + wetRmsNow * 0.06;
      }

      const rawRatio = this.dryVocalEnergyAvg / Math.max(1e-5, this.wetVocalEnergyAvg);
      const clampedRatio = Math.max(0.9, Math.min(2.25, rawRatio));
      this.vocalMakeupLinear = this.vocalMakeupLinear * 0.9 + clampedRatio * 0.1;
      this.vocalMakeupGain.gain.setTargetAtTime(this.vocalMakeupLinear, now, 0.16);
    }
  }

  private startRaf(): void {
    this.stopRaf();
    const tick = () => {
      if (!this.isPlaying) return;

      const current = this.getCurrentTime();
      if (this.loopStart !== null && this.loopEnd !== null && current >= this.loopEnd) {
        this.seek(this.loopStart);
        return;
      }

      this.updateLiveVocalMakeup();

      let livePitch: PitchReading | null = null;
      if (this.ctx) {
        const useVocals = this.livePitchSource === 'vocals' && this.vocalsBuffer !== null;
        const analyser = useVocals ? this.vocalAnalyser : this.mixAnalyser;
        if (analyser) {
          analyser.getFloatTimeDomainData(this.pitchFrameBuf);
          // Analyser taps pre-stretch (already shifted by playbackRate), so add stretchSemitones
          // to display the exact final heard pitch at any speed + pitch combination.
          livePitch = detectLivePitchYIN(
            this.pitchFrameBuf,
            this.ctx.sampleRate,
            this.getStretchSemitones()
          );
        }
      }

      this.emitSnapshot(livePitch);
      this.rafId = window.requestAnimationFrame(tick);
    };

    this.rafId = window.requestAnimationFrame(tick);
  }

  private stopRaf(): void {
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private emitSnapshot(livePitch: PitchReading | null): void {
    this.onTick?.({
      currentTime: this.getCurrentTime(),
      duration: this.getDuration(),
      isPlaying: this.isPlaying,
      loopStart: this.loopStart,
      loopEnd: this.loopEnd,
      livePitch,
      vocalAutoGainDb: this.getVocalAutoGainDb(),
    });
  }
}
