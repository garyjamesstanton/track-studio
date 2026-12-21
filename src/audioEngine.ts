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
}

const LIVE_STRETCH_CONFIG = {
  blockMs: 100,
  intervalMs: 25,
  splitComputation: true,
} as const;

export class TrackAudioEngine {
  private ctx: AudioContext | null = null;
  private instStretchNode: SignalsmithStretchNode | null = null;
  private vocalStretchNode: SignalsmithStretchNode | null = null;
  private dryMixBus: GainNode | null = null;
  private dryOutGain: GainNode | null = null;
  private wetOutGain: GainNode | null = null;
  private instGain: GainNode | null = null;
  private vocalGain: GainNode | null = null;
  private masterGain: GainNode | null = null;
  private vocalAnalyser: AnalyserNode | null = null;
  private mixAnalyser: AnalyserNode | null = null;
  private pitchFrameBuf: Float32Array<ArrayBuffer> = new Float32Array(2048);

  private instSource: AudioBufferSourceNode | null = null;
  private vocalSource: AudioBufferSourceNode | null = null;

  public originalBuffer: AudioBuffer | null = null;
  public instrumentalBuffer: AudioBuffer | null = null;
  public vocalsBuffer: AudioBuffer | null = null;

  private vocalLevel = 1.0; // 0..1
  private semitones = 0; // -12..+12
  private cents = 0; // -50..+50
  private formantCompensation = true;
  private livePitchSource: LivePitchSource = 'vocals';

  private isPlaying = false;
  private startCtxTime = 0;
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
      this.dryMixBus = this.ctx.createGain();
      this.dryOutGain = this.ctx.createGain();
      this.wetOutGain = this.ctx.createGain();
      this.instGain = this.ctx.createGain();
      this.vocalGain = this.ctx.createGain();
      this.masterGain = this.ctx.createGain();

      this.vocalAnalyser = this.ctx.createAnalyser();
      this.vocalAnalyser.fftSize = 2048;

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

      // Dry bypass path (100% bit-transparent at 0 st / 0 cents) + mix analyser tap
      this.instGain.connect(this.dryMixBus);
      this.vocalGain.connect(this.dryMixBus);
      this.dryMixBus.connect(this.mixAnalyser);
      this.dryMixBus.connect(this.dryOutGain);
      this.dryOutGain.connect(this.masterGain);

      // Wet split-stem pitch-shifted path (identical latency on both stems)
      this.instGain.connect(this.instStretchNode);
      this.vocalGain.connect(this.vocalStretchNode);
      this.instStretchNode.connect(this.wetOutGain);
      this.vocalStretchNode.connect(this.wetOutGain);
      this.wetOutGain.connect(this.masterGain);

      this.masterGain.connect(this.ctx.destination);

      this.syncPitchRouting(true);
    }

    return this.ctx;
  }

  private isPitchShifted(): boolean {
    return Math.abs(this.getTotalSemitones()) >= 0.001;
  }

  private syncPitchRouting(immediate = false): void {
    if (!this.ctx || !this.instStretchNode || !this.vocalStretchNode || !this.dryOutGain || !this.wetOutGain) {
      return;
    }

    const now = this.ctx.currentTime;
    const totalSt = this.getTotalSemitones();
    const shifted = this.isPitchShifted();
    const instActive = this.isPlaying && shifted;
    const vocalsNeedStretch = instActive && this.vocalsBuffer !== null && this.vocalLevel > 0.001;

    if (immediate) {
      this.dryOutGain.gain.setValueAtTime(shifted ? 0 : 1, now);
      this.wetOutGain.gain.setValueAtTime(shifted ? 1 : 0, now);
    } else {
      this.dryOutGain.gain.setTargetAtTime(shifted ? 0 : 1, now, 0.015);
      this.wetOutGain.gain.setTargetAtTime(shifted ? 1 : 0, now, 0.015);
    }

    const scheduleAt = immediate ? now : now + 0.015;

    // Backing track ALWAYS uses formantCompensation: false to keep drums, guitars, keys, and bass clean
    void this.instStretchNode.schedule({
      output: scheduleAt,
      active: instActive,
      semitones: totalSt,
      tonalityHz: 8000,
      formantSemitones: 0,
      formantCompensation: false,
    });

    // Separated vocals use Vocal Formant Preservation and sleep (active: false) at 0% vocal level
    void this.vocalStretchNode.schedule({
      output: scheduleAt,
      active: vocalsNeedStretch,
      semitones: totalSt,
      tonalityHz: 8000,
      formantSemitones: 0,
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

    const ctx = await this.ensureContext();
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuffer);

    this.originalBuffer = decoded;
    this.instrumentalBuffer = decoded;
    this.vocalsBuffer = null;
    this.syncPitchRouting(true);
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
    this.syncPitchRouting(true);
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
    this.syncPitchRouting(true);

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
    const elapsed = this.ctx.currentTime - this.startCtxTime;
    const pos = this.pausedOffset + Math.max(0, elapsed);
    const dur = this.getDuration();
    return Math.min(pos, dur);
  }

  public getTotalSemitones(): number {
    return this.semitones + this.cents / 100;
  }

  public getVocalLevel(): number {
    return this.vocalLevel;
  }

  public getIsPlaying(): boolean {
    return this.isPlaying;
  }

  public setVocalLevel(level01: number): void {
    const prevWasActive = this.vocalLevel > 0.001;
    this.vocalLevel = Math.max(0, Math.min(1, level01));
    const nowActive = this.vocalLevel > 0.001;
    if (this.ctx && this.vocalGain) {
      this.vocalGain.gain.setTargetAtTime(this.vocalLevel, this.ctx.currentTime, 0.015);
    }
    if (prevWasActive !== nowActive) {
      this.syncPitchRouting(false);
    }
  }

  public setPitch(semitones: number, cents: number, formantCompensation: boolean): void {
    this.semitones = Math.max(-12, Math.min(12, Math.round(semitones)));
    this.cents = Math.max(-50, Math.min(50, Math.round(cents)));
    this.formantCompensation = formantCompensation;
    this.syncPitchRouting(false);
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
    instSrc.connect(this.instGain!);
    this.instGain!.gain.setValueAtTime(1.0, ctx.currentTime);

    let vocSrc: AudioBufferSourceNode | null = null;
    if (this.vocalsBuffer) {
      vocSrc = ctx.createBufferSource();
      vocSrc.buffer = this.vocalsBuffer;
      // Pre-fader tap for clean vocal melody pitch tracking even when vocal slider is 0%
      vocSrc.connect(this.vocalAnalyser!);
      vocSrc.connect(this.vocalGain!);
      this.vocalGain!.gain.setValueAtTime(this.vocalLevel, ctx.currentTime);
    }

    const startWhen = ctx.currentTime + 0.02;
    instSrc.start(startWhen, this.pausedOffset);
    vocSrc?.start(startWhen, this.pausedOffset);

    this.instSource = instSrc;
    this.vocalSource = vocSrc;
    this.startCtxTime = startWhen;
    this.isPlaying = true;
    this.syncPitchRouting(true);

    instSrc.onended = () => {
      // Only handle natural end-of-track (not manual stop/seek)
      if (this.instSource === instSrc && this.isPlaying) {
        if (this.loopStart !== null && this.loopEnd !== null) {
          this.seek(this.loopStart);
        } else {
          this.isPlaying = false;
          this.pausedOffset = 0;
          this.syncPitchRouting(true);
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
    this.syncPitchRouting(true);
    this.stopRaf();
    this.emitSnapshot(null);
  }

  public stop(): void {
    this.stopSourcesOnly();
    this.isPlaying = false;
    this.pausedOffset = 0;
    this.syncPitchRouting(true);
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

  private startRaf(): void {
    this.stopRaf();
    const tick = () => {
      if (!this.isPlaying) return;

      const current = this.getCurrentTime();
      if (this.loopStart !== null && this.loopEnd !== null && current >= this.loopEnd) {
        this.seek(this.loopStart);
        return;
      }

      let livePitch: PitchReading | null = null;
      if (this.ctx) {
        const useVocals = this.livePitchSource === 'vocals' && this.vocalsBuffer !== null;
        const analyser = useVocals ? this.vocalAnalyser : this.mixAnalyser;
        if (analyser) {
          analyser.getFloatTimeDomainData(this.pitchFrameBuf);
          livePitch = detectLivePitchYIN(
            this.pitchFrameBuf,
            this.ctx.sampleRate,
            this.getTotalSemitones()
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
    });
  }
}
