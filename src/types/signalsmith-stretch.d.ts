declare module 'signalsmith-stretch' {
  export interface StretchScheduleOptions {
    output?: number;
    active?: boolean;
    input?: number;
    rate?: number;
    semitones?: number;
    tonalityHz?: number;
    formantSemitones?: number;
    formantCompensation?: boolean;
    formantBaseHz?: number;
    loopStart?: number;
    loopEnd?: number;
  }

  export interface StretchConfigureOptions {
    preset?: 'default' | 'cheaper';
    blockMs?: number | null;
    intervalMs?: number;
    splitComputation?: boolean;
  }

  export interface SignalsmithStretchNode extends AudioNode {
    inputTime: number;
    setUpdateInterval(seconds: number, callback?: () => void): void;
    schedule(options: StretchScheduleOptions): void;
    start(when?: number, offset?: number, duration?: number, rate?: number, semitones?: number): void;
    stop(when?: number): void;
    addBuffers(buffers: Float32Array[]): Promise<number>;
    dropBuffers(toSeconds?: number): Promise<{ start: number; end: number } | void>;
    latency(): number;
    configure(options: StretchConfigureOptions): void;
  }

  export default function SignalsmithStretch(
    audioContext: BaseAudioContext,
    channelOptions?: {
      numberOfInputs?: number;
      numberOfOutputs?: number;
      outputChannelCount?: number[];
    }
  ): Promise<SignalsmithStretchNode>;
}
