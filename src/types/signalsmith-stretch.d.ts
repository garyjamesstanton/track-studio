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
    schedule(options: StretchScheduleOptions): Promise<unknown> | void;
    start(when?: number, offset?: number, duration?: number, rate?: number, semitones?: number): Promise<unknown> | void;
    stop(when?: number): Promise<unknown> | void;
    addBuffers(buffers: Float32Array[]): Promise<number>;
    dropBuffers(toSeconds?: number): Promise<{ start: number; end: number } | void>;
    latency(): Promise<number> | number;
    configure(options: StretchConfigureOptions): Promise<void> | void;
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
