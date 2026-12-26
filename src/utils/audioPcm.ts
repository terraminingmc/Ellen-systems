export function downsampleBuffer(
  buffer: Float32Array,
  inputSampleRate: number,
  targetSampleRate = 16000
): Float32Array {
  if (inputSampleRate === targetSampleRate) {
    return buffer;
  }
  const ratio = inputSampleRate / targetSampleRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

export function float32ToPcm16BinaryPacket(
  float32Data: Float32Array,
  inputSampleRate: number
): Uint8Array<ArrayBuffer> {
  const resampled = downsampleBuffer(float32Data, inputSampleRate, 16000);
  const buffer = new ArrayBuffer(1 + resampled.length * 2);
  const packet = new Uint8Array(buffer);
  packet[0] = 0x02;
  const view = new DataView(buffer, 1);
  for (let i = 0; i < resampled.length; i++) {
    const clamped = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }
  return packet;
}

/**
 * Computes normalized RMS energy (0..1) of a 0x02-prefixed 16-bit PCM uplink packet.
 */
export function computePcm16PacketRms(packet: ArrayBuffer | Uint8Array): number {
  const bytes = packet instanceof Uint8Array ? packet : new Uint8Array(packet);
  const sampleCount = Math.floor((bytes.byteLength - 1) / 2);
  if (sampleCount <= 0) return 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset + 1, sampleCount * 2);
  let sumSq = 0;
  let counted = 0;
  for (let i = 0; i < sampleCount; i += 2) {
    const s = view.getInt16(i * 2, true) / 32768;
    sumSq += s * s;
    counted += 1;
  }
  return counted > 0 ? Math.sqrt(sumSq / counted) : 0;
}

export interface VoicePacketMetrics {
  rms: number;
  speechBandRms: number;
  zcr: number;
}

/**
 * Computes full-band RMS, human-voice-band RMS (~320-3500 Hz via lightweight 1-pole IIR filters),
 * and speech-band zero-crossing rate on a 0x02-prefixed 16kHz PCM16 packet.
 * Rejects low-frequency footsteps/bumps (<250 Hz) and high-frequency fabric rustle/hiss.
 */
export function analyzePcm16VoicePacket(packet: ArrayBuffer | Uint8Array): VoicePacketMetrics {
  const bytes = packet instanceof Uint8Array ? packet : new Uint8Array(packet);
  const sampleCount = Math.floor((bytes.byteLength - 1) / 2);
  if (sampleCount <= 1) {
    return { rms: 0, speechBandRms: 0, zcr: 0 };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + 1, sampleCount * 2);
  let sumSq = 0;
  let bandSumSq = 0;
  let zeroCrossings = 0;

  // 1-pole high-pass (~320 Hz @ 16kHz, alpha=0.88) + 1-pole low-pass (~3.2kHz, beta=0.55)
  let prevX = 0;
  let hp = 0;
  let bp = 0;
  let prevBp = 0;

  for (let i = 0; i < sampleCount; i += 1) {
    const x = view.getInt16(i * 2, true) / 32768;
    sumSq += x * x;
    hp = 0.88 * (hp + x - prevX);
    prevX = x;
    bp = bp + 0.55 * (hp - bp);
    bandSumSq += bp * bp;
    if ((bp >= 0 && prevBp < 0) || (bp < 0 && prevBp >= 0)) {
      zeroCrossings += 1;
    }
    prevBp = bp;
  }

  return {
    rms: Math.sqrt(sumSq / sampleCount),
    speechBandRms: Math.sqrt(bandSumSq / sampleCount),
    zcr: zeroCrossings / sampleCount,
  };
}

/**
 * Returns a clean 0x02-prefixed silent PCM16 packet matching the source packet length
 * so continuous audio framing never stalls while wind/traffic noise is gated.
 */
export function createSilentPcm16Packet(byteLength: number): Uint8Array<ArrayBuffer> {
  const buf = new ArrayBuffer(Math.max(3, byteLength));
  const out = new Uint8Array(buf);
  out[0] = 0x02;
  return out;
}

export function pcm24kBinaryToFloat32(
  buffer: ArrayBuffer,
  byteOffset = 1
): Float32Array {
  const sampleCount = Math.floor((buffer.byteLength - byteOffset) / 2);
  const view = new DataView(buffer, byteOffset);
  const float32 = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    float32[i] = view.getInt16(i * 2, true) / 32768;
  }
  return float32;
}

export function pcm24kBase64ToFloat32(base64: string): Float32Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return pcm24kBinaryToFloat32(bytes.buffer, 0);
}

export function createMicWorkletBlobUrl(): string {
  const processorCode = `
class Pcm16MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.prevSample = 0;
    this.chunkSize = 1024;
    this.outBuf = new Int16Array(this.chunkSize);
    this.outIdx = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const ch = input[0];
    const len = ch.length;
    while (this.phase < len) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;
      const s0 = idx === 0 && frac < 0 ? this.prevSample : ch[idx];
      const s1 = idx + 1 < len ? ch[idx + 1] : ch[len - 1];
      const s = s0 + (s1 - s0) * frac;
      const clamped = s < -1 ? -1 : s > 1 ? 1 : s;
      this.outBuf[this.outIdx++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      if (this.outIdx >= this.chunkSize) {
        const packet = new Uint8Array(1 + this.chunkSize * 2);
        packet[0] = 0x02;
        packet.set(new Uint8Array(this.outBuf.buffer), 1);
        this.port.postMessage(packet.buffer, [packet.buffer]);
        this.outIdx = 0;
      }
      this.phase += this.ratio;
    }
    this.prevSample = ch[len - 1];
    this.phase -= len;
    return true;
  }
}
registerProcessor('pcm16-mic-processor', Pcm16MicProcessor);
`;
  const blob = new Blob([processorCode], { type: "application/javascript" });
  return URL.createObjectURL(blob);
}

let lastWelcomeMelodyAt = 0;
let lastFarewellMelodyAt = 0;

interface MelodyNote {
  freq: number;
  offset: number;
  duration: number;
  peak: number;
}

function playSoftMelody(
  ctx: AudioContext | null,
  notes: MelodyNote[],
  cutoffHz: number,
  masterVolume: number,
  pan = 0
) {
  if (!ctx || ctx.state === "closed") return;
  try {
    if (ctx.state === "suspended") {
      void ctx.resume();
    }
    const now = ctx.currentTime + 0.02;

    // Gentle low-pass master bus for a warm, felt-bell tone with zero harshness
    const masterGain = ctx.createGain();
    masterGain.gain.setValueAtTime(masterVolume, now);

    const warmthFilter = ctx.createBiquadFilter();
    warmthFilter.type = "lowpass";
    warmthFilter.frequency.setValueAtTime(cutoffHz, now);
    warmthFilter.Q.setValueAtTime(0.6, now);

    let panner: StereoPannerNode | null = null;
    warmthFilter.connect(masterGain);
    if (pan !== 0 && typeof ctx.createStereoPanner === "function") {
      panner = ctx.createStereoPanner();
      panner.pan.setValueAtTime(Math.max(-0.9, Math.min(0.9, pan)), now);
      masterGain.connect(panner);
      panner.connect(ctx.destination);
    } else {
      masterGain.connect(ctx.destination);
    }

    let maxEnd = now;
    for (const note of notes) {
      const startAt = now + note.offset;
      const endAt = startAt + note.duration;
      if (endAt > maxEnd) maxEnd = endAt;

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, startAt);
      env.gain.linearRampToValueAtTime(note.peak, startAt + 0.032);
      env.gain.exponentialRampToValueAtTime(0.0001, endAt);
      env.connect(warmthFilter);

      // Pure fundamental sine for clarity and softness
      const sine = ctx.createOscillator();
      sine.type = "sine";
      sine.frequency.setValueAtTime(note.freq, startAt);
      sine.connect(env);
      sine.start(startAt);
      sine.stop(endAt + 0.04);

      // Subtle warm triangle layer blended low underneath
      const triGain = ctx.createGain();
      triGain.gain.setValueAtTime(0.16, startAt);
      triGain.connect(env);

      const tri = ctx.createOscillator();
      tri.type = "triangle";
      tri.frequency.setValueAtTime(note.freq, startAt);
      tri.connect(triGain);
      tri.start(startAt);
      tri.stop(endAt + 0.04);
    }

    const totalMs = Math.ceil((maxEnd - ctx.currentTime + 0.12) * 1000);
    window.setTimeout(() => {
      try {
        warmthFilter.disconnect();
        masterGain.disconnect();
        panner?.disconnect();
      } catch {
        // Context may already be closed
      }
    }, Math.max(200, totalMs));
  } catch {
    // Ignore WebAudio scheduling issues if context is suspended or blocked
  }
}

/**
 * Plays a warm, clearly audible (~0.72s) ascending welcome melody using Web Audio
 * so it finishes cleanly before the guide starts speaking.
 */
export function playWelcomeMelody(ctx: AudioContext | null) {
  const nowWall = Date.now();
  if (nowWall - lastWelcomeMelodyAt < 2500) return;
  lastWelcomeMelodyAt = nowWall;

  playSoftMelody(
    ctx,
    [
      { freq: 261.63, offset: 0.0, duration: 0.30, peak: 0.62 },  // C4
      { freq: 329.63, offset: 0.11, duration: 0.32, peak: 0.68 }, // E4
      { freq: 392.0, offset: 0.22, duration: 0.35, peak: 0.74 },  // G4
      { freq: 523.25, offset: 0.34, duration: 0.42, peak: 0.85 }, // C5
    ],
    1950,
    0.26
  );
}

let lastReadyMelodyAt = 0;

/**
 * Plays a short, crisp two-tone ascending ready chime (~0.42s) the moment startup
 * calibration & room description finish and live guidance unlocks.
 */
export function playReadyMelody(ctx: AudioContext | null) {
  const nowWall = Date.now();
  if (nowWall - lastReadyMelodyAt < 1800) return;
  lastReadyMelodyAt = nowWall;

  playSoftMelody(
    ctx,
    [
      { freq: 392.0, offset: 0.0, duration: 0.20, peak: 0.68 },  // G4
      { freq: 523.25, offset: 0.13, duration: 0.30, peak: 0.82 }, // C5
    ],
    2050,
    0.25
  );
}

/**
 * Plays a warm, clearly audible (~1.55s) descending farewell melody matching the welcome motif.
 */
export function playFarewellMelody(ctx: AudioContext | null) {
  const nowWall = Date.now();
  if (nowWall - lastFarewellMelodyAt < 1800) return;
  lastFarewellMelodyAt = nowWall;

  playSoftMelody(
    ctx,
    [
      { freq: 523.25, offset: 0.0, duration: 0.62, peak: 0.68 },  // C5
      { freq: 392.0, offset: 0.17, duration: 0.66, peak: 0.66 },  // G4
      { freq: 329.63, offset: 0.34, duration: 0.72, peak: 0.64 }, // E4
      { freq: 261.63, offset: 0.52, duration: 1.0, peak: 0.78 },  // C4 (resting home note)
      { freq: 196.0, offset: 0.56, duration: 0.92, peak: 0.32 },  // Soft warm G3 underneath
    ],
    1850,
    0.26
  );
}

let lastStairsDownToneAt = 0;

/**
 * Plays a crisp, unmistakable 3-step descending cockpit-style warning tone (~0.36s)
 * reserved exclusively for downward stairs ("trappa nedåt").
 * Designed to cut clearly through speech and outdoor noise on iPhone Safari speakers
 * (including lower-gain VoiceChat mode) without using a panic/shock siren that could
 * startle a blind user into flinching at a stair edge.
 * Returns true if the tone was scheduled, false if throttled or unavailable.
 */
export function playStairsDownWarning(
  ctx: AudioContext | null,
  forceLocal = false
): boolean {
  if (!ctx || ctx.state === "closed") return false;
  const nowWall = Date.now();
  const minCooldownMs = forceLocal ? 3000 : 4200;
  if (nowWall - lastStairsDownToneAt < minCooldownMs) return false;
  lastStairsDownToneAt = nowWall;

  try {
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }
    const tStart = ctx.currentTime + 0.008;

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(2600, tStart);
    filter.Q.setValueAtTime(0.9, tStart);

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.85, tStart);
    filter.connect(master);
    master.connect(ctx.destination);

    // Three decisive descending steps: A5 -> E5 -> A4 with octave reinforcement
    const steps = [
      { offset: 0.0, mainHz: 880.0, subHz: 440.0, dur: 0.088, gain: 0.92 },
      { offset: 0.105, mainHz: 659.25, subHz: 329.63, dur: 0.092, gain: 0.96 },
      { offset: 0.215, mainHz: 440.0, subHz: 220.0, dur: 0.155, gain: 1.0 },
    ];

    for (const step of steps) {
      const t0 = tStart + step.offset;
      const t1 = t0 + step.dur;

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(step.gain, t0 + 0.007);
      env.gain.setValueAtTime(step.gain * 0.88, t0 + step.dur * 0.55);
      env.gain.exponentialRampToValueAtTime(0.0001, t1);
      env.connect(filter);

      const mainOsc = ctx.createOscillator();
      mainOsc.type = "triangle";
      mainOsc.frequency.setValueAtTime(step.mainHz, t0);
      mainOsc.connect(env);
      mainOsc.start(t0);
      mainOsc.stop(t1 + 0.015);

      const subGain = ctx.createGain();
      subGain.gain.setValueAtTime(0.36, t0);
      subGain.connect(env);

      const subOsc = ctx.createOscillator();
      subOsc.type = "sine";
      subOsc.frequency.setValueAtTime(step.subHz, t0);
      subOsc.connect(subGain);
      subOsc.start(t0);
      subOsc.stop(t1 + 0.015);
    }

    window.setTimeout(() => {
      try {
        filter.disconnect();
        master.disconnect();
      } catch {
        // Context may already be closed
      }
    }, 520);
    return true;
  } catch {
    return false;
  }
}

let workingLoopTimer: number | null = null;
let workingSafetyTimer: number | null = null;
let workingMasterGain: GainNode | null = null;
let workingFilter: BiquadFilterNode | null = null;
let workingCtx: AudioContext | null = null;
let workingPhraseIndex = 0;

const WORKING_PHRASES: MelodyNote[][] = [
  [
    { freq: 329.63, offset: 0.0, duration: 0.34, peak: 0.52 }, // E4
    { freq: 392.0, offset: 0.22, duration: 0.36, peak: 0.58 }, // G4
    { freq: 440.0, offset: 0.44, duration: 0.40, peak: 0.62 }, // A4
    { freq: 523.25, offset: 0.66, duration: 0.50, peak: 0.66 }, // C5
  ],
  [
    { freq: 440.0, offset: 0.0, duration: 0.34, peak: 0.54 }, // A4
    { freq: 392.0, offset: 0.22, duration: 0.36, peak: 0.58 }, // G4
    { freq: 329.63, offset: 0.44, duration: 0.42, peak: 0.56 }, // E4
    { freq: 392.0, offset: 0.68, duration: 0.48, peak: 0.60 }, // G4
  ],
];

/**
 * Stops the background working/waiting melody with a smooth 90ms fade-out (zero audio clicks).
 */
export function stopWorkingMelody() {
  if (workingLoopTimer !== null) {
    window.clearInterval(workingLoopTimer);
    workingLoopTimer = null;
  }
  if (workingSafetyTimer !== null) {
    window.clearTimeout(workingSafetyTimer);
    workingSafetyTimer = null;
  }
  const gain = workingMasterGain;
  const filter = workingFilter;
  const ctx = workingCtx;
  workingMasterGain = null;
  workingFilter = null;
  workingCtx = null;

  if (gain && ctx && ctx.state !== "closed") {
    try {
      const now = ctx.currentTime;
      gain.gain.cancelScheduledValues(now);
      gain.gain.setValueAtTime(Math.max(0.0001, gain.gain.value), now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
      window.setTimeout(() => {
        try {
          filter?.disconnect();
          gain.disconnect();
        } catch {
          // Ignore disconnect after context close
        }
      }, 140);
    } catch {
      try {
        filter?.disconnect();
        gain.disconnect();
      } catch {
        // Ignore
      }
    }
  }
}

/**
 * Plays a gentle, reassuring looping melody while the app is processing/saving/searching
 * memory or waiting for the guide's reply so a blind user hears activity in the background.
 * Automatically stops via stopWorkingMelody() as soon as the guide starts speaking.
 */
export function startWorkingMelody(ctx: AudioContext | null) {
  if (!ctx || ctx.state === "closed") return;
  if (workingLoopTimer !== null && workingCtx === ctx) {
    return;
  }
  stopWorkingMelody();

  try {
    if (ctx.state === "suspended") {
      void ctx.resume();
    }
    const now = ctx.currentTime;
    const masterGain = ctx.createGain();
    masterGain.gain.setValueAtTime(0.0001, now);
    masterGain.gain.linearRampToValueAtTime(0.19, now + 0.08);

    const warmthFilter = ctx.createBiquadFilter();
    warmthFilter.type = "lowpass";
    warmthFilter.frequency.setValueAtTime(1650, now);
    warmthFilter.Q.setValueAtTime(0.55, now);

    warmthFilter.connect(masterGain);
    masterGain.connect(ctx.destination);

    workingCtx = ctx;
    workingMasterGain = masterGain;
    workingFilter = warmthFilter;
    workingPhraseIndex = 0;

    const schedulePhrase = () => {
      if (!workingCtx || workingCtx.state === "closed" || !workingFilter) {
        stopWorkingMelody();
        return;
      }
      try {
        const t0 = workingCtx.currentTime + 0.02;
        const phrase = WORKING_PHRASES[workingPhraseIndex % WORKING_PHRASES.length];
        workingPhraseIndex += 1;

        for (const note of phrase) {
          const startAt = t0 + note.offset;
          const endAt = startAt + note.duration;

          const env = workingCtx.createGain();
          env.gain.setValueAtTime(0.0001, startAt);
          env.gain.linearRampToValueAtTime(note.peak, startAt + 0.03);
          env.gain.exponentialRampToValueAtTime(0.0001, endAt);
          env.connect(workingFilter);

          const sine = workingCtx.createOscillator();
          sine.type = "sine";
          sine.frequency.setValueAtTime(note.freq, startAt);
          sine.connect(env);
          sine.start(startAt);
          sine.stop(endAt + 0.04);

          const triGain = workingCtx.createGain();
          triGain.gain.setValueAtTime(0.14, startAt);
          triGain.connect(env);

          const tri = workingCtx.createOscillator();
          tri.type = "triangle";
          tri.frequency.setValueAtTime(note.freq, startAt);
          tri.connect(triGain);
          tri.start(startAt);
          tri.stop(endAt + 0.04);
        }
      } catch {
        stopWorkingMelody();
      }
    };

    schedulePhrase();
    workingLoopTimer = window.setInterval(schedulePhrase, 1250);
    // Hard safety cap so the waiting melody can never get stuck playing indefinitely
    workingSafetyTimer = window.setTimeout(() => {
      stopWorkingMelody();
    }, 12000);
  } catch {
    stopWorkingMelody();
  }
}

export function playEarcon(
  ctx: AudioContext | null,
  kind:
    | "start"
    | "stop"
    | "danger"
    | "caution"
    | "shift"
    | "assistant"
    | "guide"
    | "proximity"
    | "reconnect"
    | "dark"
    | "tap"
    | "memory_saved"
    | "finder_warm"
    | "finder_hot"
    | "finder_found"
    | "radar_warn"
    | "radar_urgent"
    | "collision_stop",
  pan = 0
) {
  if (!ctx || ctx.state === "closed") return;
  if (kind === "start") {
    playWelcomeMelody(ctx);
    return;
  }
  if (kind === "stop") {
    playFarewellMelody(ctx);
    return;
  }
  if (kind === "collision_stop") {
    // Authoritative, dry, unmistakable two-beat tactical STOP pulse (left/center/right stereo).
    // Combines a deep punchy low-mid body thump (185->98 Hz) + crisp brake transient (520->360 Hz)
    // so it commands immediate attention on phone speakers without sounding like a soft chime or shrill screech.
    try {
      if (ctx.state === "suspended") {
        void ctx.resume().catch(() => {});
      }
      const now = ctx.currentTime + 0.006;

      const bodyFilter = ctx.createBiquadFilter();
      bodyFilter.type = "lowpass";
      bodyFilter.frequency.setValueAtTime(1150, now);
      bodyFilter.Q.setValueAtTime(1.1, now);

      const master = ctx.createGain();
      master.gain.setValueAtTime(0.78, now);
      bodyFilter.connect(master);

      let panner: StereoPannerNode | null = null;
      if (pan !== 0 && typeof ctx.createStereoPanner === "function") {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-0.92, Math.min(0.92, pan)), now);
        master.connect(panner);
        panner.connect(ctx.destination);
      } else {
        master.connect(ctx.destination);
      }

      const beats = [
        { offset: 0.0, bodyStart: 195, bodyEnd: 102, clickStart: 540, clickEnd: 370, dur: 0.115 },
        { offset: 0.145, bodyStart: 175, bodyEnd: 88, clickStart: 480, clickEnd: 320, dur: 0.145 },
      ];

      for (const b of beats) {
        const t0 = now + b.offset;
        const t1 = t0 + b.dur;

        // 1. Deep tactile low-mid punch
        const bodyEnv = ctx.createGain();
        bodyEnv.gain.setValueAtTime(0.0001, t0);
        bodyEnv.gain.linearRampToValueAtTime(1.0, t0 + 0.007);
        bodyEnv.gain.exponentialRampToValueAtTime(0.0001, t1);
        bodyEnv.connect(bodyFilter);

        const bodyOsc = ctx.createOscillator();
        bodyOsc.type = "sawtooth";
        bodyOsc.frequency.setValueAtTime(b.bodyStart, t0);
        bodyOsc.frequency.exponentialRampToValueAtTime(b.bodyEnd, t1);
        bodyOsc.connect(bodyEnv);
        bodyOsc.start(t0);
        bodyOsc.stop(t1 + 0.015);

        // 2. Crisp mid-band transient so tiny phone speakers cut through cleanly
        const clickEndT = t0 + 0.065;
        const clickEnv = ctx.createGain();
        clickEnv.gain.setValueAtTime(0.0001, t0);
        clickEnv.gain.linearRampToValueAtTime(0.62, t0 + 0.005);
        clickEnv.gain.exponentialRampToValueAtTime(0.0001, clickEndT);
        clickEnv.connect(master);

        const clickOsc = ctx.createOscillator();
        clickOsc.type = "triangle";
        clickOsc.frequency.setValueAtTime(b.clickStart, t0);
        clickOsc.frequency.exponentialRampToValueAtTime(b.clickEnd, clickEndT);
        clickOsc.connect(clickEnv);
        clickOsc.start(t0);
        clickOsc.stop(clickEndT + 0.015);
      }

      window.setTimeout(() => {
        try {
          bodyFilter.disconnect();
          master.disconnect();
          panner?.disconnect();
        } catch {
          // Context may already be closed
        }
      }, 420);
    } catch {
      // Ignore WebAudio scheduling issues
    }
    return;
  }
  if (kind === "tap") {
    playSoftMelody(
      ctx,
      [{ freq: 523.25, offset: 0.0, duration: 0.085, peak: 0.45 }],
      1800,
      0.14
    );
    return;
  }
  if (kind === "memory_saved") {
    playSoftMelody(
      ctx,
      [
        { freq: 440.0, offset: 0.0, duration: 0.14, peak: 0.48 },
        { freq: 587.33, offset: 0.075, duration: 0.22, peak: 0.54 },
      ],
      1900,
      0.16
    );
    return;
  }
  if (kind === "finder_found") {
    playSoftMelody(
      ctx,
      [
        { freq: 523.25, offset: 0.0, duration: 0.16, peak: 0.56 },
        { freq: 659.25, offset: 0.08, duration: 0.18, peak: 0.62 },
        { freq: 783.99, offset: 0.17, duration: 0.30, peak: 0.72 },
      ],
      2200,
      0.22,
      pan
    );
    return;
  }
  if (kind === "radar_warn" || kind === "radar_urgent") {
    try {
      if (ctx.state === "suspended") {
        void ctx.resume().catch(() => {});
      }
      const now = ctx.currentTime + 0.008;
      const master = ctx.createGain();
      // Clearly audible even when iOS/Android getUserMedia puts the speaker in lower-gain VoiceChat mode
      master.gain.setValueAtTime(kind === "radar_urgent" ? 0.52 : 0.36, now);

      let panner: StereoPannerNode | null = null;
      if (pan !== 0 && typeof ctx.createStereoPanner === "function") {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-0.92, Math.min(0.92, pan)), now);
        master.connect(panner);
        panner.connect(ctx.destination);
      } else {
        master.connect(ctx.destination);
      }

      const pulses =
        kind === "radar_urgent"
          ? [
              { freq: 820, offset: 0.0, dur: 0.105, type: "triangle" as OscillatorType },
              { freq: 1120, offset: 0.125, dur: 0.125, type: "triangle" as OscillatorType },
            ]
          : [
              { freq: 620, offset: 0.0, dur: 0.115, type: "triangle" as OscillatorType },
            ];

      for (const p of pulses) {
        const t0 = now + p.offset;
        const t1 = t0 + p.dur;
        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime(1.0, t0 + 0.008);
        env.gain.exponentialRampToValueAtTime(0.0001, t1);
        env.connect(master);

        const osc = ctx.createOscillator();
        osc.type = p.type;
        osc.frequency.setValueAtTime(p.freq, t0);
        osc.connect(env);
        osc.start(t0);
        osc.stop(t1 + 0.018);
      }

      window.setTimeout(() => {
        try {
          master.disconnect();
          panner?.disconnect();
        } catch {
          // Context may already be closed
        }
      }, 380);
    } catch {
      // Ignore WebAudio scheduling issues
    }
    return;
  }
  try {
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);

    if (pan !== 0 && typeof ctx.createStereoPanner === "function") {
      const panner = ctx.createStereoPanner();
      panner.pan.setValueAtTime(Math.max(-0.9, Math.min(0.9, pan)), now);
      gain.connect(panner);
      panner.connect(ctx.destination);
      osc.onended = () => {
        try {
          gain.disconnect();
          panner.disconnect();
        } catch {
          // Context may already be closed
        }
      };
    } else {
      gain.connect(ctx.destination);
    }

    if (kind === "danger") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.setValueAtTime(660, now + 0.09);
      gain.gain.setValueAtTime(0.28, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.start(now);
      osc.stop(now + 0.25);
    } else if (kind === "caution") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(587.33, now);
      osc.frequency.setValueAtTime(493.88, now + 0.08);
      gain.gain.setValueAtTime(0.18, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.19);
      osc.start(now);
      osc.stop(now + 0.20);
    } else if (kind === "finder_warm") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(523.25, now);
      gain.gain.setValueAtTime(0.068, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
      osc.start(now);
      osc.stop(now + 0.15);
    } else if (kind === "finder_hot") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(783.99, now);
      osc.frequency.setValueAtTime(987.77, now + 0.065);
      gain.gain.setValueAtTime(0.08, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      osc.start(now);
      osc.stop(now + 0.19);
    } else if (kind === "dark") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(392, now);
      osc.frequency.setValueAtTime(311.13, now + 0.09);
      gain.gain.setValueAtTime(0.08, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.start(now);
      osc.stop(now + 0.25);
    } else if (kind === "reconnect") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(392, now);
      osc.frequency.setValueAtTime(587.33, now + 0.1);
      gain.gain.setValueAtTime(0.07, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.start(now);
      osc.stop(now + 0.25);
    } else if (kind === "proximity") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(740, now);
      osc.frequency.setValueAtTime(920, now + 0.045);
      gain.gain.setValueAtTime(0.06, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.11);
      osc.start(now);
      osc.stop(now + 0.12);
    } else if (kind === "assistant") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(440, now);
      osc.frequency.setValueAtTime(554.37, now + 0.08);
      gain.gain.setValueAtTime(0.07, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
      osc.start(now);
      osc.stop(now + 0.23);
    } else if (kind === "guide") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(587.33, now);
      osc.frequency.setValueAtTime(880, now + 0.08);
      gain.gain.setValueAtTime(0.08, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
      osc.start(now);
      osc.stop(now + 0.21);
    } else {
      osc.type = "sine";
      osc.frequency.setValueAtTime(440, now);
      gain.gain.setValueAtTime(0.03, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
      osc.start(now);
      osc.stop(now + 0.09);
    }
  } catch {
    // Ignore WebAudio scheduling issues if context is suspended
  }
}
