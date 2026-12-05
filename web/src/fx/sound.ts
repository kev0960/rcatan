// Tiny synthesized sound effects (WebAudio, no asset files). Every effect is
// well under a second. Browsers only start audio after a user gesture, so the
// context is created lazily and resumed on the first pointer press.

const MUTE_KEY = "rcatan.muted";

let ctx: AudioContext | null = null;
let master: GainNode | null = null;
let muted = localStorage.getItem(MUTE_KEY) === "1";

function audio(): { ac: AudioContext; out: GainNode } | null {
  if (muted) return null;
  if (!ctx) {
    try {
      ctx = new AudioContext();
    } catch {
      return null;
    }
    master = ctx.createGain();
    master.gain.value = 0.5;
    master.connect(ctx.destination);
  }
  if (ctx.state === "suspended") void ctx.resume();
  if (ctx.state !== "running") return null;
  return { ac: ctx, out: master! };
}

window.addEventListener(
  "pointerdown",
  () => {
    if (!muted && ctx === null) audio();
    else if (ctx?.state === "suspended") void ctx.resume();
  },
  { capture: true },
);

export function isMuted(): boolean {
  return muted;
}

export function setMuted(m: boolean): void {
  muted = m;
  localStorage.setItem(MUTE_KEY, m ? "1" : "0");
  if (!m) audio();
}

interface ToneOpts {
  freq: number;
  freqEnd?: number;
  at?: number; // seconds from now
  dur: number;
  type?: OscillatorType;
  gain?: number;
}

function tone({ freq, freqEnd, at = 0, dur, type = "sine", gain = 0.3 }: ToneOpts) {
  const a = audio();
  if (!a) return;
  const t0 = a.ac.currentTime + at;
  const osc = a.ac.createOscillator();
  const g = a.ac.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t0);
  if (freqEnd !== undefined) {
    osc.frequency.exponentialRampToValueAtTime(freqEnd, t0 + dur);
  }
  g.gain.setValueAtTime(0.0001, t0);
  g.gain.exponentialRampToValueAtTime(gain, t0 + 0.008);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  osc.connect(g).connect(a.out);
  osc.start(t0);
  osc.stop(t0 + dur + 0.02);
}

let noiseBuf: AudioBuffer | null = null;

interface NoiseOpts {
  at?: number;
  dur: number;
  freq: number; // band-pass center
  freqEnd?: number;
  q?: number;
  gain?: number;
}

function noise({ at = 0, dur, freq, freqEnd, q = 1, gain = 0.3 }: NoiseOpts) {
  const a = audio();
  if (!a) return;
  if (!noiseBuf) {
    noiseBuf = a.ac.createBuffer(1, a.ac.sampleRate, a.ac.sampleRate);
    const d = noiseBuf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  }
  const t0 = a.ac.currentTime + at;
  const src = a.ac.createBufferSource();
  src.buffer = noiseBuf;
  const bp = a.ac.createBiquadFilter();
  bp.type = "bandpass";
  bp.Q.value = q;
  bp.frequency.setValueAtTime(freq, t0);
  if (freqEnd !== undefined) {
    bp.frequency.exponentialRampToValueAtTime(freqEnd, t0 + dur);
  }
  const g = a.ac.createGain();
  g.gain.setValueAtTime(0.0001, t0);
  g.gain.exponentialRampToValueAtTime(gain, t0 + 0.005);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  src.connect(bp).connect(g).connect(a.out);
  src.start(t0, Math.random() * 0.5);
  src.stop(t0 + dur + 0.02);
}

export const sfx = {
  /** Wooden plank laid down: two dull knocks. */
  road() {
    noise({ dur: 0.09, freq: 700, q: 2, gain: 0.5 });
    tone({ freq: 190, freqEnd: 120, dur: 0.12, type: "triangle", gain: 0.35 });
    noise({ at: 0.1, dur: 0.07, freq: 900, q: 2, gain: 0.35 });
    tone({ at: 0.1, freq: 230, freqEnd: 150, dur: 0.1, type: "triangle", gain: 0.25 });
  },
  /** Hammer taps plus a small bell. */
  settlement() {
    for (let i = 0; i < 3; i++) {
      noise({ at: i * 0.08, dur: 0.05, freq: 2200, q: 3, gain: 0.3 });
      tone({ at: i * 0.08, freq: 320, freqEnd: 200, dur: 0.06, type: "square", gain: 0.08 });
    }
    tone({ at: 0.26, freq: 880, dur: 0.35, gain: 0.18 });
    tone({ at: 0.26, freq: 1320, dur: 0.3, gain: 0.08 });
  },
  /** Rising major arpeggio. */
  city() {
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => {
      tone({ at: i * 0.09, freq: f, dur: 0.35, type: "triangle", gain: 0.2 });
    });
    noise({ dur: 0.12, freq: 400, q: 1, gain: 0.25 });
  },
  /** Dice clattering on a table. */
  dice() {
    let t = 0;
    for (let i = 0; i < 9; i++) {
      t += 0.025 + Math.random() * 0.06;
      noise({
        at: t,
        dur: 0.03,
        freq: 2500 + Math.random() * 2500,
        q: 4,
        gain: 0.25 + Math.random() * 0.2,
      });
    }
  },
  /** Dice landing. */
  diceLand() {
    noise({ dur: 0.05, freq: 1800, q: 3, gain: 0.4 });
    noise({ at: 0.06, dur: 0.04, freq: 2400, q: 3, gain: 0.25 });
  },
  /** A card sliding across felt. */
  card() {
    noise({ dur: 0.12, freq: 3000, freqEnd: 6000, q: 0.8, gain: 0.12 });
  },
  /** Heavy low thud. */
  robber() {
    tone({ freq: 110, freqEnd: 45, dur: 0.4, type: "sine", gain: 0.5 });
    noise({ dur: 0.15, freq: 250, q: 1, gain: 0.4 });
    tone({ at: 0.05, freq: 233, freqEnd: 220, dur: 0.3, type: "sawtooth", gain: 0.05 });
  },
  /** Dev card played: a magical shimmer. */
  devCard() {
    [1046.5, 1318.5, 1568, 2093].forEach((f, i) => {
      tone({ at: i * 0.05, freq: f, dur: 0.25, gain: 0.08 });
    });
  },
  /** Soft two-note chime when a turn starts. */
  turn(mine: boolean) {
    if (mine) {
      tone({ freq: 659.25, dur: 0.25, gain: 0.2 });
      tone({ at: 0.12, freq: 987.77, dur: 0.4, gain: 0.2 });
    } else {
      tone({ freq: 523.25, dur: 0.18, gain: 0.08 });
    }
  },
  /** Fanfare for awards and wins. */
  fanfare() {
    [523.25, 659.25, 783.99, 1046.5, 783.99, 1046.5].forEach((f, i) => {
      tone({ at: i * 0.1, freq: f, dur: 0.3, type: "triangle", gain: 0.18 });
    });
  },
};
