#!/usr/bin/env python3
"""
3 East Asian contemplative pieces (Japan / China aesthetic) for Racionadicto:
1. fondo-koto-japon-loop.wav (60.0s, 64 BPM, Japanese Yo/Hirajoshi pentatonic koto + drone)
2. fondo-shakuhachi-bambu-loop.wav (60.0s, 60 BPM, breathy bamboo flute + guzheng + temple gong)
3. campana-templo-zen.wav (3.5s, resonant bronze temple bell / gong for transitions & quotes)
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

import generate_v2_library as v2

SR = 48000
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_ASIA = os.path.join(BASE, "raw_asia")


def save_asia(name: str, audio: np.ndarray):
    os.makedirs(RAW_ASIA, exist_ok=True)
    is_loop = "loop" in name
    audio = v2.soft_headroom(audio, knee=0.78, is_loop=is_loop)
    peak = np.max(np.abs(audio))
    if peak > 0.90:
        audio = audio * (0.86 / peak)
    wavfile.write(os.path.join(RAW_ASIA, name), SR, audio.astype(np.float32))


def synth_koto(note: str, dur: float = 2.2, vel: float = 0.6, pan: float = 0.0, bend: bool = False, rng=None) -> np.ndarray:
    """Koto / Guzheng plucked silk-string with optional traditional pitch-bend tail."""
    if rng is None:
        rng = np.random.default_rng(12)
    f0 = v2.midi_to_hz(v2.note_to_midi(note))
    n = int((dur + 0.5) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.004 * SR)
    env = np.ones(n)
    env[:atk] = np.linspace(0, 1, atk)
    # Traditional koto/guzheng pitch bend (subtle downward-upward silk expression)
    if bend:
        pitch_mod = 1.0 + 0.018 * np.exp(-6.0 * t) * np.sin(2 * math.pi * 2.5 * t)
    else:
        pitch_mod = 1.0 + 0.004 * np.exp(-18.0 * t)
    ph = 2.0 * math.pi * np.cumsum(f0 * pitch_mod) / SR
    # Plucked string partials (bright crisp attack, warm wooden body decay)
    sig = (
        1.00 * np.sin(ph) * np.exp(-1.4 * t)
        + 0.55 * np.sin(2.0 * ph + 0.3) * np.exp(-2.6 * t)
        + 0.30 * np.sin(3.0 * ph + 0.6) * np.exp(-4.2 * t)
        + 0.16 * np.sin(4.0 * ph) * np.exp(-6.5 * t)
        + 0.08 * np.sin(5.0 * ph) * np.exp(-9.0 * t)
    )
    # Subtle plectrum transient
    pluck_n = int(0.018 * SR)
    noise = signal.sosfilt(signal.butter(2, [1200.0 / (0.5 * SR), 4800.0 / (0.5 * SR)], btype="bandpass", output="sos"), rng.standard_normal(pluck_n))
    sig[:pluck_n] += noise * np.hanning(pluck_n) * 0.35
    sig *= env * vel * 0.32
    sos = signal.butter(2, 4200.0 / (0.5 * SR), btype="low", output="sos")
    return v2.pan_stereo(signal.sosfilt(sos, sig), pan)


def synth_shakuhachi(note: str, dur: float = 3.0, vel: float = 0.52, pan: float = -0.1, rng=None) -> np.ndarray:
    """Breathy Japanese/Chinese bamboo flute (shakuhachi / xiao) with chiff attack & vibrato."""
    if rng is None:
        rng = np.random.default_rng(34)
    f0 = v2.midi_to_hz(v2.note_to_midi(note))
    n = int((dur + 0.4) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.18 * SR)
    rel = int(0.45 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    env[-rel:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(rel) / rel))

    # Expressive pitch scoop up at onset + slow organic vibrato
    scoop = 1.0 - 0.025 * np.exp(-12.0 * t)
    vib = 1.0 + 0.0055 * np.sin(2.0 * math.pi * 4.5 * t) * np.clip(t / 0.8, 0.0, 1.0)
    ph = 2.0 * math.pi * np.cumsum(f0 * scoop * vib) / SR
    tone = 0.85 * np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph)

    # Breathy bamboo air noise centered near note frequency + airy highs
    breath = signal.sosfilt(
        signal.butter(2, [max(180.0, f0 * 0.7) / (0.5 * SR), min(4500.0, f0 * 4.5) / (0.5 * SR)], btype="bandpass", output="sos"),
        rng.standard_normal(n),
    )
    sig = (tone * 0.78 + breath * 0.55) * env * vel * 0.34
    return v2.pan_stereo(sig, pan)


def synth_temple_bell(note: str = "D3", dur: float = 3.5, vel: float = 0.65) -> np.ndarray:
    """Deep resonant East Asian bronze temple bell / gong."""
    f0 = v2.midi_to_hz(v2.note_to_midi(note))
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.015 * SR)
    env = np.ones(n)
    env[:atk] = np.linspace(0, 1, atk)
    # Bronze bell inharmonic partials with natural acoustic beating in Mid + gentle positive-phase Side shimmer
    partials = [
        (0.50, 0.45, 0.48, 0.6),
        (1.00, 1.00, 0.65, 1.1),
        (1.48, 0.48, 1.10, 1.5),
        (2.02, 0.36, 1.60, 0.9),
        (2.85, 0.20, 2.50, 1.8),
        (3.90, 0.10, 4.00, 2.2),
    ]
    mid = np.zeros(n)
    side = np.zeros(n)
    for idx, (ratio, amp, dec, beat_hz) in enumerate(partials):
        f = f0 * ratio
        decay_env = np.exp(-dec * t)
        # Natural amplitude beating inside the bell body (phase-coherent in mono & stereo)
        base = np.sin(2 * math.pi * f * t)
        beat_tone = np.sin(2 * math.pi * (f + beat_hz) * t + 0.25)
        mid += amp * (0.78 * base + 0.22 * beat_tone) * decay_env
        # Gentle stereo shimmer only on upper partials (ratio >= 1.48) so low end stays rock-solid in phase
        if ratio >= 1.48:
            sign = 1.0 if idx % 2 == 0 else -1.0
            side += sign * amp * 0.24 * beat_tone * decay_env
    st = np.column_stack([mid + side, mid - side]) * env[:, None] * vel * 0.34
    fo = int(0.8 * SR)
    st[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    return st


def build_asia_racionadicto():
    rng = np.random.default_rng(2026)

    # 1. fondo-koto-japon-loop.wav (60.0s, 64 BPM, 16 bars, D Hirajoshi/Yo pentatonic)
    print("Building fondo-koto-japon-loop.wav...")
    bpm = 64.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar  # 60.000s exact!
    buf = np.zeros((int(round(dur * SR)), 2))
    # Yo pentatonic in D: D, E, G, A, B
    phrases = [
        [("D4", 0.0, False), ("A4", 0.5, False), ("B4", 1.5, True), ("A4", 2.5, False), ("G4", 3.0, False)],
        [("E4", 0.0, False), ("G4", 1.0, True), ("A4", 2.0, False), ("D5", 3.0, True)],
        [("B4", 0.0, True), ("A4", 1.0, False), ("G4", 1.5, False), ("E4", 2.5, False), ("D4", 3.0, True)],
        [("A4", 0.0, False), ("E4", 1.0, False), ("D4", 2.0, True)],
    ]
    for b in range(16):
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(["D3", "A3"], bar * 1.18, 0.22, 0.8, 0.8), tb, True)
        for nm, off, bnd in phrases[b % 4]:
            v2.add_stereo(buf, synth_koto(nm, 2.2, 0.55, 0.16 if off % 1 == 0 else -0.16, bend=bnd, rng=rng), tb + off * beat, True)
        if b % 4 == 0:
            v2.add_stereo(buf, synth_temple_bell("D3", 4.5, 0.35), tb, True)
    save_asia("fondo-koto-japon-loop.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.32, 1.5, 3000.0)[len(buf):])

    # 2. fondo-shakuhachi-bambu-loop.wav (60.0s, 60 BPM, 15 bars, bamboo flute + guzheng)
    print("Building fondo-shakuhachi-bambu-loop.wav...")
    dur2 = 60.0
    buf = np.zeros((int(dur2 * SR), 2))
    flute_lines = [
        ("D4", 0.3, 3.2),
        ("A4", 4.2, 3.4),
        ("G4", 8.5, 2.8),
        ("E4", 12.2, 3.5),
    ]
    for cyc in range(3):
        t0 = cyc * 20.0
        for nm, off, d in flute_lines:
            v2.add_stereo(buf, synth_shakuhachi(nm, d, 0.50, -0.12, rng), t0 + off, True)
        for b_i in range(5):
            tb = t0 + b_i * 4.0
            v2.add_stereo(buf, v2.synth_bowed_strings(["D3", "A3", "E4"], 4.8, 0.20, 1.0, 1.0), tb, True)
            for idx, kn in enumerate(["D4", "E4", "A4", "B4"]):
                v2.add_stereo(buf, synth_koto(kn, 1.8, 0.38, 0.22, bend=(idx == 2), rng=rng), tb + idx * 0.95, True)
        v2.add_stereo(buf, synth_temple_bell("D3", 5.0, 0.38), t0, True)
    save_asia("fondo-shakuhachi-bambu-loop.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.34, 1.6, 2800.0)[len(buf):])

    # 3. campana-templo-zen.wav (3.5s)
    print("Building campana-templo-zen.wav...")
    buf = np.zeros((int(3.5 * SR), 2))
    v2.add_stereo(buf, synth_temple_bell("D3", 3.4, 0.72), 0.04)
    v2.add_stereo(buf, synth_koto("A4", 1.8, 0.32, 0.20, bend=True, rng=rng), 0.12)
    save_asia("campana-templo-zen.wav", v2.apply_reverb(buf, 0.30, 1.4, 2800.0))


if __name__ == "__main__":
    build_asia_racionadicto()
    print("All East Asian Racionadicto sounds generated.")
