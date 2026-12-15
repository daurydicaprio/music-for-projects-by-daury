#!/usr/bin/env python3
"""
Generates:
1. 4 numbered tests matching musica.m4a style (Pruebas_MusicaRef)
2. Techdicto (technology podcast & live)
3. Racionalitico (politics & analysis podcast & live)
4. Racionadicto (wisdom, philosophy & reflection podcast & live)
All rendered at 48 kHz stereo float, ready for 24-bit mastering.
"""

import os
import math
import subprocess
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_PACKS = os.path.join(BASE, "raw_packs")


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def note_to_midi(name: str) -> int:
    roots = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    n = roots[name[0]]
    idx = 1
    if len(name) > 1 and name[1] in ("#", "b"):
        n += 1 if name[1] == "#" else -1
        idx = 2
    octv = int(name[idx:])
    return 12 * (octv + 1) + n


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    angle = (pan + 1.0) * 0.25 * math.pi
    return np.column_stack([mono * math.cos(angle), mono * math.sin(angle)])


def add_stereo(buf: np.ndarray, audio: np.ndarray, start_s: float, loop_wrap: bool = False):
    total = len(buf)
    idx = int(round(start_s * SR))
    n = len(audio)
    if not loop_wrap:
        if idx >= total:
            return
        if idx < 0:
            audio = audio[-idx:]
            n = len(audio)
            idx = 0
        end = min(total, idx + n)
        buf[idx:end] += audio[: end - idx]
    else:
        idx = idx % total
        first = min(n, total - idx)
        buf[idx : idx + first] += audio[:first]
        rem = n - first
        pos = first
        while rem > 0:
            chunk = min(rem, total)
            buf[:chunk] += audio[pos : pos + chunk]
            pos += chunk
            rem -= chunk


def apply_reverb(stereo: np.ndarray, wet: float = 0.20, ir_dur: float = 1.1, lpf_hz: float = 3200.0) -> np.ndarray:
    n = len(stereo)
    ir_len = int(ir_dur * SR)
    t = np.arange(ir_len, dtype=np.float64) / SR
    decay = np.exp(-4.5 * t / ir_dur)
    rng = np.random.default_rng(301)
    mid_n = rng.standard_normal(ir_len) * decay
    side_n = rng.standard_normal(ir_len) * decay * 0.42
    ir = np.column_stack([mid_n + side_n, mid_n - side_n])
    ir[: int(0.012 * SR), :] = 0.0
    sos_bp = signal.butter(2, [180.0 / (0.5 * SR), min(lpf_hz, 0.45 * SR) / (0.5 * SR)], btype="bandpass", output="sos")
    for ch in range(2):
        ir[:, ch] = signal.sosfilt(sos_bp, ir[:, ch])
        ir[:, ch] /= np.sqrt(np.sum(ir[:, ch] ** 2)) + 1e-12
        ir[:, ch] *= 0.46

    rev_l = signal.oaconvolve(stereo[:, 0], ir[:, 0], mode="full")[:n]
    rev_r = signal.oaconvolve(stereo[:, 1], ir[:, 1], mode="full")[:n]
    out = stereo.copy()
    out[:, 0] = (1.0 - wet * 0.30) * stereo[:, 0] + wet * rev_l
    out[:, 1] = (1.0 - wet * 0.30) * stereo[:, 1] + wet * rev_r
    return out


def save_raw(folder: str, name: str, audio: np.ndarray):
    os.makedirs(os.path.join(RAW_PACKS, folder), exist_ok=True)
    x = audio.copy()
    x -= np.mean(x, axis=0, keepdims=True)
    sos_hp = signal.butter(2, 30.0 / (0.5 * SR), btype="high", output="sos")
    if len(x) > SR:
        pad = int(0.5 * SR)
        wrapped = np.vstack([x[-pad:], x])
        x[:, 0] = signal.sosfilt(sos_hp, wrapped[:, 0])[pad:]
        x[:, 1] = signal.sosfilt(sos_hp, wrapped[:, 1])[pad:]
    else:
        x[:, 0] = signal.sosfilt(sos_hp, x[:, 0])
        x[:, 1] = signal.sosfilt(sos_hp, x[:, 1])
    peak = np.max(np.abs(x))
    if peak > 0.88:
        x = x * (0.86 / peak)
    # Transparent soft-knee headroom above 0.74 so loudnorm never hits dynamic limiter
    abs_x = np.abs(x)
    over = abs_x > 0.74
    if np.any(over):
        excess = (abs_x[over] - 0.74) / 0.26
        x[over] = np.sign(x[over]) * (0.74 + 0.26 * np.tanh(excess))
    wavfile.write(os.path.join(RAW_PACKS, folder, name), SR, x.astype(np.float32))


# --- Shared Instruments ---
def synth_rhodes(note: str, dur: float, vel: float = 0.6, bright: float = 1.0) -> np.ndarray:
    m = note_to_midi(note)
    f0 = midi_to_hz(m)
    n = int((dur + 0.4) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.005 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    rs = int(dur * SR)
    if n > rs:
        env[rs:] *= np.exp(-np.linspace(0, 7.0, n - rs))
    sig = (
        np.sin(2 * math.pi * f0 * t) * np.exp(-1.0 * t)
        + 0.30 * np.sin(2 * math.pi * 2 * f0 * t) * np.exp(-1.8 * t)
        + 0.20 * bright * vel * np.sin(2 * math.pi * 7 * f0 * t) * np.exp(-15.0 * t)
    ) * env * vel * 0.28
    sos = signal.butter(2, min(5500.0, 3400.0 * bright) / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), float(np.clip((m - 62) / 28.0, -0.3, 0.3)))


def synth_organ(note: str, dur: float, vel: float = 0.55) -> np.ndarray:
    m = note_to_midi(note)
    f0 = midi_to_hz(m)
    n = int((dur + 0.12) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.006 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    rs = int(dur * SR)
    if n > rs:
        env[rs:] *= np.exp(-np.linspace(0, 9.0, n - rs))
    # Hammond drawbar-style harmonics + gentle rotary chorus
    vib = 1.0 + 0.0018 * np.sin(2 * math.pi * 5.8 * t)
    sig = (
        0.70 * np.sin(2 * math.pi * f0 * vib * t)
        + 0.45 * np.sin(2 * math.pi * 2 * f0 * vib * t)
        + 0.35 * np.sin(2 * math.pi * 3 * f0 * vib * t)
        + 0.20 * np.sin(2 * math.pi * 4 * f0 * vib * t)
        + 0.12 * np.sin(2 * math.pi * 6 * f0 * vib * t)
    ) * env * vel * 0.22
    sos = signal.butter(2, 4200.0 / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), float(np.clip((m - 62) / 26.0, -0.3, 0.3)))


def synth_felt_piano(note: str, dur: float, vel: float = 0.6, bright: float = 1.0) -> np.ndarray:
    m = note_to_midi(note)
    f0 = midi_to_hz(m)
    n = int((dur + 0.9) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.014 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    rs = int(dur * SR)
    if n > rs:
        env[rs:] *= np.exp(-np.linspace(0, 6.5, n - rs))
    sig = np.zeros(n)
    for k in range(1, 8):
        fk = k * f0 * math.sqrt(1.0 + 0.00014 * k * k)
        amp = (1.0 / (k ** 2.15)) * (0.45 + 0.55 * vel) * (bright if k > 3 else 1.0)
        sig += amp * np.sin(2 * math.pi * fk * t + 0.2 * k) * np.exp(-(0.45 + 0.35 * (k - 1)) * t)
    sig *= env * 0.28 * vel
    sos = signal.butter(2, min(4500.0, 2200.0 * bright) / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), float(np.clip((m - 62) / 30.0, -0.32, 0.32)))


def synth_pluck(note: str, dur: float, vel: float = 0.55, pan: float = 0.15, cutoff: float = 3600.0, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(1)
    m = note_to_midi(note)
    f0 = midi_to_hz(m)
    n = int((dur + 0.5) * SR)
    df = SR / f0
    N = int(math.floor(df))
    frac = df - N
    exc = rng.standard_normal(N + 8)
    sos_e = signal.butter(2, min(3200.0, f0 * 6.0) / (0.5 * SR), btype="low", output="sos")
    exc = signal.sosfilt(sos_e, exc)[:N] * np.hanning(N)
    x = np.zeros(n)
    x[:N] = exc * vel * 0.55
    rho = 0.996 - 0.001 * max(0.0, (m - 55) / 20.0)
    a = np.zeros(N + 3)
    a[0] = 1.0
    a[N] = -rho * 0.52 * (1.0 - frac)
    a[N + 1] = -rho * (0.52 * frac + 0.48 * (1.0 - frac))
    a[N + 2] = -rho * 0.48 * frac
    ring = signal.lfilter([1.0], a, x)
    rs = int(dur * SR)
    if n > rs:
        ring[rs:] *= np.exp(-np.linspace(0, 6.0, n - rs))
    sos_lp = signal.butter(2, cutoff / (0.5 * SR), btype="low", output="sos")
    out = signal.sosfilt(sos_lp, ring)
    out -= np.mean(out)
    return pan_stereo(out * 0.68, pan)


def synth_tech_pluck(note: str, dur: float, vel: float = 0.55, pan: float = 0.0) -> np.ndarray:
    """Clean, crisp digital-warm synth pluck for Techdicto."""
    f0 = midi_to_hz(note_to_midi(note))
    n = int((dur + 0.35) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.004 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    # Sawtooth-like warm harmonic stack with decaying filter envelope
    sig = np.zeros(n)
    for k in range(1, 7):
        sig += (1.0 / (k ** 1.3)) * np.sin(2 * math.pi * k * f0 * t) * np.exp(-(1.8 + 2.8 * k) * t)
    sig *= env * vel * 0.25
    sos = signal.butter(2, 4200.0 / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), pan)


def synth_pad(notes: list[str], dur: float, vel: float = 0.3, fi: float = 0.7, fo: float = 0.8, cutoff: float = 1100.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    L = np.zeros(n)
    R = np.zeros(n)
    for idx, nm in enumerate(notes):
        f0 = midi_to_hz(note_to_midi(nm))
        for d_idx, (det, p) in enumerate(zip([-0.0022, 0.0, 0.0023], [-0.45, 0.0, 0.45])):
            f = f0 * (1.0 + det)
            ph = 0.6 * idx + 1.1 * d_idx
            tri = (2.0 / math.pi) * np.arcsin(np.sin(2 * math.pi * f * t + ph))
            sin = np.sin(2 * math.pi * f * t + ph)
            lfo = 0.88 + 0.12 * np.sin(2 * math.pi * (0.15 + 0.02 * idx) * t + ph)
            v = (0.65 * sin + 0.35 * tri) * lfo
            ang = (p + 1.0) * 0.25 * math.pi
            L += v * math.cos(ang)
            R += v * math.sin(ang)
    norm = 1.0 / (max(1, len(notes)) * 2.2)
    st = np.column_stack([L * norm, R * norm]) * vel
    env = np.ones(n)
    fi_n = min(n // 2, int(fi * SR))
    fo_n = min(n // 2, int(fo * SR))
    if fi_n > 0:
        env[:fi_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(fi_n) / fi_n))
    if fo_n > 0:
        env[-fo_n:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n))
    st *= env[:, None]
    sos = signal.butter(3, cutoff / (0.5 * SR), btype="low", output="sos")
    st[:, 0] = signal.sosfilt(sos, st[:, 0])
    st[:, 1] = signal.sosfilt(sos, st[:, 1])
    return st


def synth_bass(note: str, dur: float, vel: float = 0.7, cutoff: float = 700.0) -> np.ndarray:
    f0 = midi_to_hz(note_to_midi(note))
    n = int((dur + 0.08) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.006 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    rs = int(dur * SR)
    if n > rs:
        env[rs:] *= np.exp(-np.linspace(0, 6.5, n - rs))
    sig = (
        np.sin(2 * math.pi * f0 * t) * np.exp(-1.1 * t)
        + 0.55 * np.sin(2 * math.pi * 2 * f0 * t) * np.exp(-2.2 * t)
        + 0.20 * np.sin(2 * math.pi * 3 * f0 * t) * np.exp(-3.8 * t)
    ) * env * vel * 0.42
    sos = signal.butter(2, cutoff / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), 0.0)


def synth_kick(vel: float = 0.85, punch: float = 1.0) -> np.ndarray:
    n = int(0.26 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = 48.0 + 95.0 * punch * np.exp(-42.0 * t)
    phase = 2 * math.pi * (np.cumsum(freq) - freq[0]) / SR
    sig = np.sin(phase) * np.exp(-11.5 * t)
    sig += np.sin(2 * math.pi * 1700.0 * t) * np.exp(-100.0 * t) * 0.11 * punch
    env = np.ones(n)
    atk = int(0.002 * SR)
    env[:atk] = np.linspace(0.0, 1.0, atk)
    fo = int(0.025 * SR)
    env[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo))
    return pan_stereo(sig * env * vel * 0.60, 0.0)


def synth_snare(vel: float = 0.65, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(1)
    n = int(0.18 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.sin(2 * math.pi * 205.0 * t) * np.exp(-26.0 * t) * 0.45
    sos = signal.butter(2, [1000.0 / (0.5 * SR), 5600.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sn = signal.sosfilt(sos, rng.standard_normal(n)) * np.exp(-20.0 * t)
    env = np.ones(n)
    atk = int(0.0018 * SR)
    env[:atk] = np.linspace(0.0, 1.0, atk)
    fo = int(0.015 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    return pan_stereo((tone + 0.9 * sn) * env * vel * 0.42, -0.04)


def synth_hat(vel: float = 0.35, open_h: bool = False, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(2)
    n = int((0.20 if open_h else 0.06) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sos = signal.butter(2, [5200.0 / (0.5 * SR), 12200.0 / (0.5 * SR)], btype="bandpass", output="sos")
    hh = signal.sosfilt(sos, rng.standard_normal(n))
    env = np.exp(-(15.0 if open_h else 60.0) * t)
    atk = int(0.002 * SR)
    env[:atk] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    fo = int(0.005 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    return pan_stereo(hh * env * vel * 0.24, 0.24)


def synth_chime(note: str, dur: float = 1.2, vel: float = 0.6, pan: float = 0.0) -> np.ndarray:
    f0 = midi_to_hz(note_to_midi(note))
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.005 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    sig = (
        np.sin(2 * math.pi * f0 * t) * np.exp(-2.0 * t)
        + 0.30 * np.sin(2 * math.pi * 2 * f0 * t) * np.exp(-4.0 * t)
        + 0.10 * np.sin(2 * math.pi * 3 * f0 * t) * np.exp(-7.5 * t)
    ) * env * vel * 0.34
    sos = signal.butter(2, 3800.0 / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), pan)


# ==============================================================================
# 1. PRUEBAS NUMERADAS PARA MATCHEAR musica.m4a
# ==============================================================================
def build_pruebas():
    print("Building Pruebas_MusicaRef (01-04)...")
    bpm = 107.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 8.0 * bar  # ~17.944 s (8-bar loop)
    chords = [
        (["F#3", "A3", "C#4", "E4"], "F#1"),
        (["G#3", "B3", "E4", "F#4"], "B1"),
        (["E3", "G#3", "B3", "D#4"], "E1"),
        (["C#3", "E3", "G#3", "B3"], "C#2"),
    ]

    # Prueba 01: Organ Funk Stabs + Slap-style Bass + Tight Groove
    buf = np.zeros((int(round(dur * SR)), 2))
    rng = np.random.default_rng(11)
    for b in range(8):
        ch, rt = chords[b % 4]
        tb = b * bar
        for off in [0.5, 1.5, 2.5, 3.5]:
            for n in ch:
                add_stereo(buf, synth_organ(n, 0.35 * beat, 0.52), tb + off * beat, True)
        for off, d, v in [(0.0, 0.45, 0.8), (0.75, 0.35, 0.7), (1.5, 0.4, 0.75), (2.25, 0.35, 0.7), (3.0, 0.45, 0.8)]:
            add_stereo(buf, synth_bass(rt, d * beat, v, 950.0), tb + off * beat, True)
        for k in [0.0, 1.5, 2.0, 3.5]:
            add_stereo(buf, synth_kick(0.85, 1.15), tb + k * beat, True)
        for s in [1.0, 3.0]:
            add_stereo(buf, synth_snare(0.75, rng), tb + s * beat, True)
        for st in range(16):
            add_stereo(buf, synth_hat(0.42 if st % 2 == 0 else 0.25, False, rng), tb + st * 0.25 * beat, True)
    save_raw("Pruebas_MusicaRef", "prueba_01_organ_funk.wav", apply_reverb(np.vstack([buf, buf]), 0.14, 0.8)[len(buf):])

    # Prueba 02: Funky Clean Guitar Strums + Warm Rhodes + Bouncy Bass
    buf = np.zeros((int(round(dur * SR)), 2))
    rng = np.random.default_rng(22)
    for b in range(8):
        ch, rt = chords[b % 4]
        tb = b * bar
        for off in [0.0, 0.75, 1.5, 2.25, 3.0, 3.5]:
            for idx, n in enumerate(ch):
                add_stereo(buf, synth_pluck(n, 0.32 * beat, 0.52, 0.25, 4200.0, rng), tb + off * beat + idx * 0.007, True)
        for idx, n in enumerate(ch):
            add_stereo(buf, synth_rhodes(n, 1.6 * beat, 0.48, 1.1), tb + idx * 0.01, True)
        for off, d, v in [(0.0, 0.5, 0.82), (1.0, 0.4, 0.65), (1.5, 0.45, 0.78), (2.5, 0.4, 0.70), (3.25, 0.45, 0.75)]:
            add_stereo(buf, synth_bass(rt, d * beat, v, 800.0), tb + off * beat, True)
        for k in [0.0, 2.5]:
            add_stereo(buf, synth_kick(0.88, 1.0), tb + k * beat, True)
        for s in [1.0, 3.0]:
            add_stereo(buf, synth_snare(0.70, rng), tb + s * beat, True)
        for st in range(8):
            add_stereo(buf, synth_hat(0.40 if st % 2 == 0 else 0.28, False, rng), tb + st * 0.5 * beat, True)
    save_raw("Pruebas_MusicaRef", "prueba_02_guitar_funk_groove.wav", apply_reverb(np.vstack([buf, buf]), 0.16, 0.85)[len(buf):])

    # Prueba 03: Percussive Mallet/Marimba Pop Hook + Electric Piano + Upbeat Drums
    buf = np.zeros((int(round(dur * SR)), 2))
    rng = np.random.default_rng(33)
    riff = [("E5", 0.0), ("C#5", 0.5), ("B4", 1.0), ("A4", 1.75), ("B4", 2.5), ("C#5", 3.25)]
    for b in range(8):
        ch, rt = chords[b % 4]
        tb = b * bar
        for n in ch:
            add_stereo(buf, synth_rhodes(n, 1.8 * beat, 0.45, 1.0), tb, True)
        for rn, off in riff:
            add_stereo(buf, synth_chime(rn, 0.45, 0.52, -0.15), tb + off * beat, True)
        for off in [0.0, 1.5, 2.5, 3.0]:
            add_stereo(buf, synth_bass(rt, 0.5 * beat, 0.75, 750.0), tb + off * beat, True)
        for k in [0.0, 1.0, 2.0, 3.0]:
            add_stereo(buf, synth_kick(0.80, 0.95), tb + k * beat, True)
        for s in [1.0, 3.0]:
            add_stereo(buf, synth_snare(0.65, rng), tb + s * beat, True)
        for st in range(16):
            add_stereo(buf, synth_hat(0.36 if st % 2 == 0 else 0.20, False, rng), tb + st * 0.25 * beat, True)
    save_raw("Pruebas_MusicaRef", "prueba_03_mallet_pop_groove.wav", apply_reverb(np.vstack([buf, buf]), 0.18, 0.9)[len(buf):])

    # Prueba 04: Direct EQ/Stereo Restoration of an 18s excerpt from musica.m4a
    os.makedirs(os.path.join(RAW_PACKS, "Pruebas_MusicaRef"), exist_ok=True)
    ref_in = os.path.join(BASE, "musica_ref.wav")
    ref_out = os.path.join(RAW_PACKS, "Pruebas_MusicaRef", "prueba_04_musica_restaurada.wav")
    if os.path.exists(ref_in):
        subprocess.run([
            "ffmpeg", "-y", "-ss", "4.0", "-t", "18.0", "-i", ref_in,
            "-af", "highpass=f=45,equalizer=f=110:t=q:w=1.2:g=7,equalizer=f=2400:t=q:w=1.5:g=-4,equalizer=f=6500:t=q:w=1.2:g=4,stereotools=mlev=0.9:slev=1.1,aecho=0.8:0.88:22:0.18,afade=t=in:st=0:d=0.4,afade=t=out:st=17.4:d=0.6",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", ref_out,
        ], check=True, capture_output=True)


# ==============================================================================
# 2. TECHDICTO (Tecnología - 112 BPM - Am / C)
# ==============================================================================
def build_techdicto():
    print("Building Techdicto pack...")
    bpm = 112.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    rng = np.random.default_rng(404)

    # TD_00_logo (4.5 s): Sub pulse + ascending digital-warm arpeggio + clean resolve
    buf = np.zeros((int(4.5 * SR), 2))
    add_stereo(buf, synth_kick(0.82, 1.1), 0.08)
    add_stereo(buf, synth_bass("A1", 0.35, 0.70, 500.0), 0.08)
    add_stereo(buf, synth_pad(["A3", "E4", "G4", "B4"], 3.6, 0.32, 0.35, 1.8, 1600.0), 0.25)
    for idx, n in enumerate(["A4", "C5", "E5", "G5", "A5"]):
        add_stereo(buf, synth_tech_pluck(n, 0.45, 0.58, pan=-0.2 + 0.1 * idx), 0.30 + idx * 0.14)
    add_stereo(buf, synth_chime("A5", 1.8, 0.45, 0.15), 0.86)
    out = apply_reverb(buf, 0.24, 1.1, 3800.0)
    fo = int(1.0 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Techdicto", "TD_00_logo.wav", out)

    # TD_01_fondo_pulso (60.0 s loop = 28 bars at 112 BPM = 60.000s exact!)
    dur_loop = 28.0 * bar  # 60.000 s exact!
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    prog = [("Am9", ["A3", "C4", "E4", "G4"], "A1"), ("Fmaj7", ["F3", "A3", "C4", "E4"], "F1"),
            ("Cmaj7", ["C3", "E3", "G3", "B3"], "C2"), ("G6", ["G3", "B3", "D4", "E4"], "G1")]
    for b in range(28):
        _, ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.08, 0.22, 0.4, 0.45, 950.0), tb, True)
        for st in range(8):
            add_stereo(buf, synth_tech_pluck(ch[st % 4], 0.35 * beat, 0.32 if st % 2 == 0 else 0.22, 0.18), tb + st * 0.5 * beat, True)
        for k in [0.0, 2.0]:
            add_stereo(buf, synth_kick(0.45, 0.65), tb + k * beat, True)
            add_stereo(buf, synth_bass(rt, 1.2 * beat, 0.45, 420.0), tb + k * beat, True)
    save_raw("Techdicto", "TD_01_fondo_pulso.wav", apply_reverb(np.vstack([buf, buf]), 0.20, 1.0, 3200.0)[len(buf):])

    # TD_02_fondo_profundo (60.0 s loop, no drums, calm analytical pad + sparse bass)
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    for b in range(28):
        _, ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.15, 0.28, 0.5, 0.5, 800.0), tb, True)
        if b % 2 == 0:
            add_stereo(buf, synth_bass(rt, 2.5 * beat, 0.40, 380.0), tb, True)
            add_stereo(buf, synth_tech_pluck(ch[2], 1.2 * beat, 0.26, -0.20), tb + 2.0 * beat, True)
    save_raw("Techdicto", "TD_02_fondo_profundo.wav", apply_reverb(np.vstack([buf, buf]), 0.25, 1.2, 3000.0)[len(buf):])

    # TD_03_transicion_swipe (2.5 s)
    buf = np.zeros((int(2.5 * SR), 2))
    add_stereo(buf, synth_pad(["A3", "E4", "G4"], 2.0, 0.28, 0.3, 1.1, 1400.0), 0.1)
    for idx, n in enumerate(["E4", "G4", "A4", "C5"]):
        add_stereo(buf, synth_tech_pluck(n, 0.4, 0.55, -0.25 + 0.16 * idx), 0.05 + idx * 0.11)
    out = apply_reverb(buf, 0.22, 0.9, 3600.0)
    fo = int(0.5 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Techdicto", "TD_03_transicion_swipe.wav", out)

    # TD_04_pleca_dato (1.2 s)
    buf = np.zeros((int(1.2 * SR), 2))
    add_stereo(buf, synth_tech_pluck("E5", 0.35, 0.55, -0.1), 0.02)
    add_stereo(buf, synth_chime("A5", 0.90, 0.52, 0.1), 0.11)
    out = apply_reverb(buf, 0.18, 0.7, 3600.0)
    fo = int(0.25 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Techdicto", "TD_04_pleca_dato.wav", out)


# ==============================================================================
# 3. RACIONALÍTICO (Política y Análisis - 92 BPM - Dm / F)
# ==============================================================================
def build_racionalitico():
    print("Building Racionalitico pack...")
    bpm = 92.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    rng = np.random.default_rng(505)

    # RAC_00_logo (5.0 s): Serious journalistic pulse + low piano/pad + firm resolution
    buf = np.zeros((int(5.0 * SR), 2))
    add_stereo(buf, synth_kick(0.75, 0.8), 0.10)
    add_stereo(buf, synth_felt_piano("D2", 2.5, 0.72, 0.85), 0.10)
    add_stereo(buf, synth_felt_piano("A2", 2.5, 0.60, 0.85), 0.10)
    add_stereo(buf, synth_pad(["D3", "F3", "A3", "C4"], 4.2, 0.34, 0.4, 2.0, 1100.0), 0.20)
    for n, off in [("D4", 0.45), ("E4", 0.78), ("F4", 1.12), ("A4", 1.55)]:
        add_stereo(buf, synth_felt_piano(n, 1.5, 0.62, 0.95), off)
    out = apply_reverb(buf, 0.26, 1.2, 2800.0)
    fo = int(1.2 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionalitico", "RAC_00_logo.wav", out)

    # RAC_01_fondo_analisis (60.0 s loop = 23 bars at 92 BPM exact!)
    dur_loop = 23.0 * bar  # 60.000 s exact!
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    prog = [(["D3", "F3", "A3", "C4"], "D2"), (["Bb2", "D3", "F3", "A3"], "Bb1"),
            (["G2", "Bb2", "D3", "F3"], "G1"), (["A2", "C#3", "E3", "G3"], "A1")]
    for b in range(23):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.12, 0.25, 0.5, 0.5, 760.0), tb, True)
        for beat_i in range(4):
            add_stereo(buf, synth_felt_piano(rt, 0.8 * beat, 0.42 if beat_i % 2 == 0 else 0.30, 0.72), tb + beat_i * beat, True)
        if b % 2 == 0:
            add_stereo(buf, synth_felt_piano(ch[2], 1.5 * beat, 0.34, 0.75), tb + 1.5 * beat, True)
    save_raw("Racionalitico", "RAC_01_fondo_analisis.wav", apply_reverb(np.vstack([buf, buf]), 0.22, 1.1, 2600.0)[len(buf):])

    # RAC_02_fondo_debate (60.0 s loop, rhythmic staccato pulse)
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    for b in range(23):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.08, 0.22, 0.4, 0.4, 880.0), tb, True)
        for st in range(8):
            add_stereo(buf, synth_pluck(ch[st % 3], 0.4 * beat, 0.35 if st % 2 == 0 else 0.22, -0.18, 2200.0, rng), tb + st * 0.5 * beat, True)
        for k in [0.0, 2.0]:
            add_stereo(buf, synth_kick(0.50, 0.65), tb + k * beat, True)
            add_stereo(buf, synth_bass(rt, 1.0 * beat, 0.48, 450.0), tb + k * beat, True)
    save_raw("Racionalitico", "RAC_02_fondo_debate.wav", apply_reverb(np.vstack([buf, buf]), 0.18, 0.9, 2800.0)[len(buf):])

    # RAC_03_transicion_bloque (3.0 s)
    buf = np.zeros((int(3.0 * SR), 2))
    add_stereo(buf, synth_pad(["D3", "A3", "F4"], 2.4, 0.30, 0.3, 1.2, 1000.0), 0.05)
    for n, off in [("D4", 0.08), ("F4", 0.32), ("A4", 0.56)]:
        add_stereo(buf, synth_felt_piano(n, 1.2, 0.55, 0.9), off)
    out = apply_reverb(buf, 0.22, 1.0, 2800.0)
    fo = int(0.6 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionalitico", "RAC_03_transicion_bloque.wav", out)

    # RAC_04_pleca_fuente (1.2 s)
    buf = np.zeros((int(1.2 * SR), 2))
    add_stereo(buf, synth_felt_piano("A4", 0.65, 0.55, 0.95), 0.02)
    add_stereo(buf, synth_chime("D5", 0.90, 0.42, 0.08), 0.12)
    out = apply_reverb(buf, 0.18, 0.7, 2800.0)
    fo = int(0.25 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionalitico", "RAC_04_pleca_fuente.wav", out)


# ==============================================================================
# 4. RACIONADICTO (Sabiduría, Filosofía y Reflexión - 64 BPM - G Major)
# ==============================================================================
def build_racionadicto():
    print("Building Racionadicto pack...")
    bpm = 64.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    rng = np.random.default_rng(606)

    # RD_00_logo (5.5 s): Deep contemplative resonance + slow felt piano + ethereal harmonic
    buf = np.zeros((int(5.5 * SR), 2))
    add_stereo(buf, synth_pad(["G2", "D3", "B3", "F#4"], 4.8, 0.36, 0.8, 2.2, 950.0), 0.05)
    for n, off, d in [("G3", 0.2, 1.8), ("B4", 0.85, 1.2), ("D5", 1.45, 2.4)]:
        add_stereo(buf, synth_felt_piano(n, d, 0.56, 0.85), off)
    add_stereo(buf, synth_chime("G5", 2.2, 0.32, 0.12), 1.45)
    out = apply_reverb(buf, 0.32, 1.5, 2800.0)
    fo = int(1.4 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionadicto", "RD_00_logo.wav", out)

    # RD_01_fondo_contemplativo (60.0 s loop = 16 bars at 64 BPM exact!)
    dur_loop = 16.0 * bar  # 60.000 s exact!
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    prog = [(["G3", "B3", "D4", "F#4"], "G2"), (["E3", "G3", "B3", "D4"], "E2"),
            (["C3", "E3", "G3", "B3"], "C2"), (["D3", "F#3", "A3", "C4"], "D2")]
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.18, 0.28, 0.8, 0.8, 720.0), tb, True)
        add_stereo(buf, synth_felt_piano(rt, 3.0 * beat, 0.38, 0.70), tb, True)
        if b % 2 == 0:
            add_stereo(buf, synth_felt_piano(ch[3], 2.2 * beat, 0.32, 0.72), tb + 2.0 * beat, True)
    save_raw("Racionadicto", "RD_01_fondo_contemplativo.wav", apply_reverb(np.vstack([buf, buf]), 0.30, 1.4, 2600.0)[len(buf):])

    # RD_02_fondo_lectura (60.0 s loop, gentle spaced acoustic guitar + warm pad)
    buf = np.zeros((int(round(dur_loop * SR)), 2))
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_pad(ch, bar * 1.15, 0.22, 0.7, 0.7, 700.0), tb, True)
        for st in range(4):
            add_stereo(buf, synth_pluck(ch[st], 1.4 * beat, 0.34, 0.16, 2600.0, rng), tb + st * beat, True)
    save_raw("Racionadicto", "RD_02_fondo_lectura.wav", apply_reverb(np.vstack([buf, buf]), 0.26, 1.2, 2600.0)[len(buf):])

    # RD_03_transicion_pausa (4.0 s)
    buf = np.zeros((int(4.0 * SR), 2))
    add_stereo(buf, synth_pad(["G3", "D4", "B4"], 3.2, 0.28, 0.5, 1.5, 900.0), 0.1)
    for n, off in [("D4", 0.2), ("F#4", 0.65), ("G4", 1.15)]:
        add_stereo(buf, synth_felt_piano(n, 1.6, 0.50, 0.85), off)
    out = apply_reverb(buf, 0.30, 1.3, 2800.0)
    fo = int(0.8 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionadicto", "RD_03_transicion_pausa.wav", out)

    # RD_04_pleca_cita (1.5 s)
    buf = np.zeros((int(1.5 * SR), 2))
    add_stereo(buf, synth_chime("D5", 1.2, 0.45, -0.08), 0.04)
    add_stereo(buf, synth_chime("G5", 1.3, 0.48, 0.08), 0.22)
    out = apply_reverb(buf, 0.26, 1.0, 2800.0)
    fo = int(0.35 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionadicto", "RD_04_pleca_cita.wav", out)


if __name__ == "__main__":
    build_pruebas()
    build_techdicto()
    build_racionalitico()
    build_racionadicto()
    print("All raw packs generated.")
