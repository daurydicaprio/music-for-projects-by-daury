#!/usr/bin/env python3
"""
Differentiated v2 sound library for:
- Techdicto (electronic/synthwave-chill/cyber, NO piano)
- Racionalitico (broadcast/documentary/strings+marimba+timpani, NO soft piano)
- Racionadicto (zen singing bowls/harp/drone/breath swells, NO generic piano)
- Edicion_y_Lives (universal podcast/video/livestream editing SFX)
All rendered at 48 kHz stereo float, ready for 24-bit mastering.
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_V2 = os.path.join(BASE, "raw_v2")


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def note_to_midi(name: str) -> int:
    roots = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    n = roots[name[0]]
    idx = 1
    if len(name) > 1 and name[1] in ("#", "b"):
        n += 1 if name[1] == "#" else -1
        idx = 2
    return 12 * (int(name[idx:]) + 1) + n


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    ang = (pan + 1.0) * 0.25 * math.pi
    return np.column_stack([mono * math.cos(ang), mono * math.sin(ang)])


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


def apply_reverb(stereo: np.ndarray, wet: float = 0.22, ir_dur: float = 1.2, lpf_hz: float = 3400.0) -> np.ndarray:
    """L2-normalized Mid/Side convolution reverb with 180 Hz HPF for clean low-end phase."""
    n = len(stereo)
    ir_len = int(ir_dur * SR)
    t = np.arange(ir_len, dtype=np.float64) / SR
    decay = np.exp(-4.2 * t / ir_dur)
    rng = np.random.default_rng(411)
    mid_n = rng.standard_normal(ir_len) * decay
    side_n = rng.standard_normal(ir_len) * decay * 0.42
    ir = np.column_stack([mid_n + side_n, mid_n - side_n])
    pre = int(0.012 * SR)
    ir[:pre, :] = 0.0
    hi_cut = min(lpf_hz, 0.45 * SR)
    sos_bp = signal.butter(2, [180.0 / (0.5 * SR), hi_cut / (0.5 * SR)], btype="bandpass", output="sos")
    for ch in range(2):
        ir[:, ch] = signal.sosfilt(sos_bp, ir[:, ch])
        ir[:, ch] /= np.sqrt(np.sum(ir[:, ch] ** 2)) + 1e-12
        ir[:, ch] *= 0.48

    rev_l = signal.oaconvolve(stereo[:, 0], ir[:, 0], mode="full")[:n]
    rev_r = signal.oaconvolve(stereo[:, 1], ir[:, 1], mode="full")[:n]
    out = stereo.copy()
    out[:, 0] = (1.0 - wet * 0.30) * stereo[:, 0] + wet * rev_l
    out[:, 1] = (1.0 - wet * 0.30) * stereo[:, 1] + wet * rev_r
    return out


def soft_headroom(audio: np.ndarray, knee: float = 0.78, is_loop: bool = False) -> np.ndarray:
    """Transparent soft-knee peak tamer above knee so loudnorm stays linear."""
    x = audio.copy()
    x -= np.mean(x, axis=0, keepdims=True)
    sos_hp = signal.butter(2, 28.0 / (0.5 * SR), btype="high", output="sos")
    if is_loop and len(x) > SR:
        pad = int(0.5 * SR)
        wrapped = np.vstack([x[-pad:], x])
        x[:, 0] = signal.sosfilt(sos_hp, wrapped[:, 0])[pad:]
        x[:, 1] = signal.sosfilt(sos_hp, wrapped[:, 1])[pad:]
    else:
        x[:, 0] = signal.sosfilt(sos_hp, x[:, 0])
        x[:, 1] = signal.sosfilt(sos_hp, x[:, 1])
    peak = np.max(np.abs(x))
    if peak > 1e-9:
        x = x * (0.90 / max(peak, 0.90))
    abs_x = np.abs(x)
    over = abs_x > knee
    if np.any(over):
        excess = (abs_x[over] - knee) / (1.0 - knee)
        x[over] = np.sign(x[over]) * (knee + (1.0 - knee) * np.tanh(excess))
    return x


def save_raw(folder: str, name: str, audio: np.ndarray):
    os.makedirs(os.path.join(RAW_V2, folder), exist_ok=True)
    is_loop = any(k in name for k in ("fondo", "espera", "groove", "loop"))
    audio = soft_headroom(audio, is_loop=is_loop)
    peak = np.max(np.abs(audio))
    if peak > 0.90:
        audio = audio * (0.86 / peak)
    wavfile.write(os.path.join(RAW_V2, folder, name), SR, audio.astype(np.float32))


# ==============================================================================
# SPECIALIZED SYNTHESIS ENGINES
# ==============================================================================
def synth_supersaw_pad(notes: list[str], dur: float, vel: float = 0.32, fi: float = 0.4, fo: float = 0.6, cutoff: float = 1800.0) -> np.ndarray:
    """Rich analog-style detuned sawtooth pad for Techdicto."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    L, R = np.zeros(n), np.zeros(n)
    detunes = [-0.006, -0.0025, 0.0, 0.0025, 0.006]
    pans = [-0.6, -0.3, 0.0, 0.3, 0.6]
    for idx, nm in enumerate(notes):
        f0 = midi_to_hz(note_to_midi(nm))
        for det, p in zip(detunes, pans):
            f = f0 * (1.0 + det)
            # Band-limited-ish saw (sum of first 8 harmonics)
            ph = 2.0 * math.pi * f * t + 0.5 * idx
            saw = sum((((-1) ** (k + 1)) / k) * np.sin(k * ph) for k in range(1, 9))
            ang = (p + 1.0) * 0.25 * math.pi
            L += saw * math.cos(ang)
            R += saw * math.sin(ang)
    norm = 1.0 / (max(1, len(notes)) * 4.5)
    st = np.column_stack([L * norm, R * norm]) * vel
    env = np.ones(n)
    fi_n, fo_n = min(n // 2, int(fi * SR)), min(n // 2, int(fo * SR))
    if fi_n > 0:
        env[:fi_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(fi_n) / fi_n))
    if fo_n > 0:
        env[-fo_n:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n))
    st *= env[:, None]
    sos = signal.butter(3, cutoff / (0.5 * SR), btype="low", output="sos")
    st[:, 0] = signal.sosfilt(sos, st[:, 0])
    st[:, 1] = signal.sosfilt(sos, st[:, 1])
    return st


def synth_fm_bell(note: str, dur: float, vel: float = 0.55, mod_idx: float = 2.2, pan: float = 0.0) -> np.ndarray:
    """Glassy FM synth bell / pluck for Techdicto."""
    fc = midi_to_hz(note_to_midi(note))
    fm = fc * 2.0
    n = int((dur + 0.4) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.003 * SR)
    env = np.exp(-3.2 * t / max(0.2, dur))
    env[:atk] *= np.linspace(0, 1, atk)
    mod = mod_idx * np.exp(-8.0 * t) * np.sin(2 * math.pi * fm * t)
    sig = np.sin(2 * math.pi * fc * t + mod) * env * vel * 0.34
    return pan_stereo(sig, pan)


def synth_synth_bass(note: str, dur: float, vel: float = 0.72, cutoff: float = 650.0) -> np.ndarray:
    """Punchy analog synth bass."""
    f0 = midi_to_hz(note_to_midi(note))
    n = int((dur + 0.06) * SR)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.ones(n)
    env[: int(0.004 * SR)] = np.linspace(0, 1, int(0.004 * SR))
    rs = int(dur * SR)
    if n > rs:
        env[rs:] *= np.exp(-np.linspace(0, 7.0, n - rs))
    ph = 2 * math.pi * f0 * t
    sig = sum((1.0 / k) * np.sin(k * ph) for k in range(1, 7)) * env * vel * 0.38
    sos = signal.butter(3, cutoff / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), 0.0)


def synth_bowed_strings(notes: list[str], dur: float, vel: float = 0.42, fi: float = 0.55, fo: float = 0.75) -> np.ndarray:
    """Rich documentary bowed-string / cello-viola ensemble for Racionalitico."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    L, R = np.zeros(n), np.zeros(n)
    for idx, nm in enumerate(notes):
        f0 = midi_to_hz(note_to_midi(nm))
        vib = 1.0 + 0.0035 * np.sin(2 * math.pi * (4.8 + 0.3 * idx) * t + idx)
        for d, p in zip([-0.003, 0.0, 0.0032], [-0.4, 0.0, 0.4]):
            ph = 2 * math.pi * np.cumsum(f0 * (1.0 + d) * vib) / SR + idx * 0.7
            # Bowed string harmonic spectrum
            s = sum((1.0 / (k ** 1.15)) * np.sin(k * ph) for k in range(1, 10))
            ang = (p + 1.0) * 0.25 * math.pi
            L += s * math.cos(ang)
            R += s * math.sin(ang)
    norm = 1.0 / (max(1, len(notes)) * 3.5)
    st = np.column_stack([L * norm, R * norm]) * vel
    env = np.ones(n)
    fi_n, fo_n = min(n // 2, int(fi * SR)), min(n // 2, int(fo * SR))
    if fi_n > 0:
        env[:fi_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(fi_n) / fi_n))
    if fo_n > 0:
        env[-fo_n:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n))
    st *= env[:, None]
    # Formant-like warm string body filter
    sos = signal.butter(2, 2100.0 / (0.5 * SR), btype="low", output="sos")
    st[:, 0] = signal.sosfilt(sos, st[:, 0])
    st[:, 1] = signal.sosfilt(sos, st[:, 1])
    return st


def synth_marimba(note: str, dur: float = 0.45, vel: float = 0.65, pan: float = 0.0) -> np.ndarray:
    """Woody documentary marimba / mallet for Racionalitico."""
    f0 = midi_to_hz(note_to_midi(note))
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.003 * SR)
    env = np.ones(n)
    env[:atk] = np.linspace(0, 1, atk)
    sig = (
        1.00 * np.sin(2 * math.pi * f0 * t) * np.exp(-9.0 * t)
        + 0.35 * np.sin(2 * math.pi * 4.0 * f0 * t) * np.exp(-28.0 * t)
    ) * env * vel * 0.40
    return pan_stereo(sig, pan)


def synth_timpani(note: str = "D2", vel: float = 0.8) -> np.ndarray:
    """Deep documentary timpani / sub-impact hit."""
    f0 = midi_to_hz(note_to_midi(note))
    n = int(1.6 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = f0 * (1.0 + 0.25 * np.exp(-22.0 * t))
    sig = (
        np.sin(2 * math.pi * np.cumsum(freq) / SR) * np.exp(-2.6 * t)
        + 0.45 * np.sin(2 * math.pi * 1.5 * f0 * t) * np.exp(-4.5 * t)
    ) * vel * 0.52
    sos = signal.butter(2, 420.0 / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), 0.0)


def synth_singing_bowl(note: str, dur: float = 4.5, vel: float = 0.55, pan: float = 0.0) -> np.ndarray:
    """Tibetan singing bowl with slow harmonic beating for Racionadicto."""
    f0 = midi_to_hz(note_to_midi(note))
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    atk = int(0.045 * SR)
    env = np.ones(n)
    env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    # Characteristic singing bowl partials with slight beating
    sig = (
        1.00 * np.sin(2 * math.pi * f0 * t) * (0.85 + 0.15 * np.sin(2 * math.pi * 0.9 * t)) * np.exp(-0.55 * t)
        + 0.42 * np.sin(2 * math.pi * (2.756 * f0) * t) * (0.8 + 0.2 * np.sin(2 * math.pi * 1.4 * t)) * np.exp(-1.1 * t)
        + 0.15 * np.sin(2 * math.pi * (5.404 * f0) * t) * np.exp(-2.4 * t)
    ) * env * vel * 0.34
    sos = signal.butter(2, 3200.0 / (0.5 * SR), btype="low", output="sos")
    return pan_stereo(signal.sosfilt(sos, sig), pan)


def synth_harp(note: str, dur: float = 2.0, vel: float = 0.55, pan: float = 0.0, rng=None) -> np.ndarray:
    """Warm, crystalline orchestral harp pluck for Racionadicto."""
    if rng is None:
        rng = np.random.default_rng(7)
    m = note_to_midi(note)
    f0 = midi_to_hz(m)
    n = int((dur + 0.6) * SR)
    df = SR / f0
    N = int(math.floor(df))
    frac = df - N
    exc = signal.sosfilt(signal.butter(2, 3000.0 / (0.5 * SR), btype="low", output="sos"), rng.standard_normal(N + 8))[:N]
    exc *= np.hanning(N)
    x = np.zeros(n)
    x[:N] = exc * vel * 0.55
    rho = 0.9975
    a = np.zeros(N + 3)
    a[0] = 1.0
    a[N] = -rho * 0.55 * (1.0 - frac)
    a[N + 1] = -rho * (0.55 * frac + 0.45 * (1.0 - frac))
    a[N + 2] = -rho * 0.45 * frac
    ring = signal.lfilter([1.0], a, x)
    ring -= np.mean(ring)
    fo = min(n // 4, int(0.06 * SR))
    if fo > 0:
        ring[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo))
    return pan_stereo(ring * 0.68, pan)


def synth_whoosh(dur: float = 1.6, start_hz: float = 250.0, end_hz: float = 2800.0, vel: float = 0.65) -> np.ndarray:
    """Clean airy swept-filter noise whoosh with positive Mid/Side stereo correlation."""
    n = int(dur * SR)
    rng = np.random.default_rng(88)
    mid = rng.standard_normal(n)
    side = rng.standard_normal(n) * 0.32
    noise = np.column_stack([mid + side, mid - side])
    t = np.linspace(0.0, 1.0, n)
    env = np.sin(math.pi * t) ** 1.6
    low_band = signal.sosfilt(signal.butter(2, [start_hz / (0.5 * SR), (start_hz * 3.0) / (0.5 * SR)], btype="bandpass", output="sos"), noise, axis=0)
    high_band = signal.sosfilt(signal.butter(2, [(end_hz * 0.4) / (0.5 * SR), end_hz / (0.5 * SR)], btype="bandpass", output="sos"), noise, axis=0)
    out = (low_band * (1.0 - t[:, None]) + high_band * (t[:, None])) * env[:, None] * vel * 0.45
    out -= np.mean(out, axis=0, keepdims=True)
    return out


def synth_ekick(vel: float = 0.8) -> np.ndarray:
    n = int(0.24 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = 46.0 + 110.0 * np.exp(-48.0 * t)
    phase = 2 * math.pi * (np.cumsum(freq) - freq[0]) / SR
    env = np.exp(-12.0 * t)
    atk = int(0.002 * SR)
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    fo = int(0.025 * SR)
    env[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo))
    sig = np.sin(phase) * env
    return pan_stereo(sig * vel * 0.62, 0.0)


def synth_tick(vel: float = 0.45, pan: float = 0.15, rng=None) -> np.ndarray:
    """Clean band-limited broadcast tick/hat with smooth 2.5ms attack (no clicks or ultrasonic hash)."""
    if rng is None:
        rng = np.random.default_rng(5)
    n = int(0.042 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sos = signal.butter(2, [4200.0 / (0.5 * SR), 11200.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sig = signal.sosfilt(sos, rng.standard_normal(n))
    env = np.exp(-82.0 * t)
    atk = int(0.0025 * SR)
    env[:atk] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    fo = int(0.005 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    return pan_stereo(sig * env * vel * 0.26, pan)


# ==============================================================================
# 1. TECHDICTO V2 (Electronic / Synthwave-Chill / Cyber - NO PIANO)
# ==============================================================================
def build_techdicto_v2():
    print("Building Techdicto v2...")
    # TD_v2_00_logo_cyber (4.5s)
    buf = np.zeros((int(4.5 * SR), 2))
    add_stereo(buf, synth_ekick(0.85), 0.05)
    add_stereo(buf, synth_synth_bass("A1", 1.8, 0.75, 550.0), 0.05)
    add_stereo(buf, synth_supersaw_pad(["A3", "E4", "B4", "C#5"], 3.8, 0.32, 0.25, 1.8, 2200.0), 0.15)
    for idx, n in enumerate(["A4", "B4", "E5", "A5"]):
        add_stereo(buf, synth_fm_bell(n, 0.9, 0.55, 2.5, -0.25 + 0.17 * idx), 0.20 + idx * 0.13)
    out = apply_reverb(buf, 0.24, 1.1, 4200.0)
    fo = int(1.0 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Techdicto", "TD_v2_00_logo_cyber.wav", out)

    # TD_v2_01_fondo_synthwave_chill (60s loop, 118 BPM -> 29.5 bars? Let's use 116 BPM -> 29 bars = 60.000s exact!)
    bpm = 116.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 29.0 * bar  # 60.000s exact!
    buf = np.zeros((int(round(dur * SR)), 2))
    rng = np.random.default_rng(71)
    prog = [(["A3", "C4", "E4", "G4"], "A1"), (["F3", "A3", "C4", "E4"], "F1"),
            (["G3", "B3", "D4", "F#4"], "G1"), (["E3", "G3", "B3", "D4"], "E1")]
    for b in range(29):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_supersaw_pad(ch, bar * 1.06, 0.26, 0.3, 0.35, 1350.0), tb, True)
        # 8th-note driving synth bass
        for st in range(8):
            add_stereo(buf, synth_synth_bass(rt, 0.35 * beat, 0.42 if st % 2 == 0 else 0.30, 560.0), tb + st * 0.5 * beat, True)
        # Sparse glassy FM arpeggio
        for st in [0, 3, 6]:
            add_stereo(buf, synth_fm_bell(ch[st % 4], 0.5, 0.34, 1.5, 0.22), tb + st * 0.5 * beat, True)
        for k in [0.0, 2.0]:
            add_stereo(buf, synth_ekick(0.50), tb + k * beat, True)
        for h in range(8):
            add_stereo(buf, synth_tick(0.28 if h % 2 == 1 else 0.16, 0.20, rng), tb + h * 0.5 * beat, True)
    save_raw("Techdicto", "TD_v2_01_fondo_synthwave_chill.wav", apply_reverb(np.vstack([buf, buf]), 0.18, 0.9, 3600.0)[len(buf):])

    # TD_v2_02_fondo_ambient_cyber (60s loop, no drums, deep cyber pad + sonar pings)
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(29):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_supersaw_pad(ch, bar * 1.15, 0.24, 0.5, 0.5, 850.0), tb, True)
        if b % 2 == 0:
            add_stereo(buf, synth_fm_bell(ch[3], 1.4, 0.26, 2.0, -0.25), tb + 1.5 * beat, True)
    save_raw("Techdicto", "TD_v2_02_fondo_ambient_cyber.wav", apply_reverb(np.vstack([buf, buf]), 0.28, 1.3, 3400.0)[len(buf):])

    # TD_v2_03_whoosh_transicion (1.8s)
    buf = synth_whoosh(1.6, 220.0, 3200.0, 0.70)
    add_stereo(buf, synth_fm_bell("E5", 0.9, 0.45, 2.0, 0.15), 0.55)
    save_raw("Techdicto", "TD_v2_03_whoosh_transicion.wav", apply_reverb(np.vstack([buf, np.zeros((int(0.2 * SR), 2))]), 0.20, 0.7))

    # TD_v2_04_pop_notificacion (0.8s)
    buf = np.zeros((int(0.8 * SR), 2))
    add_stereo(buf, synth_fm_bell("E5", 0.25, 0.55, 1.2, 0.0), 0.02)
    add_stereo(buf, synth_fm_bell("A5", 0.45, 0.60, 1.4, 0.0), 0.11)
    save_raw("Techdicto", "TD_v2_04_pop_notificacion.wav", apply_reverb(buf, 0.14, 0.5))

    # TD_v2_05_acierto_check (1.0s)
    buf = np.zeros((int(1.0 * SR), 2))
    for idx, n in enumerate(["C5", "E5", "G5"]):
        add_stereo(buf, synth_fm_bell(n, 0.45, 0.52, 1.5, -0.1 + 0.1 * idx), 0.02 + idx * 0.09)
    save_raw("Techdicto", "TD_v2_05_acierto_check.wav", apply_reverb(buf, 0.16, 0.6))


# ==============================================================================
# 2. RACIONALÍTICO V2 (Documentary / Broadcast / Strings + Marimba + Timpani)
# ==============================================================================
def build_racionalitico_v2():
    print("Building Racionalitico v2...")
    # RAC_v2_00_logo_newsroom (5.0s)
    buf = np.zeros((int(5.0 * SR), 2))
    add_stereo(buf, synth_timpani("D2", 0.85), 0.06)
    add_stereo(buf, synth_bowed_strings(["D3", "A3", "D4", "F4"], 4.2, 0.46, 0.45, 2.0), 0.12)
    for idx, (n, off) in enumerate([("D4", 0.35), ("A4", 0.65), ("F4", 0.95), ("D5", 1.25)]):
        add_stereo(buf, synth_marimba(n, 0.75, 0.62, -0.15 + 0.1 * idx), off)
    out = apply_reverb(buf, 0.24, 1.2, 2900.0)
    fo = int(1.1 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionalitico", "RAC_v2_00_logo_newsroom.wav", out)

    # RAC_v2_01_fondo_investigacion (60s loop, 96 BPM -> 24 bars = 60.000s exact!)
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 24.0 * bar  # 60.000s exact!
    buf = np.zeros((int(round(dur * SR)), 2))
    rng = np.random.default_rng(81)
    prog = [(["D3", "F3", "A3"], "D2"), (["Bb2", "D3", "F3"], "Bb1"),
            (["G2", "Bb2", "D3"], "G1"), (["A2", "C#3", "E3"], "A1")]
    for b in range(24):
        ch, rt = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_bowed_strings(ch, bar * 1.12, 0.30, 0.5, 0.5), tb, True)
        # Documentary marimba 8th-note ostinato
        for st in range(8):
            note = ch[st % 3]
            add_stereo(buf, synth_marimba(note, 0.32, 0.40 if st % 2 == 0 else 0.28, 0.18), tb + st * 0.5 * beat, True)
        # Subtle broadcast tick on beats 1, 2, 3, 4
        for bt in range(4):
            add_stereo(buf, synth_tick(0.28 if bt == 0 else 0.16, -0.20, rng), tb + bt * beat, True)
        if b % 4 == 0:
            add_stereo(buf, synth_timpani(rt, 0.45), tb, True)
    save_raw("Racionalitico", "RAC_v2_01_fondo_investigacion.wav", apply_reverb(np.vstack([buf, buf]), 0.20, 1.0, 2800.0)[len(buf):])

    # RAC_v2_02_fondo_tension_electoral (60s loop, 104 BPM -> 26 bars = 60.000s exact!)
    bpm2 = 104.0
    beat2 = 60.0 / bpm2
    bar2 = 4.0 * beat2
    dur2 = 26.0 * bar2  # 60.000s exact!
    buf = np.zeros((int(round(dur2 * SR)), 2))
    for b in range(26):
        ch, rt = prog[b % 4]
        tb = b * bar2
        add_stereo(buf, synth_bowed_strings(ch, bar2 * 1.08, 0.38, 0.35, 0.4), tb, True)
        for st in range(8):
            add_stereo(buf, synth_synth_bass(rt, 0.32 * beat2, 0.38 if st % 2 == 0 else 0.26, 520.0), tb + st * 0.5 * beat2, True)
        for k in [0.0, 2.0]:
            add_stereo(buf, synth_ekick(0.42), tb + k * beat2, True)
        for st in range(8):
            add_stereo(buf, synth_tick(0.24, 0.15, rng), tb + st * 0.5 * beat2, True)
    save_raw("Racionalitico", "RAC_v2_02_fondo_tension_electoral.wav", apply_reverb(np.vstack([buf, buf]), 0.18, 0.9, 2800.0)[len(buf):])

    # RAC_v2_03_impacto_dato (1.8s)
    buf = np.zeros((int(1.8 * SR), 2))
    add_stereo(buf, synth_timpani("D2", 0.78), 0.02)
    add_stereo(buf, synth_marimba("A4", 0.65, 0.72, 0.1), 0.04)
    out = apply_reverb(buf, 0.22, 1.0, 2800.0)
    fo = int(0.18 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionalitico", "RAC_v2_03_impacto_dato.wav", out)

    # RAC_v2_04_alerta_en_vivo (1.5s)
    buf = np.zeros((int(1.5 * SR), 2))
    add_stereo(buf, synth_marimba("D5", 0.50, 0.62, -0.1), 0.02)
    add_stereo(buf, synth_marimba("A5", 0.70, 0.65, 0.1), 0.18)
    save_raw("Racionalitico", "RAC_v2_04_alerta_en_vivo.wav", apply_reverb(buf, 0.18, 0.8, 3000.0))


# ==============================================================================
# 3. RACIONADICTO V2 (Zen Singing Bowls / Harp / Drone / Organic Swells)
# ==============================================================================
def build_racionadicto_v2():
    print("Building Racionadicto v2...")
    # RD_v2_00_logo_zen (5.5s)
    buf = np.zeros((int(5.5 * SR), 2))
    rng = np.random.default_rng(91)
    add_stereo(buf, synth_singing_bowl("D4", 5.0, 0.60, 0.0), 0.08)
    add_stereo(buf, synth_bowed_strings(["D3", "A3", "E4"], 4.6, 0.26, 0.9, 2.2), 0.15)
    for idx, n in enumerate(["D4", "A4", "E5"]):
        add_stereo(buf, synth_harp(n, 2.4, 0.50, -0.2 + 0.2 * idx, rng), 0.70 + idx * 0.28)
    out = apply_reverb(buf, 0.34, 1.6, 2800.0)
    fo = int(1.4 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Racionadicto", "RD_v2_00_logo_zen.wav", out)

    # RD_v2_01_fondo_cuenco_dron (60s loop, 60 BPM -> 15 bars = 60.000s exact!)
    dur = 60.0
    buf = np.zeros((int(dur * SR), 2))
    bowls = ["D4", "A4", "G4", "E4", "D4"]
    for idx in range(15):
        tb = idx * 4.0
        add_stereo(buf, synth_bowed_strings(["D3", "A3", "E4"], 4.8, 0.24, 1.0, 1.0), tb, True)
        if idx % 3 == 0:
            add_stereo(buf, synth_singing_bowl(bowls[(idx // 3) % len(bowls)], 7.5, 0.45, -0.15 if idx % 2 == 0 else 0.15), tb + 0.5, True)
    save_raw("Racionadicto", "RD_v2_01_fondo_cuenco_dron.wav", apply_reverb(np.vstack([buf, buf]), 0.34, 1.6, 2600.0)[len(buf):])

    # RD_v2_02_fondo_arpa_estoica (60s loop, 68 BPM -> 17 bars = 60.000s exact!)
    bpm = 68.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur2 = 17.0 * bar  # 60.000s exact!
    buf = np.zeros((int(round(dur2 * SR)), 2))
    prog = [["D3", "A3", "E4", "F4"], ["C3", "G3", "D4", "E4"], ["Bb2", "F3", "C4", "D4"], ["A2", "E3", "B3", "C#4"]]
    for b in range(17):
        ch = prog[b % 4]
        tb = b * bar
        add_stereo(buf, synth_bowed_strings(ch[:3], bar * 1.15, 0.22, 0.8, 0.8), tb, True)
        for st in range(4):
            add_stereo(buf, synth_harp(ch[st], 2.2, 0.42, -0.2 + 0.15 * st, rng), tb + st * beat, True)
    save_raw("Racionadicto", "RD_v2_02_fondo_arpa_estoica.wav", apply_reverb(np.vstack([buf, buf]), 0.30, 1.4, 2800.0)[len(buf):])

    # RD_v2_03_campana_reflexion (2.2s)
    buf = np.zeros((int(2.2 * SR), 2))
    add_stereo(buf, synth_singing_bowl("A4", 2.1, 0.65, 0.0), 0.04)
    save_raw("Racionadicto", "RD_v2_03_campana_reflexion.wav", apply_reverb(buf, 0.28, 1.2, 3000.0))

    # RD_v2_04_respiro_transicion (2.8s)
    buf = synth_whoosh(2.5, 160.0, 1200.0, 0.48)
    add_stereo(buf, synth_harp("D5", 1.8, 0.45, 0.12, rng), 0.75)
    save_raw("Racionadicto", "RD_v2_04_respiro_transicion.wav", apply_reverb(np.vstack([buf, np.zeros((int(0.3 * SR), 2))]), 0.28, 1.1))


# ==============================================================================
# 4. EDICIÓN Y LIVES (Universal Editing & Streaming SFX)
# ==============================================================================
def build_edicion_lives():
    print("Building Edicion_y_Lives SFX pack...")
    rng = np.random.default_rng(1001)

    # SFX_01_whoosh_rapido (1.0s)
    save_raw("Edicion_y_Lives", "SFX_01_whoosh_rapido.wav", apply_reverb(synth_whoosh(1.0, 300.0, 4200.0, 0.72), 0.16, 0.5))

    # SFX_02_whoosh_profundo (2.0s)
    save_raw("Edicion_y_Lives", "SFX_02_whoosh_profundo.wav", apply_reverb(synth_whoosh(2.0, 140.0, 2200.0, 0.70), 0.22, 0.9))

    # SFX_03_pop_ui (0.5s)
    n = int(0.5 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 420.0 + 480.0 * np.exp(-45.0 * t)
    phase = 2 * math.pi * (np.cumsum(f) - f[0]) / SR
    env = np.exp(-26.0 * t)
    atk = int(0.002 * SR)
    env[:atk] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    fo = int(0.035 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    pop = np.sin(phase) * env * 0.60
    save_raw("Edicion_y_Lives", "SFX_03_pop_ui.wav", pan_stereo(pop, 0.0))

    # SFX_04_sub_impacto (1.5s)
    buf = np.zeros((int(1.5 * SR), 2))
    add_stereo(buf, synth_timpani("C2", 0.78), 0.015)
    add_stereo(buf, synth_ekick(0.70), 0.015)
    out = apply_reverb(np.tanh(1.12 * buf), 0.22, 0.9)
    fo = int(0.22 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Edicion_y_Lives", "SFX_04_sub_impacto.wav", out)

    # SFX_05_alerta_superchat (1.2s)
    buf = np.zeros((int(1.2 * SR), 2))
    add_stereo(buf, synth_fm_bell("G5", 0.45, 0.55, 1.3, -0.12), 0.02)
    add_stereo(buf, synth_fm_bell("C6", 0.65, 0.60, 1.4, 0.12), 0.13)
    out = apply_reverb(buf, 0.18, 0.6)
    fo = int(0.15 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Edicion_y_Lives", "SFX_05_alerta_superchat.wav", out)

    # SFX_06_inicio_live_cuenta (3.2s: 3 soft ticks + uplifting resolve)
    buf = np.zeros((int(3.2 * SR), 2))
    for i in range(3):
        add_stereo(buf, synth_marimba("G4", 0.25, 0.55, 0.0), 0.15 + i * 0.75)
    add_stereo(buf, synth_fm_bell("G5", 0.85, 0.62, 1.5, 0.0), 2.35)
    out = apply_reverb(buf, 0.20, 0.75)
    fo = int(0.45 * SR)
    out[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    save_raw("Edicion_y_Lives", "SFX_06_inicio_live_cuenta.wav", out)


if __name__ == "__main__":
    build_techdicto_v2()
    build_racionalitico_v2()
    build_racionadicto_v2()
    build_edicion_lives()
    print("All v2 raw packs generated.")
