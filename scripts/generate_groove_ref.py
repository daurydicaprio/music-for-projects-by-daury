#!/usr/bin/env python3
"""
Studio-quality DSP recreation of the chill-funk / Rhodes groove reference (musica.m4a).
Key: E Major | Tempo: 107 BPM | 16-bar seamless stereo loop at 48 kHz.
Instruments: Warm Rhodes electric piano (stereo tremolo), round fingered bass,
soft punchy kick, tight snare/clap, 16th-note hi-hat, and subtle clean guitar chord stabs.
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
BPM = 107.0
BEAT = 60.0 / BPM
BAR = 4.0 * BEAT
NUM_BARS = 16
DUR = NUM_BARS * BAR

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE, "raw", "FCL_07_groove.wav")
os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)

NOTE_MAP = {
    "E1": 28, "F#1": 30, "G#1": 32, "A1": 33, "B1": 35,
    "C#2": 37, "D2": 38, "E2": 40, "F#2": 42, "G#2": 44, "A2": 45, "B2": 47,
    "C#3": 49, "D3": 50, "D#3": 51, "E3": 52, "F#3": 54, "G#3": 56, "A3": 57, "B3": 59,
    "C#4": 61, "D4": 62, "D#4": 63, "E4": 64, "F#4": 66, "G#4": 68, "A4": 69, "B4": 71,
    "C#5": 73, "D5": 74, "E5": 76, "F#5": 78, "G#5": 80, "A5": 81, "B5": 83,
}


def midi_to_hz(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    angle = (pan + 1.0) * 0.25 * math.pi
    return np.column_stack([mono * math.cos(angle), mono * math.sin(angle)])


def add_stereo(buf: np.ndarray, audio: np.ndarray, start_s: float):
    """Add stereo audio into buf with circular loop wraparound."""
    total = len(buf)
    idx = int(round(start_s * SR)) % total
    n = len(audio)
    first = min(n, total - idx)
    buf[idx : idx + first] += audio[:first]
    rem = n - first
    pos = first
    while rem > 0:
        chunk = min(rem, total)
        buf[:chunk] += audio[pos : pos + chunk]
        pos += chunk
        rem -= chunk


def rhodes_note(note_name: str, dur_s: float, vel: float = 0.65) -> np.ndarray:
    """Warm Rhodes electric piano: tine bell transient + warm fundamental body."""
    midi = NOTE_MAP[note_name]
    f0 = midi_to_hz(midi)
    total_dur = dur_s + 0.45
    n = int(total_dur * SR)
    t = np.arange(n, dtype=np.float64) / SR

    # Soft 5 ms attack
    atk_n = int(0.005 * SR)
    env = np.ones(n, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk_n) / atk_n))
    rel_s = int(dur_s * SR)
    if n > rel_s:
        env[rel_s:] *= np.exp(-np.linspace(0.0, 7.5, n - rel_s))

    # Warm body (fundamental + 2nd + subtle 3rd) + tine chime (7th/4th harmonic burst)
    body = (
        1.00 * np.sin(2.0 * math.pi * f0 * t) * np.exp(-0.9 * t)
        + 0.28 * np.sin(2.0 * math.pi * 2.0 * f0 * t + 0.2) * np.exp(-1.7 * t)
        + 0.08 * np.sin(2.0 * math.pi * 3.0 * f0 * t + 0.4) * np.exp(-2.8 * t)
    )
    tine = (
        0.22 * vel * np.sin(2.0 * math.pi * 7.0 * f0 * t) * np.exp(-16.0 * t)
        + 0.14 * vel * np.sin(2.0 * math.pi * 4.0 * f0 * t) * np.exp(-11.0 * t)
    )
    sig = (body + tine) * env * vel * 0.28

    sos = signal.butter(2, 3400.0 / (0.5 * SR), btype="low", output="sos")
    sig = signal.sosfilt(sos, sig)
    pan = np.clip((midi - 62) / 28.0, -0.30, 0.30)
    return pan_stereo(sig, float(pan))


def groove_bass_note(note_name: str, dur_s: float, vel: float = 0.75) -> np.ndarray:
    """Warm, round fingered electric bass."""
    f0 = midi_to_hz(NOTE_MAP[note_name])
    total_dur = dur_s + 0.08
    n = int(total_dur * SR)
    t = np.arange(n, dtype=np.float64) / SR

    atk_n = int(0.008 * SR)
    env = np.ones(n, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk_n) / atk_n))
    rel_s = int(dur_s * SR)
    if n > rel_s:
        env[rel_s:] *= np.exp(-np.linspace(0.0, 6.0, n - rel_s))

    sig = (
        1.00 * np.sin(2.0 * math.pi * f0 * t) * np.exp(-1.2 * t)
        + 0.55 * np.sin(2.0 * math.pi * 2.0 * f0 * t) * np.exp(-2.4 * t)
        + 0.22 * np.sin(2.0 * math.pi * 3.0 * f0 * t) * np.exp(-4.0 * t)
    ) * env * vel * 0.42

    sos = signal.butter(2, 650.0 / (0.5 * SR), btype="low", output="sos")
    sig = signal.sosfilt(sos, sig)
    return pan_stereo(sig, 0.0)


def kick_drum(vel: float = 0.85) -> np.ndarray:
    """Warm, punchy chill-funk kick drum with smooth attack & tail fade."""
    n = int(0.28 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = 48.0 + 88.0 * np.exp(-38.0 * t)
    phase = 2.0 * math.pi * (np.cumsum(freq) - freq[0]) / SR
    body = np.sin(phase) * np.exp(-11.0 * t)
    click = np.sin(2.0 * math.pi * 1600.0 * t) * np.exp(-95.0 * t) * 0.10
    env = np.ones(n)
    atk = int(0.002 * SR)
    env[:atk] = np.linspace(0.0, 1.0, atk)
    fo = int(0.025 * SR)
    env[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo))
    sig = (body + click) * env * vel * 0.62
    return pan_stereo(sig, 0.0)


def snare_clap(vel: float = 0.65, rng: np.random.Generator = None) -> np.ndarray:
    """Tight, warm snare + soft clap layer with clean transient attack."""
    if rng is None:
        rng = np.random.default_rng(11)
    n = int(0.20 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.sin(2.0 * math.pi * 195.0 * t) * np.exp(-24.0 * t) * 0.45
    noise = rng.standard_normal(n)
    sos = signal.butter(2, [900.0 / (0.5 * SR), 5200.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sn = signal.sosfilt(sos, noise) * np.exp(-19.0 * t)
    env = np.ones(n)
    atk = int(0.0018 * SR)
    env[:atk] = np.linspace(0.0, 1.0, atk)
    fo = int(0.015 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    sig = (tone + 0.85 * sn) * env * vel * 0.42
    return pan_stereo(sig, -0.04)


def hihat_closed(vel: float = 0.40, open_hat: bool = False, rng: np.random.Generator = None) -> np.ndarray:
    """Crisp band-limited hi-hat with 2ms attack (no clicks or >12.5kHz static)."""
    if rng is None:
        rng = np.random.default_rng(22)
    dur = 0.22 if open_hat else 0.065
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    noise = rng.standard_normal(n)
    sos = signal.butter(2, [5200.0 / (0.5 * SR), 12200.0 / (0.5 * SR)], btype="bandpass", output="sos")
    hh = signal.sosfilt(sos, noise)
    decay = 14.0 if open_hat else 58.0
    env = np.exp(-decay * t)
    atk = int(0.002 * SR)
    env[:atk] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(atk) / atk))
    fo = int(0.006 * SR)
    env[-fo:] *= np.linspace(1.0, 0.0, fo)
    sig = hh * env * vel * 0.24
    return pan_stereo(sig, 0.24)


def apply_reverb(stereo: np.ndarray, wet: float = 0.16) -> np.ndarray:
    """Tight, warm studio room reverb (L2-normalized Mid/Side with 180 Hz HPF)."""
    n = len(stereo)
    ir_len = int(0.85 * SR)
    t = np.arange(ir_len, dtype=np.float64) / SR
    decay = np.exp(-5.2 * t / 0.85)
    rng = np.random.default_rng(901)
    mid_n = rng.standard_normal(ir_len) * decay
    side_n = rng.standard_normal(ir_len) * decay * 0.40
    ir = np.column_stack([mid_n + side_n, mid_n - side_n])
    ir[: int(0.012 * SR), :] = 0.0
    sos_bp = signal.butter(2, [180.0 / (0.5 * SR), 3400.0 / (0.5 * SR)], btype="bandpass", output="sos")
    for ch in range(2):
        ir[:, ch] = signal.sosfilt(sos_bp, ir[:, ch])
        ir[:, ch] /= np.sqrt(np.sum(ir[:, ch] ** 2)) + 1e-12
        ir[:, ch] *= 0.45

    rev_l = signal.oaconvolve(stereo[:, 0], ir[:, 0], mode="full")[:n]
    rev_r = signal.oaconvolve(stereo[:, 1], ir[:, 1], mode="full")[:n]

    out = stereo.copy()
    out[:, 0] = (1.0 - wet * 0.25) * stereo[:, 0] + wet * rev_l
    out[:, 1] = (1.0 - wet * 0.25) * stereo[:, 1] + wet * rev_r
    return out


def build_groove():
    buf = np.zeros((int(round(DUR * SR)), 2), dtype=np.float64)
    rng = np.random.default_rng(107)

    # 4-bar chill-funk chord progression in E Major:
    # Bar 0: F#m7  | Bar 1: B9sus4 -> B7 | Bar 2: Emaj7 | Bar 3: C#m7
    chords = [
        (["F#3", "A3", "C#4", "E4"], "F#1"),
        (["A3", "B3", "D#4", "F#4"], "B1"),
        (["E3", "G#3", "B3", "D#4"], "E1"),
        (["C#3", "E3", "G#3", "B3"], "C#2"),
    ]

    for bar_idx in range(NUM_BARS):
        chord_notes, bass_root = chords[bar_idx % 4]
        t_bar = bar_idx * BAR

        # Rhodes syncopated chill-funk rhythm: beat 1, "& of 2", beat 4 (light push)
        for beat_off, dur_b, vel in [(0.0, 1.35, 0.62), (1.5, 1.15, 0.56), (3.25, 0.65, 0.48)]:
            for idx, n_name in enumerate(chord_notes):
                add_stereo(buf, rhodes_note(n_name, dur_b * BEAT, vel=vel), t_bar + beat_off * BEAT + idx * 0.008)

        # Subtle Rhodes top-line hook every 2 bars
        if bar_idx % 2 == 0:
            hook = [("B4", 0.0, 0.45), ("C#5", 0.5, 0.45), ("E5", 1.0, 0.90), ("B4", 2.5, 0.65)]
        else:
            hook = [("G#4", 0.0, 0.45), ("A4", 0.5, 0.45), ("F#4", 1.0, 1.20)]
        for n_name, b_off, b_dur in hook:
            add_stereo(buf, rhodes_note(n_name, b_dur * BEAT, vel=0.52), t_bar + b_off * BEAT)

        # Groove bassline (syncopated pocket)
        fifth = "C#2" if bass_root == "F#1" else ("F#2" if bass_root == "B1" else ("B1" if bass_root == "E1" else "G#2"))
        oct_n = bass_root[:-1] + str(int(bass_root[-1]) + 1)
        bass_pat = [
            (bass_root, 0.0, 0.70, 0.80),
            (bass_root, 0.75, 0.40, 0.62),
            (oct_n, 1.5, 0.45, 0.72),
            (fifth, 2.25, 0.45, 0.68),
            (bass_root, 3.0, 0.65, 0.76),
        ]
        for n_name, b_off, b_dur, v in bass_pat:
            add_stereo(buf, groove_bass_note(n_name, b_dur * BEAT, vel=v), t_bar + b_off * BEAT)

        # Drums: Kick on 1, 2.5 (syncopated), 3.75 (pickup)
        for k_off, k_vel in [(0.0, 0.88), (2.5, 0.78), (3.75, 0.55)]:
            add_stereo(buf, kick_drum(vel=k_vel), t_bar + k_off * BEAT)

        # Snare/clap on 2 and 4
        for s_off in [1.0, 3.0]:
            add_stereo(buf, snare_clap(vel=0.68, rng=rng), t_bar + s_off * BEAT)

        # 8th-note / 16th-note hi-hat groove with dynamic accents
        for step in range(16):
            if step % 2 == 0 or step in (7, 15):
                v_hh = 0.48 if step % 4 == 0 else (0.34 if step % 2 == 0 else 0.24)
                is_open = (bar_idx % 4 == 3 and step == 14)
                add_stereo(buf, hihat_closed(vel=v_hh, open_hat=is_open, rng=rng), t_bar + step * 0.25 * BEAT)

    # Double buffer for circular reverb wraparound
    double_buf = np.vstack([buf, buf])
    double_rev = apply_reverb(double_buf, wet=0.16)
    out = double_rev[len(buf) :]

    # Loop-safe 30 Hz HPF + transparent headroom
    pad = int(0.5 * SR)
    sos_hp = signal.butter(2, 30.0 / (0.5 * SR), btype="high", output="sos")
    wrapped = np.vstack([out[-pad:], out])
    out[:, 0] = signal.sosfilt(sos_hp, wrapped[:, 0])[pad:]
    out[:, 1] = signal.sosfilt(sos_hp, wrapped[:, 1])[pad:]
    peak = np.max(np.abs(out))
    if peak > 0.90:
        out *= 0.86 / peak
    wavfile.write(RAW_PATH, SR, out.astype(np.float32))
    print(f"Generated raw groove ({DUR:.3f}s) -> {RAW_PATH}")


if __name__ == "__main__":
    build_groove()
