#!/usr/bin/env python3
"""
Studio From-Scratch Recreation (v2 — Live Funk-Pop Studio Groove) of `04_musica_original_limpia.wav`.
Tempo: 107.0 BPM | Key: E Major | 16-bar seamless studio loop (35.89 s).

Exact transcribed 4-bar chord progression:
  Bar 1: E Major (beats 1-2&)  -> F#m7 (beats 3-4&)
  Bar 2: A6 / F#m7 (beats 1-2&) -> C#7 (beats 3-4&, soulful E#/F5 lift)
  Bar 3: E Major (beats 1-2&)  -> D Major (beats 3-4&, sunny bVII)
  Bar 4: D/A -> F#m7 (beats 1-2&) -> E Major (beats 3-4, clean turnaround)

Instruments (100% synthesized from scratch, dry & snappy studio funk pocket):
  - Crisp percussive bright Funk Piano (tight staccato chops, no muddy pad)
  - Clean Stratocaster Funk Guitar (Karplus-Strong chops + 16th muted 'chicka' scratches)
  - Syncopated Live Funk Electric Bass (full warm studio low-end)
  - Snappy Acoustic Funk-Pop Drums (tight kick, crisp snare+clap, lively 16th hats/shaker)
"""

import json
import os
import re
import shutil
import subprocess
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
BPM = 107.0
BEAT = 60.0 / BPM
STEP = BEAT / 4.0  # 16th note
BAR = 4.0 * BEAT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "scripts", "raw_recreate")
OUT_PATH = os.path.join(ROOT, "projects", "09-inspiracion-y-referencias", "05-variante-funk-piano-strat-107bpm-loop.wav")

NOTE_OFFSETS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def note_to_hz(name: str) -> float:
    m = re.match(r"^([A-G][#b]?)(-?\d+)$", name.strip())
    if not m:
        raise ValueError(f"Nota inválida: {name}")
    pitch, octave = m.group(1), int(m.group(2))
    midi = (octave + 1) * 12 + NOTE_OFFSETS[pitch]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def pan_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    pan = max(-1.0, min(1.0, pan))
    angle = (pan + 1.0) * (np.pi / 4.0)
    return np.column_stack((mono * np.cos(angle), mono * np.sin(angle)))


def add_stereo(buf: np.ndarray, audio: np.ndarray, start_s: float, loop_wrap: bool = True):
    n = len(buf)
    idx = int(round(start_s * SR)) % n if loop_wrap else int(round(start_s * SR))
    m = len(audio)
    if not loop_wrap:
        if idx < 0 or idx >= n:
            return
        end = min(n, idx + m)
        buf[idx:end] += audio[: end - idx]
    else:
        first = min(m, n - idx)
        buf[idx : idx + first] += audio[:first]
        rem = m - first
        if rem > 0:
            rem_c = min(rem, n)
            buf[:rem_c] += audio[first : first + rem_c]


def apply_tight_studio_room(stereo: np.ndarray, wet: float = 0.11, ir_dur: float = 0.65, lpf_hz: float = 4800.0) -> np.ndarray:
    """Dry, intimate studio room reverb (L2-normalized, Mid/Side correlated, 8ms pre-delay)."""
    rng = np.random.default_rng(107)
    ir_len = int(SR * ir_dur)
    t = np.linspace(0, ir_dur, ir_len, endpoint=False)
    decay = np.exp(-7.2 * t / ir_dur)
    mid_n = rng.standard_normal(ir_len) * decay
    side_n = rng.standard_normal(ir_len) * decay * 0.42
    ir = np.column_stack((mid_n + side_n, mid_n - side_n))
    sos = signal.butter(2, [190.0, lpf_hz], btype="band", fs=SR, output="sos")
    ir[:, 0] = signal.sosfilt(sos, ir[:, 0])
    ir[:, 1] = signal.sosfilt(sos, ir[:, 1])
    pre = int(0.008 * SR)
    ir = np.vstack((np.zeros((pre, 2)), ir[:-pre]))
    ir[:, 0] /= np.sqrt(np.sum(ir[:, 0] ** 2)) + 1e-9
    ir[:, 1] /= np.sqrt(np.sum(ir[:, 1] ** 2)) + 1e-9

    src = np.vstack((stereo, stereo))
    wl = signal.oaconvolve(src[:, 0], ir[:, 0], mode="full")[: len(src)]
    wr = signal.oaconvolve(src[:, 1], ir[:, 1], mode="full")[: len(src)]
    n = len(stereo)
    wet_sig = np.column_stack((wl[n : 2 * n], wr[n : 2 * n]))
    return stereo * (1.0 - wet * 0.3) + wet_sig * wet


# ==============================================================================
# LIVE FUNK-POP STUDIO INSTRUMENTS (CRISP, DRY, BOUNCY)
# ==============================================================================
def synth_bright_funk_piano(notes: list[str], dur: float = 0.25, vel: float = 0.58, pan: float = -0.16, rng=None) -> np.ndarray:
    """Crisp staccato studio acoustic/electric funk piano with percussive hammer transient."""
    rng = rng or np.random.default_rng(19)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros((n, 2))

    # Subtle hammer thump transient
    ham = rng.standard_normal(min(n, int(0.012 * SR))) * np.exp(-320.0 * t[: min(n, int(0.012 * SR))])
    sos_h = signal.butter(2, [900.0, 4200.0], btype="band", fs=SR, output="sos")
    ham = signal.sosfilt(sos_h, ham) * 0.28

    for i, note in enumerate(notes):
        f = note_to_hz(note)
        # Inharmonicity-tinted piano partials (warm fundamental + lively 2nd/3rd/4th)
        s = (
            1.00 * np.sin(2 * np.pi * f * t) * np.exp(-5.2 * t)
            + 0.56 * np.sin(2 * np.pi * 2.001 * f * t) * np.exp(-7.5 * t)
            + 0.30 * np.sin(2 * np.pi * 3.003 * f * t) * np.exp(-11.0 * t)
            + 0.16 * np.sin(2 * np.pi * 4.006 * f * t) * np.exp(-16.0 * t)
            + 0.08 * np.sin(2 * np.pi * 5.012 * f * t) * np.exp(-22.0 * t)
        )
        s[: len(ham)] += ham
        p = pan + (i - 1.5) * 0.07
        out += pan_stereo(s, p)

    out /= max(1, len(notes))
    # Bright studio presence EQ
    sos_hp = signal.butter(2, 220.0, btype="high", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos_hp, out[:, 0])
    out[:, 1] = signal.sosfilt(sos_hp, out[:, 1])

    att = min(n, int(0.002 * SR))
    rel = min(n, int(0.032 * SR))
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    env[-rel:] *= np.linspace(1, 0, rel)
    return out * (env * vel)[:, None]


def synth_clav_accent(note: str, dur: float = 0.22, vel: float = 0.36, pan: float = 0.12) -> np.ndarray:
    """Crisp funky Hohner Clavinet / electric pop melody accent (replaces piercing bell)."""
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = (
        0.90 * np.sin(2 * np.pi * f * t)
        + 0.65 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-5.5 * t)
        + 0.42 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-9.0 * t)
        + 0.25 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-14.0 * t)
    )
    sig = np.tanh(1.18 * sig)
    sos = signal.butter(2, [450.0, 4600.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)
    env = np.minimum(1.0, t / 0.002) * np.exp(-8.5 * t)
    rel = min(n, int(0.02 * SR))
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * env * vel, pan)


def synth_funk_guitar_chop(notes: list[str], dur: float = 0.20, vel: float = 0.44, pan: float = 0.28, rng=None) -> np.ndarray:
    """Nile-Rodgers style clean Stratocaster funk chord chop (tight Karplus-Strong)."""
    rng = rng or np.random.default_rng(71)
    n = int(SR * dur)
    out = np.zeros(n)
    sos_exc = signal.butter(2, 5500.0, btype="low", fs=SR, output="sos")
    for i, note in enumerate(notes):
        f0 = note_to_hz(note)
        ofs = int(i * 0.007 * SR)
        rem = n - ofs
        if rem < 200:
            continue
        period = SR / f0
        N = int(np.floor(period))
        frac = period - N
        x = np.zeros(rem)
        bl = min(rem, N + 4)
        x[:bl] = signal.sosfilt(sos_exc, rng.standard_normal(bl))
        g = 0.962
        a = np.zeros(N + 3)
        a[0] = 1.0
        a[N] = -g * 0.5 * (1.0 - frac)
        a[N + 1] = -g * 0.5
        a[N + 2] = -g * 0.5 * frac
        s = signal.lfilter([1.0], a, x)
        out[ofs:] += s / max(1, len(notes))
    sos = signal.butter(2, [700.0, 5600.0], btype="band", fs=SR, output="sos")
    out = signal.sosfilt(sos, out)
    out /= np.max(np.abs(out)) + 1e-9
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.minimum(1.0, t / 0.0018) * np.exp(-10.5 * t)
    return pan_stereo(out * env * vel * 0.45, pan)


def synth_guitar_chuck(vel: float = 0.26, pan: float = 0.30, rng=None) -> np.ndarray:
    """Muted percussive funk guitar 'chicka' scratch."""
    rng = rng or np.random.default_rng(73)
    dur = 0.052
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-72.0 * t)
    sos = signal.butter(2, [1300.0, 4800.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, noise)
    env = 1.0 - np.exp(-t / 0.002)
    rel = min(n, int(0.005 * SR))
    env[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * env * vel, pan)


def synth_funk_bass(note: str, dur: float = 0.24, vel: float = 0.72, pop: bool = False) -> np.ndarray:
    """Punchy live fingered/slapped funk electric bass."""
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    h2 = 0.60 if pop else 0.42
    h3 = 0.34 if pop else 0.18
    sig = (
        1.00 * np.sin(2 * np.pi * f * t)
        + h2 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-4.0 * t)
        + h3 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-8.5 * t)
        + (0.18 if pop else 0.06) * np.sin(2 * np.pi * 4 * f * t) * np.exp(-14.0 * t)
    )
    sig = np.tanh(1.15 * sig)
    cutoff = 1350.0 if pop else 880.0
    sos = signal.butter(2, cutoff, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)
    att = min(n, int(0.005 * SR))
    rel = min(n, int(0.042 * SR))
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * env * vel, 0.0)


def synth_acoustic_kick(vel: float = 0.76) -> np.ndarray:
    """Tight, dry acoustic funk kick (punchy, not booming EDM)."""
    dur = 0.19
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 54.0 + 95.0 * np.exp(-54.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-15.5 * t)
    beater = np.sin(2 * np.pi * 2200.0 * t) * np.exp(-320.0 * t) * 0.25
    sig = np.tanh(1.15 * (body + beater)) * np.minimum(1.0, t / 0.0015)
    return pan_stereo(sig * vel, 0.0)


def synth_snare_clap(vel: float = 0.64, rng=None) -> np.ndarray:
    """Snappy live funk snare + crisp handclap on beats 2 & 4."""
    rng = rng or np.random.default_rng(81)
    dur = 0.17
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    body = np.sin(2 * np.pi * (210.0 + 70.0 * np.exp(-62.0 * t)) * t) * np.exp(-28.0 * t) * 0.56
    noise = rng.standard_normal(n)
    sos_sn = signal.butter(2, [1400.0, 8000.0], btype="band", fs=SR, output="sos")
    wires_raw = signal.sosfilt(sos_sn, noise)
    wires = (wires_raw / (np.std(wires_raw) * 3.0 + 1e-9)) * np.exp(-22.0 * t) * 0.55

    sos_cl = signal.butter(2, [1200.0, 4200.0], btype="band", fs=SR, output="sos")
    clap_fl = signal.sosfilt(sos_cl, rng.standard_normal(n))
    clap_fr = signal.sosfilt(sos_cl, rng.standard_normal(n))
    clap_fl /= np.std(clap_fl) * 3.0 + 1e-9
    clap_fr /= np.std(clap_fr) * 3.0 + 1e-9
    clap_l = np.zeros(n)
    clap_r = np.zeros(n)
    for ofs_ms, g in [(0, 0.48), (8, 0.62), (16, 0.84)]:
        k = int(ofs_ms * SR / 1000.0)
        rem = n - k
        if rem > 0:
            tk = np.arange(rem) / SR
            env_c = np.exp(-32.0 * tk) * g
            clap_l[k:] += clap_fl[:rem] * env_c
            clap_r[k:] += clap_fr[:rem] * env_c

    atk = 1.0 - np.exp(-t / 0.0012)
    rel = min(n, int(0.005 * SR))
    atk[-rel:] *= np.linspace(1.0, 0.0, rel)
    left = np.tanh(0.95 * (body + wires + clap_l * 0.52)) * vel
    right = np.tanh(0.95 * (body + wires + clap_r * 0.52)) * vel
    sos_lp = signal.butter(2, 9000.0, btype="low", fs=SR, output="sos")
    left = signal.sosfilt(sos_lp, left) * atk
    right = signal.sosfilt(sos_lp, right) * atk
    return np.column_stack((left * 0.97, right * 0.97))


def synth_closed_hat(vel: float = 0.24, pan: float = -0.18, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(83)
    dur = 0.048
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-85.0 * t)
    sos = signal.butter(2, [5500.0, 12500.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, noise)
    env = 1.0 - np.exp(-t / 0.002)
    rel = min(n, int(0.005 * SR))
    env[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * env * vel, pan)


def synth_shaker_tamb(vel: float = 0.28, pan: float = -0.22, open_lift: bool = False, rng=None) -> np.ndarray:
    """Lively studio shaker / tambourine (gives the original's infectious bounce!)."""
    rng = rng or np.random.default_rng(89)
    dur = 0.14 if open_lift else 0.075
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.sin(np.pi * t / dur) * np.exp((-14.0 if open_lift else -30.0) * t)
    noise = rng.standard_normal(n) * env
    sos = signal.butter(2, [5200.0, 13000.0], btype="band", fs=SR, output="sos")
    return pan_stereo(signal.sosfilt(sos, noise) * vel, pan)


# ==============================================================================
# EXACT 4-BAR FUNK ARRANGEMENT (16 BARS = 35.89s SEAMLESS STUDIO LOOP)
# ==============================================================================
BAR_DATA = [
    # Bar 1: E Major (beats 1-2&) -> F#m7 (beats 3-4&)
    {
        "p1": ["E4", "G#4", "B4", "E5"], "g1": ["B4", "E5", "G#5"], "m1": "E5", "m1b": "B4",
        "b1_lo": "E2", "b1_hi": "E3",
        "p2": ["F#4", "A4", "C#5", "E5"], "g2": ["A4", "C#5", "F#5"], "m2": "F#5", "m2b": "C#5",
        "b2_lo": "F#1", "b2_hi": "F#2",
        "end_stab": True,
    },
    # Bar 2: A6/F#m7 (beats 1-2&) -> C#7 (beats 3-4&, soulful E#/F5!)
    {
        "p1": ["A4", "C#5", "E5", "F#5"], "g1": ["A4", "C#5", "E5"], "m1": "E5", "m1b": "C#5",
        "b1_lo": "A1", "b1_hi": "A2",
        "p2": ["G#4", "B4", "C#5", "F5"], "g2": ["G#4", "C#5", "F5"], "m2": "F5", "m2b": "C#5",
        "b2_lo": "C#2", "b2_hi": "C#3",
        "end_stab": True,
    },
    # Bar 3: E Major (beats 1-2&) -> D Major (beats 3-4&, borrowed bVII!)
    {
        "p1": ["E4", "G#4", "B4", "E5"], "g1": ["B4", "E5", "G#5"], "m1": "E5", "m1b": "B4",
        "b1_lo": "E2", "b1_hi": "E3",
        "p2": ["D4", "F#4", "A4", "D5"], "g2": ["A4", "D5", "F#5"], "m2": "D5", "m2b": "F#5",
        "b2_lo": "D2", "b2_hi": "D3",
        "end_stab": True,
    },
    # Bar 4: D/A -> F#m7 (beats 1-2&) -> E Major (beats 3-4, clean turnaround)
    {
        "p1": ["A4", "D5", "E5", "F#5"], "g1": ["A4", "C#5", "F#5"], "m1": "E5", "m1b": "F#5",
        "b1_lo": "A1", "b1_hi": "F#2",
        "p2": ["E4", "G#4", "B4", "E5"], "g2": ["G#4", "B4", "E5"], "m2": "G#5", "m2b": "E5",
        "b2_lo": "E2", "b2_hi": "B2",
        "end_stab": False,
    },
]


def build_recreation():
    num_bars = 16
    dur = num_bars * BAR
    buf = np.zeros((int(round(SR * dur)), 2))
    rng = np.random.default_rng(1072)

    # Subtle 16th micro-swing (~6ms on odd 16ths) for human live funk pocket
    def t_step(bar_t0: float, s: int) -> float:
        swing = 0.006 if (s % 2 == 1) else 0.0
        return bar_t0 + s * STEP + swing

    for b in range(num_bars):
        d = BAR_DATA[b % 4]
        t0 = b * BAR

        # ---- CRISP DRY FUNK PIANO + STRAT GUITAR CHOPS (NO MUDDY PAD) ----
        # Beat 1 (light piano touch on downbeat)
        add_stereo(buf, synth_bright_funk_piano(d["p1"], 0.16, 0.34, -0.14, rng), t_step(t0, 0))

        # Beat 1& (Step 2) -> BIG BOUNCY STAB #1
        add_stereo(buf, synth_bright_funk_piano(d["p1"], 0.24, 0.68, -0.16, rng), t_step(t0, 2))
        add_stereo(buf, synth_funk_guitar_chop(d["g1"], 0.20, 0.48, 0.28, rng), t_step(t0, 2))
        add_stereo(buf, synth_clav_accent(d["m1"], 0.22, 0.34, 0.10), t_step(t0, 2))

        # Beat 2 (Step 4) -> Muted guitar chicka on snare/clap
        add_stereo(buf, synth_guitar_chuck(0.28, 0.30, rng), t_step(t0, 4))

        # Beat 2& (Step 6) -> Snappy upper answer chop
        add_stereo(buf, synth_bright_funk_piano(d["p1"], 0.18, 0.46, -0.14, rng), t_step(t0, 6))
        add_stereo(buf, synth_funk_guitar_chop(d["g1"], 0.16, 0.40, 0.28, rng), t_step(t0, 6))
        add_stereo(buf, synth_clav_accent(d["m1b"], 0.20, 0.30, 0.14), t_step(t0, 6))

        # Beat 3 (Step 8) -> Muted funk guitar anticipation
        add_stereo(buf, synth_guitar_chuck(0.22, 0.28, rng), t_step(t0, 8))

        # Beat 3& (Step 10) -> BIG CHORD CHANGE STAB #2 (F#m7 / C#7 / D / E!)
        add_stereo(buf, synth_bright_funk_piano(d["p2"], 0.26, 0.72, -0.16, rng), t_step(t0, 10))
        add_stereo(buf, synth_funk_guitar_chop(d["g2"], 0.22, 0.50, 0.28, rng), t_step(t0, 10))
        add_stereo(buf, synth_clav_accent(d["m2"], 0.24, 0.38, 0.10), t_step(t0, 10))

        # Beat 4 (Step 12) -> Muted guitar chicka on snare/clap
        add_stereo(buf, synth_guitar_chuck(0.28, 0.30, rng), t_step(t0, 12))

        # Beat 4& (Step 14) -> BIG REINFORCEMENT STAB #3 (clean turnaround breath on Bar 4!)
        if d["end_stab"]:
            add_stereo(buf, synth_bright_funk_piano(d["p2"], 0.22, 0.64, -0.15, rng), t_step(t0, 14))
            add_stereo(buf, synth_funk_guitar_chop(d["g2"], 0.18, 0.46, 0.26, rng), t_step(t0, 14))
            add_stereo(buf, synth_clav_accent(d["m2b"], 0.22, 0.34, 0.12), t_step(t0, 14))
        else:
            add_stereo(buf, synth_bright_funk_piano(d["p2"], 0.20, 0.30, -0.14, rng), t_step(t0, 14))

        # Extra ghost muted guitar scratches on 16th upbeats for authentic live funk motion
        for s in (1, 3, 7, 11, 15):
            add_stereo(buf, synth_guitar_chuck(0.14 if s in (3, 11) else 0.10, 0.30, rng), t_step(t0, s))

        # ---- SYNCOPATED LIVE FUNK ELECTRIC BASS ----
        add_stereo(buf, synth_funk_bass(d["b1_lo"], 1.4 * STEP, 0.76, pop=False), t_step(t0, 0))
        add_stereo(buf, synth_funk_bass(d["b1_hi"], 1.1 * STEP, 0.58, pop=True), t_step(t0, 2))
        add_stereo(buf, synth_funk_bass(d["b1_lo"], 1.3 * STEP, 0.64, pop=False), t_step(t0, 6))
        add_stereo(buf, synth_funk_bass(d["b2_lo"], 1.2 * STEP, 0.72, pop=False), t_step(t0, 8))
        add_stereo(buf, synth_funk_bass(d["b2_hi"], 1.2 * STEP, 0.64, pop=True), t_step(t0, 10))
        if d["end_stab"]:
            add_stereo(buf, synth_funk_bass(d["b2_lo"], 1.3 * STEP, 0.66, pop=False), t_step(t0, 14))
        else:
            add_stereo(buf, synth_funk_bass("B1", 1.2 * STEP, 0.60, pop=False), t_step(t0, 14))

        # ---- SNAPPY LIVE FUNK-POP DRUMS (NOT HEAVY EDM 4-ON-THE-FLOOR) ----
        # Funky kick pattern: Beat 1, Beat 2&, Beat 3 (plus soft pickup on 4e every 2nd bar)
        add_stereo(buf, synth_acoustic_kick(0.80), t_step(t0, 0))
        add_stereo(buf, synth_acoustic_kick(0.62), t_step(t0, 6))
        add_stereo(buf, synth_acoustic_kick(0.76), t_step(t0, 8))
        if b % 2 == 0:
            add_stereo(buf, synth_acoustic_kick(0.48), t_step(t0, 14))

        # Crisp Snare + Handclap right on Beats 2 and 4
        add_stereo(buf, synth_snare_clap(0.66, rng), t_step(t0, 4))
        add_stereo(buf, synth_snare_clap(0.68, rng), t_step(t0, 12))

        # Lively 16th-note Hi-Hats + Shaker/Tambourine groove
        for s in range(16):
            if s in (2, 6, 10, 14):
                add_stereo(buf, synth_shaker_tamb(0.28, -0.20, open_lift=True, rng=rng), t_step(t0, s))
            else:
                v = 0.22 if s % 4 == 0 else 0.12
                add_stereo(buf, synth_closed_hat(v, -0.18, rng), t_step(t0, s))
                if s % 2 == 1:
                    add_stereo(buf, synth_shaker_tamb(0.11, -0.24, open_lift=False, rng=rng), t_step(t0, s))

    buf = apply_tight_studio_room(buf, wet=0.11, ir_dur=0.65, lpf_hz=4800.0)

    # Gentle bus glue + transparent peak control so loudnorm stays linear (TP <= -1.8 dBFS)
    win = int(0.012 * SR)
    rms_env = np.sqrt(np.convolve(np.mean(buf ** 2, axis=1), np.ones(win) / win, mode="same") + 1e-12)
    thresh = 0.25
    gr = np.where(rms_env > thresh, (thresh / rms_env) ** 0.24, 1.0)
    buf *= gr[:, None]

    from scipy.ndimage import maximum_filter1d
    pk_ceil = 0.78
    pk_env = maximum_filter1d(np.max(np.abs(buf), axis=1), size=int(0.004 * SR) | 1)
    k_len = int(0.006 * SR) | 1
    ker = np.hanning(k_len + 2)[1:-1]
    ker /= np.sum(ker)
    pk_smooth = np.maximum(pk_env, np.convolve(pk_env, ker, mode="same"))
    pk_gr = np.where(pk_smooth > pk_ceil, pk_ceil / (pk_smooth + 1e-12), 1.0)
    pk_gr = np.convolve(pk_gr, ker, mode="same")
    buf *= pk_gr[:, None]

    sos_hp = signal.butter(2, 36.0, btype="high", fs=SR, output="sos")
    dbl = np.vstack((buf, buf))
    dbl[:, 0] = signal.sosfilt(sos_hp, dbl[:, 0])
    dbl[:, 1] = signal.sosfilt(sos_hp, dbl[:, 1])
    buf = dbl[len(buf):]
    peak = np.max(np.abs(buf))
    if peak > 0.90:
        buf *= 0.88 / peak

    os.makedirs(RAW_DIR, exist_ok=True)
    raw_path = os.path.join(RAW_DIR, "recreate.wav")
    wavfile.write(raw_path, SR, buf.astype(np.float32))
    return raw_path


def master_and_verify(in_path: str, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    p1 = subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)
    stats = json.loads(m.group(0))
    af = (
        f"loudnorm=I=-16.0:TP=-1.5:LRA=11.0:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", out_path],
        capture_output=True, text=True, check=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration", "-of", "json", out_path],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    assert st["codec_name"] == "pcm_s24le" and int(st["sample_rate"]) == 48000 and int(st["channels"]) == 2 and int(st["bits_per_raw_sample"]) == 24

    p2 = subprocess.run(
        ["ffmpeg", "-i", out_path, "-af", "ebur128=peak=true,astats=metadata=1:reset=0", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    lufs = re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", p2.stderr)[-1]
    tp = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", p2.stderr)[-1]
    clips = sum(int(c) for c in re.findall(r"Number of clipped samples:\s*(\d+)", p2.stderr))
    assert clips == 0, f"{out_path}: {clips} clips!"

    sr, d = wavfile.read(out_path)
    x = d.astype(np.float64) / 2147483648.0
    corr = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
    seam = np.max(np.abs(x[-1] - x[0]))
    print(f"OK {os.path.basename(out_path)}: dur={float(st['duration']):.2f}s | I={lufs} LUFS | TP={tp} dBFS | clips=0 | corr={corr:.2f} | seam={seam:.4f}")
    shutil.rmtree(RAW_DIR, ignore_errors=True)


if __name__ == "__main__":
    print("Sintetizando recreación de estudio v2 (107 BPM Live Funk-Pop)...")
    raw_path = build_recreation()
    master_and_verify(raw_path, OUT_PATH)
