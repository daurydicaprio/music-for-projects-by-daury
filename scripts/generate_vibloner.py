#!/usr/bin/env python3
"""
VIBLONER Sonic Identity Generator & 2-Pass Master (48 kHz / 24-bit, -16 LUFS).
Key: Ab Major / F minor (Abmaj9 - Fm9 - Dbmaj9 - Eb6).
Palette: Crystal electric keys, studio wood/kalimba pluck, airy pad, round sub, minimal studio perc.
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
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "scripts", "raw_vibloner")
OUT_DIR = os.path.join(ROOT, "projects", "04-vibloner")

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


def add_stereo(buf: np.ndarray, audio: np.ndarray, start_s: float, loop_wrap: bool = False):
    n = len(buf)
    idx = int(round(start_s * SR)) % n if loop_wrap else int(round(start_s * SR))
    if idx < 0 or (not loop_wrap and idx >= n):
        return
    m = len(audio)
    if not loop_wrap:
        end = min(n, idx + m)
        buf[idx:end] += audio[: end - idx]
    else:
        first = min(m, n - idx)
        buf[idx : idx + first] += audio[:first]
        rem = m - first
        if rem > 0:
            rem_clamped = min(rem, n)
            buf[:rem_clamped] += audio[first : first + rem_clamped]


def apply_reverb(stereo: np.ndarray, wet: float = 0.20, ir_dur: float = 1.3, lpf_hz: float = 4200.0, loop: bool = False) -> np.ndarray:
    rng = np.random.default_rng(707)
    ir_len = int(SR * ir_dur)
    t = np.linspace(0, ir_dur, ir_len, endpoint=False)
    decay = np.exp(-5.2 * t / ir_dur)
    mid_n = rng.standard_normal(ir_len) * decay
    side_n = rng.standard_normal(ir_len) * decay * 0.45
    ir = np.column_stack((mid_n + side_n, mid_n - side_n))
    sos = signal.butter(2, [180.0, lpf_hz], btype="band", fs=SR, output="sos")
    ir[:, 0] = signal.sosfilt(sos, ir[:, 0])
    ir[:, 1] = signal.sosfilt(sos, ir[:, 1])
    pre = int(0.012 * SR)
    ir = np.vstack((np.zeros((pre, 2)), ir[:-pre]))
    ir[:, 0] /= np.sqrt(np.sum(ir[:, 0] ** 2)) + 1e-9
    ir[:, 1] /= np.sqrt(np.sum(ir[:, 1] ** 2)) + 1e-9

    src = np.vstack((stereo, stereo)) if loop else stereo
    wet_l = signal.oaconvolve(src[:, 0], ir[:, 0], mode="full")[: len(src)]
    wet_r = signal.oaconvolve(src[:, 1], ir[:, 1], mode="full")[: len(src)]
    wet_sig = np.column_stack((wet_l, wet_r))

    if loop:
        n = len(stereo)
        wet_sig = wet_sig[n : 2 * n]
    return stereo * (1.0 - wet * 0.4) + wet_sig * wet


# ==============================================================================
# VIBLONER DSP INSTRUMENTS
# ==============================================================================
def synth_crystal_keys(notes: list[str], dur: float, vel: float = 0.45, fi: float = 0.02, fo: float = 0.35) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    l_ch = np.zeros(n)
    r_ch = np.zeros(n)
    for idx, note in enumerate(notes):
        f = note_to_hz(note)
        # Warm electric keys with phase-coherent stereo chorus movement
        mod = (0.22 + 0.04 * idx) * np.sin(2 * np.pi * (0.75 + 0.11 * idx) * t)
        ph = 2 * np.pi * f * t
        tone = (
            1.00 * np.sin(ph + mod)
            + 0.32 * np.sin(2.0 * ph + mod) * np.exp(-2.8 * t)
            + 0.14 * np.sin(3.0 * ph) * np.exp(-5.5 * t)
            + 0.08 * np.sin(4.0 * ph) * np.exp(-9.0 * t)
        )
        tone_r = (
            1.00 * np.sin(ph - mod)
            + 0.32 * np.sin(2.0 * ph - mod) * np.exp(-2.8 * t)
            + 0.14 * np.sin(3.0 * ph) * np.exp(-5.5 * t)
            + 0.08 * np.sin(4.0 * ph) * np.exp(-9.0 * t)
        )
        l_ch += tone
        r_ch += tone_r

    stereo = np.column_stack((l_ch, r_ch)) / max(1, len(notes))
    env = np.ones(n)
    fi_n = min(n, max(1, int(SR * fi)))
    fo_n = min(n, max(1, int(SR * fo)))
    env[:fi_n] = np.linspace(0, 1, fi_n)
    env[-fo_n:] *= np.linspace(1, 0, fo_n)
    decay = np.exp(-0.9 * t)
    return stereo * (env * decay * vel)[:, None]


def synth_wood_pluck(note: str, dur: float = 0.75, vel: float = 0.55, pan: float = 0.0) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = (
        1.0 * np.sin(2 * np.pi * f * t) * np.exp(-5.0 * t)
        + 0.45 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-10.0 * t)
        + 0.20 * np.sin(2 * np.pi * 3.98 * f * t) * np.exp(-18.0 * t)
    )
    attack = np.minimum(1.0, t / 0.004)
    tail = np.linspace(1, 0, min(n, int(SR * 0.03)))
    sig[-len(tail) :] *= tail
    return pan_stereo(sig * attack * vel, pan)


def synth_air_pad(notes: list[str], dur: float, vel: float = 0.25, fi: float = 0.7, fo: float = 0.9) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros((n, 2))
    for i, note in enumerate(notes):
        f = note_to_hz(note)
        lfo = 1.0 + 0.0015 * np.sin(2 * np.pi * (0.25 + 0.07 * i) * t)
        ph = 2 * np.pi * f * lfo * t
        mod = 0.28 * np.sin(2 * np.pi * (0.32 + 0.06 * i) * t)
        s1 = np.sin(ph + mod) + 0.25 * np.sin(2 * ph + mod)
        s2 = np.sin(ph - mod) + 0.25 * np.sin(2 * ph - mod)
        out[:, 0] += s1
        out[:, 1] += s2
    out /= max(1, len(notes))
    sos = signal.butter(2, 2100.0, btype="low", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos, out[:, 0])
    out[:, 1] = signal.sosfilt(sos, out[:, 1])
    env = np.ones(n)
    fi_n = min(n, max(1, int(SR * fi)))
    fo_n = min(n, max(1, int(SR * fo)))
    env[:fi_n] = np.sin(np.linspace(0, np.pi / 2, fi_n))
    env[-fo_n:] *= np.cos(np.linspace(0, np.pi / 2, fo_n))
    return out * (env * vel)[:, None]


def synth_round_sub(note: str, dur: float, vel: float = 0.65) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = 0.85 * np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * 2.0 * f * t)
    env = np.ones(n)
    att = min(n, int(SR * 0.015))
    rel = min(n, int(SR * 0.08))
    env[:att] = np.linspace(0, 1, att)
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * env * vel * np.exp(-0.5 * t), 0.0)


def synth_soft_kick(vel: float = 0.72) -> np.ndarray:
    dur = 0.24
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 48.0 + 75.0 * np.exp(-38.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-11.0 * t) * np.minimum(1.0, t / 0.003)
    rel = min(n, max(1, int(SR * 0.025)))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, 0.0)


def synth_rim_click(vel: float = 0.35, pan: float = 0.18) -> np.ndarray:
    dur = 0.06
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    sig = (
        np.sin(2 * np.pi * 880.0 * t) * np.exp(-95.0 * t)
        + 0.6 * np.sin(2 * np.pi * 1420.0 * t) * np.exp(-130.0 * t)
    )
    return pan_stereo(sig * vel, pan)


def synth_brush_hat(vel: float = 0.18, pan: float = -0.22, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(11)
    dur = 0.055
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-75.0 * t)
    sos = signal.butter(2, [4500.0, 11000.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, noise)
    att = min(n, max(1, int(SR * 0.002)))
    rel = min(n, max(1, int(SR * 0.005)))
    sig[:att] *= np.linspace(0.0, 1.0, att)
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, pan)


def synth_air_whoosh(dur: float = 2.0, vel: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(99)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise_m = rng.standard_normal(n)
    noise_s = rng.standard_normal(n)
    env = np.sin(np.pi * t / dur) ** 1.6
    # Dual sweep: warm low-mid + airy shimmer
    sos_lo = signal.butter(2, [220.0, 1100.0], btype="band", fs=SR, output="sos")
    sos_hi = signal.butter(2, [1800.0, 5200.0], btype="band", fs=SR, output="sos")
    lo_m = signal.sosfilt(sos_lo, noise_m)
    hi_m = signal.sosfilt(sos_hi, noise_m)
    lo_s = signal.sosfilt(sos_lo, noise_s)
    hi_s = signal.sosfilt(sos_hi, noise_s)
    sweep = np.clip((t / dur) * 1.4 - 0.2, 0.0, 1.0)
    mid = (lo_m * (1.0 - 0.5 * sweep) + hi_m * sweep * 0.7) * env * vel
    side = (lo_s * (1.0 - 0.5 * sweep) + hi_s * sweep * 0.7) * env * vel
    return np.column_stack((mid + 0.35 * side, mid - 0.35 * side))


# ==============================================================================
# PROGRESSION & TRACK BUILDERS
# ==============================================================================
CHORDS = [
    (["Ab3", "C4", "Eb4", "G4", "Bb4"], "Ab1"),   # Abmaj9
    (["F3", "Ab3", "C4", "Eb4", "G4"], "F1"),     # Fm9
    (["Db3", "F3", "Ab3", "C4", "Eb4"], "Db2"),   # Dbmaj9
    (["Eb3", "G3", "Bb3", "C4", "F4"], "Eb2"),    # Eb6/9
]


def save_raw(name: str, audio: np.ndarray):
    os.makedirs(RAW_DIR, exist_ok=True)
    sos_hp = signal.butter(2, 36.0, btype="high", fs=SR, output="sos")
    if "loop" in name:
        n = len(audio)
        doubled = np.vstack((audio, audio))
        audio = np.column_stack((
            signal.sosfilt(sos_hp, doubled[:, 0])[n:],
            signal.sosfilt(sos_hp, doubled[:, 1])[n:],
        ))
    else:
        audio = np.column_stack((
            signal.sosfilt(sos_hp, audio[:, 0]),
            signal.sosfilt(sos_hp, audio[:, 1]),
        ))
    peak = np.max(np.abs(audio))
    if peak > 0:
        x = audio / peak
        abs_x = np.abs(x)
        peak_soft = np.where(
            abs_x > 0.72,
            np.sign(x) * (0.72 + 0.28 * np.tanh((abs_x - 0.72) / 0.28)),
            x,
        )
        audio = peak_soft * min(peak, 0.92)
    path = os.path.join(RAW_DIR, name)
    wavfile.write(path, SR, audio.astype(np.float32))
    return path


def build_logo():
    dur = 5.0
    buf = np.zeros((int(SR * dur), 2))
    add_stereo(buf, synth_soft_kick(0.65), 0.05)
    add_stereo(buf, synth_round_sub("Ab1", 2.8, 0.60), 0.05)
    add_stereo(buf, synth_crystal_keys(["Ab3", "C4", "Eb4", "G4", "Bb4"], 3.8, 0.50), 0.08)
    add_stereo(buf, synth_air_pad(["Ab3", "Eb4", "Bb4"], 4.2, 0.26, fi=0.2, fo=1.6), 0.10)
    motif = [("Eb5", 0.12, -0.25), ("G5", 0.34, 0.20), ("Ab5", 0.56, -0.10), ("Bb5", 0.82, 0.15)]
    for note, ts, pan in motif:
        add_stereo(buf, synth_wood_pluck(note, 1.4, 0.55, pan), ts)
    buf = apply_reverb(buf, wet=0.26, ir_dur=1.6, lpf_hz=4800.0)
    save_raw("00-logo-vibloner.wav", buf)


def build_intro():
    bpm = 104.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 7.0 * bar  # ~16.15s
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(101)

    for b in range(7):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_crystal_keys(chord, bar * 0.96, 0.44), t0)
        add_stereo(buf, synth_air_pad(chord[:3], bar * 1.05, 0.20, fi=0.25, fo=0.5), t0)
        add_stereo(buf, synth_round_sub(bass, bar * 0.9, 0.58), t0)
        add_stereo(buf, synth_soft_kick(0.66), t0)
        add_stereo(buf, synth_soft_kick(0.55), t0 + 2 * beat)
        add_stereo(buf, synth_rim_click(0.32, 0.2), t0 + beat)
        add_stereo(buf, synth_rim_click(0.32, 0.2), t0 + 3 * beat)
        for s in range(8):
            add_stereo(buf, synth_brush_hat(0.14 if s % 2 == 0 else 0.08, -0.2, rng), t0 + s * (beat / 2))

        arp = [chord[0], chord[2], chord[3], chord[4]]
        for idx, n_name in enumerate(arp):
            note_up = re.sub(r"(\d)", lambda m: str(int(m.group(1)) + 1), n_name)
            add_stereo(buf, synth_wood_pluck(note_up, 0.65, 0.35, -0.3 + 0.2 * idx), t0 + idx * beat + 0.5 * beat)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.2)
    fo = int(SR * 1.2)
    buf[-fo:] *= np.linspace(1, 0, fo)[:, None]
    save_raw("01-intro-tutorial.wav", buf)


def build_fondo_coding_focus():
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 24  # 60.0s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(202)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_air_pad(chord[:4], bar * 1.04, 0.26, fi=0.4, fo=0.6), t0, loop_wrap=True)
        add_stereo(buf, synth_round_sub(bass, bar * 0.85, 0.36), t0, loop_wrap=True)
        # Subtle minimal pulse so voice stays 100% clear
        add_stereo(buf, synth_soft_kick(0.45), t0, loop_wrap=True)
        add_stereo(buf, synth_rim_click(0.20, 0.25), t0 + 2 * beat, loop_wrap=True)
        for s in range(4):
            add_stereo(buf, synth_brush_hat(0.09, -0.25, rng), t0 + (s + 0.5) * beat, loop_wrap=True)

        # Gentle studio pluck pattern every bar
        add_stereo(buf, synth_wood_pluck(chord[2], 0.8, 0.31, -0.28), t0 + 0.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_wood_pluck(chord[3], 0.8, 0.29, 0.28), t0 + 2.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.20, ir_dur=1.2, lpf_hz=3200.0, loop=True)
    save_raw("02-fondo-coding-focus-loop.wav", buf)


def build_fondo_podcast():
    bpm = 80.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 20  # 60.0s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_crystal_keys(chord[:4], bar * 0.98, 0.44, fi=0.05, fo=0.5), t0, loop_wrap=True)
        add_stereo(buf, synth_air_pad(chord[:3], bar * 1.05, 0.21, fi=0.5, fo=0.7), t0, loop_wrap=True)
        add_stereo(buf, synth_round_sub(bass, bar * 0.9, 0.33), t0, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.4, lpf_hz=3000.0, loop=True)
    save_raw("03-fondo-podcast-charla-loop.wav", buf)


def build_espera_creative_studio():
    bpm = 108.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 16  # 35.56s exact 16-bar loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(303)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_crystal_keys(chord, bar * 0.92, 0.38), t0, loop_wrap=True)
        add_stereo(buf, synth_air_pad(chord[:3], bar * 1.04, 0.18, fi=0.3, fo=0.5), t0, loop_wrap=True)
        add_stereo(buf, synth_round_sub(bass, 1.5 * beat, 0.56), t0, loop_wrap=True)
        add_stereo(buf, synth_round_sub(bass, 1.5 * beat, 0.48), t0 + 2.5 * beat, loop_wrap=True)

        for bt in range(4):
            add_stereo(buf, synth_soft_kick(0.62), t0 + bt * beat, loop_wrap=True)
            add_stereo(buf, synth_brush_hat(0.16, -0.2, rng), t0 + (bt + 0.5) * beat, loop_wrap=True)
        add_stereo(buf, synth_rim_click(0.30, 0.22), t0 + beat, loop_wrap=True)
        add_stereo(buf, synth_rim_click(0.30, 0.22), t0 + 3 * beat, loop_wrap=True)

        # Catchy maker marimba/pluck hook
        hook = [(chord[2], 0.0, -0.25), (chord[4], 0.75, 0.25), (chord[3], 1.5, -0.15), (chord[4], 2.5, 0.2), (chord[2], 3.25, -0.2)]
        for n_name, ofs, pan in hook:
            add_stereo(buf, synth_wood_pluck(n_name, 0.55, 0.40, pan), t0 + ofs * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.2, loop=True)
    save_raw("04-espera-creative-studio-loop.wav", buf)


def build_espera_deep_work():
    bpm = 84.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 12  # 34.29s exact 12-bar loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(404)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_crystal_keys(chord, bar * 0.96, 0.46), t0, loop_wrap=True)
        add_stereo(buf, synth_round_sub(bass, bar * 0.90, 0.37), t0, loop_wrap=True)
        add_stereo(buf, synth_soft_kick(0.46), t0, loop_wrap=True)
        add_stereo(buf, synth_soft_kick(0.36), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_rim_click(0.24, 0.18), t0 + beat, loop_wrap=True)
        add_stereo(buf, synth_rim_click(0.24, 0.18), t0 + 3 * beat, loop_wrap=True)
        for s in range(8):
            add_stereo(buf, synth_brush_hat(0.11 if s % 2 == 0 else 0.06, -0.22, rng), t0 + s * 0.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.24, ir_dur=1.4, lpf_hz=3500.0, loop=True)
    save_raw("05-espera-deep-work-lofi-loop.wav", buf)


def build_sfx_and_outro():
    # 06 Transicion capitulo
    w = synth_air_whoosh(2.2, 0.62)
    add_stereo(w, synth_wood_pluck("Eb5", 1.1, 0.45, -0.2), 0.75)
    add_stereo(w, synth_wood_pluck("Ab5", 1.2, 0.48, 0.2), 0.92)
    w_rev = apply_reverb(w, wet=0.24, ir_dur=1.0)
    fo_w = min(len(w_rev), int(SR * 0.25))
    w_rev[-fo_w:] *= np.cos(np.linspace(0, np.pi / 2, fo_w))[:, None]
    save_raw("06-transicion-capitulo.wav", w_rev)

    # 07 Terminal comando OK
    ok = np.zeros((int(SR * 1.0), 2))
    add_stereo(ok, synth_wood_pluck("Eb5", 0.35, 0.52, -0.1), 0.02)
    add_stereo(ok, synth_wood_pluck("Ab5", 0.65, 0.60, 0.1), 0.11)
    ok_rev = apply_reverb(ok, wet=0.16, ir_dur=0.6)
    fo_ok = min(len(ok_rev), int(SR * 0.12))
    ok_rev[-fo_ok:] *= np.cos(np.linspace(0, np.pi / 2, fo_ok))[:, None]
    save_raw("07-terminal-comando-ok.wav", ok_rev)

    # 08 UI tip destacado
    tip = np.zeros((int(SR * 1.3), 2))
    add_stereo(tip, synth_crystal_keys(["Ab4", "C5", "Eb5", "G5"], 1.1, 0.50, fi=0.01, fo=0.5), 0.02)
    add_stereo(tip, synth_wood_pluck("Bb5", 0.8, 0.45, 0.22), 0.14)
    tip_rev = apply_reverb(tip, wet=0.22, ir_dur=0.8)
    fo_tip = min(len(tip_rev), int(SR * 0.15))
    tip_rev[-fo_tip:] *= np.cos(np.linspace(0, np.pi / 2, fo_tip))[:, None]
    save_raw("08-ui-tip-destacado.wav", tip_rev)

    # 09 Alerta pregunta live
    al = np.zeros((int(SR * 1.5), 2))
    add_stereo(al, synth_wood_pluck("C5", 0.45, 0.52, -0.2), 0.02)
    add_stereo(al, synth_wood_pluck("Eb5", 0.45, 0.52, 0.2), 0.14)
    add_stereo(al, synth_wood_pluck("G5", 0.90, 0.58, 0.0), 0.26)
    save_raw("09-alerta-pregunta-live.wav", apply_reverb(al, wet=0.22, ir_dur=0.9))

    # 10 Outro Vibloner
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 5.5 * bar  # ~13.75s
    outro = np.zeros((int(SR * dur), 2))
    for b in range(4):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(outro, synth_crystal_keys(chord, bar * 0.98, 0.44), t0)
        add_stereo(outro, synth_air_pad(chord[:3], bar * 1.05, 0.20, fi=0.2, fo=0.6), t0)
        add_stereo(outro, synth_round_sub(bass, bar * 0.9, 0.54), t0)
    # Final resolving Abmaj9 chord
    add_stereo(outro, synth_crystal_keys(["Ab3", "C4", "Eb4", "G4", "Bb4"], 3.5, 0.48, fi=0.05, fo=2.2), 4 * bar)
    add_stereo(outro, synth_wood_pluck("Eb5", 1.2, 0.48, -0.15), 4 * bar + 0.1)
    add_stereo(outro, synth_wood_pluck("Ab5", 1.8, 0.52, 0.15), 4 * bar + 0.35)
    outro = apply_reverb(outro, wet=0.26, ir_dur=1.5)
    save_raw("10-outro-vibloner.wav", outro)


def master_and_verify_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.endswith(".wav"):
            continue
        in_path = os.path.join(RAW_DIR, fname)
        out_path = os.path.join(OUT_DIR, fname)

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
        print(f"OK {fname}: dur={float(st['duration']):.2f}s | I={lufs} LUFS | TP={tp} dBFS | clips=0")

    shutil.rmtree(RAW_DIR, ignore_errors=True)


if __name__ == "__main__":
    print("Generando identidades sonoras de VIBLONER...")
    build_logo()
    build_intro()
    build_fondo_coding_focus()
    build_fondo_podcast()
    build_espera_creative_studio()
    build_espera_deep_work()
    build_sfx_and_outro()
    print("Masterizando y verificando a 48 kHz / 24-bit...")
    master_and_verify_all()
