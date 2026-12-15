#!/usr/bin/env python3
"""
Daury DiCaprio Personal Brand & "El Taller" Sonic Identity Generator & 2-Pass Master.
Key: E Major / C# minor (Emaj9 - C#m9 - Amaj9 - B6) | Signature Tempo: 107 BPM.
Palette: Warm Rhodes (stereo tremolo), round fingered bass, clean guitar stabs, tight studio drums, warm lead chime.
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
RAW_DIR = os.path.join(ROOT, "scripts", "raw_dd")
OUT_DIR = os.path.join(ROOT, "projects", "01-daury-dicaprio")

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


def apply_reverb(stereo: np.ndarray, wet: float = 0.19, ir_dur: float = 1.15, lpf_hz: float = 3800.0, loop: bool = False) -> np.ndarray:
    rng = np.random.default_rng(808)
    ir_len = int(SR * ir_dur)
    t = np.linspace(0, ir_dur, ir_len, endpoint=False)
    decay = np.exp(-5.4 * t / ir_dur)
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
# DAURY DICAPRIO SIGNATURE INSTRUMENTS (CHILL-FUNK / RHODES / STUDIO)
# ==============================================================================
def rhodes_chord(notes: list[str], dur: float, vel: float = 0.45, tremolo_hz: float = 3.2) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros((n, 2))
    for i, note in enumerate(notes):
        f0 = note_to_hz(note)
        body = (
            1.00 * np.sin(2 * np.pi * f0 * t) * np.exp(-0.85 * t)
            + 0.28 * np.sin(2 * np.pi * 2.0 * f0 * t + 0.2) * np.exp(-1.6 * t)
            + 0.08 * np.sin(2 * np.pi * 3.0 * f0 * t) * np.exp(-2.8 * t)
        )
        tine = (
            0.20 * np.sin(2 * np.pi * 7.0 * f0 * t) * np.exp(-15.0 * t)
            + 0.12 * np.sin(2 * np.pi * 4.0 * f0 * t) * np.exp(-10.0 * t)
        )
        pan = -0.25 + 0.5 * (i / max(1, len(notes) - 1))
        out += pan_stereo(body + tine, pan)

    out /= max(1, len(notes))
    sos = signal.butter(2, 3600.0, btype="low", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos, out[:, 0])
    out[:, 1] = signal.sosfilt(sos, out[:, 1])

    # Stereo Rhodes tremolo
    trem_l = 1.0 - 0.16 * (0.5 + 0.5 * np.sin(2 * np.pi * tremolo_hz * t))
    trem_r = 1.0 - 0.16 * (0.5 + 0.5 * np.sin(2 * np.pi * tremolo_hz * t + np.pi))
    out[:, 0] *= trem_l
    out[:, 1] *= trem_r

    atk = min(n, int(0.006 * SR))
    rel = min(n, int(0.18 * SR))
    env = np.ones(n)
    env[:atk] = np.linspace(0, 1, atk)
    env[-rel:] *= np.linspace(1, 0, rel)
    return out * (env * vel)[:, None]


def guitar_stab(notes: list[str], dur: float = 0.28, vel: float = 0.36, pan: float = 0.32) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    sig = np.zeros(n)
    for note in notes:
        f = note_to_hz(note)
        sig += (
            0.9 * np.sin(2 * np.pi * f * t)
            + 0.45 * np.sin(2 * np.pi * 2 * f * t)
            + 0.25 * np.sin(2 * np.pi * 3 * f * t)
            + 0.12 * np.sin(2 * np.pi * 4 * f * t)
        )
    sig /= max(1, len(notes))
    sos = signal.butter(2, [450.0, 4200.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)
    env = np.minimum(1.0, t / 0.003) * np.exp(-12.0 * t)
    return pan_stereo(sig * env * vel, pan)


def fingered_bass(note: str, dur: float, vel: float = 0.65) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = (
        0.72 * np.sin(2 * np.pi * f * t)
        + 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-2.5 * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-6.0 * t)
    )
    sos = signal.butter(2, 950.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)
    atk = min(n, int(0.010 * SR))
    rel = min(n, int(0.05 * SR))
    env = np.ones(n)
    env[:atk] = np.linspace(0, 1, atk)
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * env * vel, 0.0)


def studio_kick(vel: float = 0.72) -> np.ndarray:
    dur = 0.22
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 50.0 + 82.0 * np.exp(-40.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-12.0 * t) * np.minimum(1.0, t / 0.002)
    rel = min(n, int(0.025 * SR))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, 0.0)


def tight_snare(vel: float = 0.44, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(17)
    dur = 0.14
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    body = np.sin(2 * np.pi * 195.0 * t) * np.exp(-28.0 * t)
    noise = rng.standard_normal(n) * np.exp(-24.0 * t)
    sos = signal.butter(2, [1200.0, 6500.0], btype="band", fs=SR, output="sos")
    snap = signal.sosfilt(sos, noise)
    sig = (0.5 * body + 0.65 * snap) * np.minimum(1.0, t / 0.002)
    rel = min(n, int(0.005 * SR))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, 0.05)


def crisp_hat(vel: float = 0.20, pan: float = -0.22, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(23)
    dur = 0.05
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-80.0 * t)
    sos = signal.butter(2, [5200.0, 11500.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, noise) * np.minimum(1.0, t / 0.002)
    rel = min(n, int(0.005 * SR))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, pan)


def warm_bell(note: str, dur: float = 1.2, vel: float = 0.48, pan: float = 0.0) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = (
        1.0 * np.sin(2 * np.pi * f * t) * np.exp(-3.2 * t)
        + 0.35 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-7.5 * t)
        + 0.14 * np.sin(2 * np.pi * 3.0 * f * t) * np.exp(-12.0 * t)
    )
    sig *= np.minimum(1.0, t / 0.004)
    return pan_stereo(sig * vel, pan)


def smooth_whoosh(dur: float = 2.0, vel: float = 0.50) -> np.ndarray:
    rng = np.random.default_rng(55)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.sin(np.pi * t / dur) ** 1.5
    sos = signal.butter(2, [350.0, 3200.0], btype="band", fs=SR, output="sos")
    mid = signal.sosfilt(sos, rng.standard_normal(n))
    side = signal.sosfilt(sos, rng.standard_normal(n))
    mid -= np.mean(mid)
    side -= np.mean(side)
    left = (mid + 0.35 * side) * env * vel
    right = (mid - 0.35 * side) * env * vel
    return np.column_stack((left, right))


# ==============================================================================
# PROGRESSION: E MAJOR (Emaj9 -> C#m9 -> Amaj9 -> B6)
# ==============================================================================
CHORDS = [
    (["E3", "G#3", "B3", "D#4", "F#4"], "E2"),   # Emaj9
    (["C#3", "E3", "G#3", "B3", "D#4"], "C#2"), # C#m9
    (["A2", "C#3", "E3", "G#3", "B3"], "A1"),   # Amaj9
    (["B2", "D#3", "F#3", "G#3", "C#4"], "B1"), # B6/9
]


def save_raw(name: str, audio: np.ndarray):
    os.makedirs(RAW_DIR, exist_ok=True)
    sos = signal.butter(2, 36.0, btype="high", fs=SR, output="sos")
    if "loop" in name:
        n = len(audio)
        tripled = np.vstack((audio, audio, audio))
        audio = np.column_stack((
            signal.sosfiltfilt(sos, tripled[:, 0])[n : 2 * n],
            signal.sosfiltfilt(sos, tripled[:, 1])[n : 2 * n],
        ))
    else:
        audio = np.column_stack((
            signal.sosfiltfilt(sos, audio[:, 0]),
            signal.sosfiltfilt(sos, audio[:, 1]),
        ))
    peak = np.max(np.abs(audio))
    if peak > 0.95:
        audio = audio * (0.92 / peak)
    path = os.path.join(RAW_DIR, name)
    wavfile.write(path, SR, audio.astype(np.float32))


def build_logo():
    dur = 5.0
    buf = np.zeros((int(SR * dur), 2))
    add_stereo(buf, studio_kick(0.68), 0.05)
    add_stereo(buf, fingered_bass("E2", 2.6, 0.62), 0.05)
    add_stereo(buf, rhodes_chord(CHORDS[0][0], 3.8, 0.52), 0.06)
    add_stereo(buf, guitar_stab(["G#4", "B4", "D#5"], 0.35, 0.36, 0.28), 0.14)
    motif = [("B4", 0.10, -0.2), ("D#5", 0.30, 0.15), ("E5", 0.50, -0.1), ("F#5", 0.72, 0.2)]
    for note, ts, pan in motif:
        add_stereo(buf, warm_bell(note, 1.4, 0.45, pan), ts)
    save_raw("00-logo-daury-dicaprio.wav", apply_reverb(buf, wet=0.22, ir_dur=1.4))


def build_intro_el_taller():
    bpm = 107.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 8
    dur = bars * bar  # ~17.94s
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(111)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, rhodes_chord(chord, bar * 0.94, 0.72), t0)
        add_stereo(buf, fingered_bass(bass, 1.6 * beat, 0.34), t0)
        add_stereo(buf, fingered_bass(bass, 1.2 * beat, 0.31), t0 + 2.5 * beat)
        add_stereo(buf, guitar_stab(chord[2:], 0.24, 0.46, 0.32), t0 + 1.5 * beat)
        add_stereo(buf, guitar_stab(chord[2:], 0.22, 0.42, -0.30), t0 + 3.5 * beat)

        add_stereo(buf, studio_kick(0.28), t0)
        add_stereo(buf, studio_kick(0.24), t0 + 2.5 * beat)
        add_stereo(buf, tight_snare(0.42, rng), t0 + beat)
        add_stereo(buf, tight_snare(0.42, rng), t0 + 3 * beat)
        for s in range(8):
            add_stereo(buf, crisp_hat(0.18 if s % 2 == 0 else 0.10, -0.22, rng), t0 + s * 0.5 * beat)

    buf = apply_reverb(buf, wet=0.19, ir_dur=1.1)
    fo = int(SR * 1.2)
    buf[-fo:] *= np.linspace(1, 0, fo)[:, None]
    save_raw("01-intro-el-taller.wav", buf)


def build_fondo_taller():
    bpm = 107.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 16  # 35.89s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(222)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, rhodes_chord(chord, bar * 0.95, 0.70), t0, loop_wrap=True)
        add_stereo(buf, fingered_bass(bass, bar * 0.85, 0.26), t0, loop_wrap=True)
        add_stereo(buf, studio_kick(0.21), t0, loop_wrap=True)
        add_stereo(buf, studio_kick(0.17), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, crisp_hat(0.10, -0.22, rng), t0 + beat, loop_wrap=True)
        add_stereo(buf, crisp_hat(0.10, -0.22, rng), t0 + 3 * beat, loop_wrap=True)
        add_stereo(buf, guitar_stab(chord[2:], 0.20, 0.31, 0.30), t0 + 1.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.18, ir_dur=1.1, lpf_hz=3200.0, loop=True)
    save_raw("02-fondo-taller-chill-funk-loop.wav", buf)


def build_fondo_academia():
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 24  # 60.0s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, rhodes_chord(chord[:4], bar * 0.98, 0.64), t0, loop_wrap=True)
        add_stereo(buf, fingered_bass(bass, bar * 0.9, 0.26), t0, loop_wrap=True)
        add_stereo(buf, warm_bell(chord[3], 1.2, 0.27, 0.25), t0 + 2 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.3, lpf_hz=3000.0, loop=True)
    save_raw("03-fondo-academia-recursos-loop.wav", buf)


def build_espera_el_taller():
    bpm = 107.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 16  # 35.89s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(333)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, rhodes_chord(chord, bar * 0.92, 0.62), t0, loop_wrap=True)
        add_stereo(buf, fingered_bass(bass, 1.4 * beat, 0.38), t0, loop_wrap=True)
        add_stereo(buf, fingered_bass(bass, 1.2 * beat, 0.34), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, guitar_stab(chord[2:], 0.22, 0.42, 0.32), t0 + 1.5 * beat, loop_wrap=True)
        add_stereo(buf, guitar_stab(chord[2:], 0.20, 0.35, -0.32), t0 + 3.5 * beat, loop_wrap=True)

        add_stereo(buf, studio_kick(0.36), t0, loop_wrap=True)
        add_stereo(buf, studio_kick(0.30), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, tight_snare(0.40, rng), t0 + beat, loop_wrap=True)
        add_stereo(buf, tight_snare(0.40, rng), t0 + 3 * beat, loop_wrap=True)
        for s in range(16):
            add_stereo(buf, crisp_hat(0.16 if s % 2 == 0 else 0.08, -0.22, rng), t0 + s * 0.25 * beat, loop_wrap=True)

        # Signature warm bell hook
        add_stereo(buf, warm_bell(chord[4], 0.6, 0.38, -0.2), t0 + 0.5 * beat, loop_wrap=True)
        add_stereo(buf, warm_bell(chord[3], 0.6, 0.34, 0.2), t0 + 2.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.20, ir_dur=1.1, loop=True)
    save_raw("04-espera-el-taller-live-loop.wav", buf)


def build_espera_lounge():
    bpm = 84.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 12  # 34.29s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(444)

    for b in range(bars):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, rhodes_chord(chord, bar * 0.96, 0.72), t0, loop_wrap=True)
        add_stereo(buf, fingered_bass(bass, bar * 0.88, 0.25), t0, loop_wrap=True)
        add_stereo(buf, studio_kick(0.16), t0, loop_wrap=True)
        add_stereo(buf, studio_kick(0.13), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, tight_snare(0.26, rng), t0 + beat, loop_wrap=True)
        add_stereo(buf, tight_snare(0.26, rng), t0 + 3 * beat, loop_wrap=True)
        for s in range(8):
            add_stereo(buf, crisp_hat(0.12 if s % 2 == 0 else 0.06, -0.2, rng), t0 + s * 0.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.3, lpf_hz=3400.0, loop=True)
    save_raw("05-espera-brand-lounge-loop.wav", buf)


def build_sfx_and_outro():
    # 06 Transicion seccion
    w = smooth_whoosh(2.0, 0.55)
    add_stereo(w, guitar_stab(["G#4", "B4", "E5"], 0.35, 0.34, 0.25), 0.72)
    add_stereo(w, warm_bell("E5", 1.0, 0.40, -0.2), 0.85)
    save_raw("06-transicion-seccion.wav", apply_reverb(w, wet=0.22, ir_dur=1.0))

    # 07 Pleca recurso recomendado
    rec = np.zeros((int(SR * 1.3), 2))
    add_stereo(rec, warm_bell("B4", 0.55, 0.48, -0.15), 0.02)
    add_stereo(rec, warm_bell("E5", 0.90, 0.55, 0.15), 0.14)
    save_raw("07-pleca-recurso-recomendado.wav", apply_reverb(rec, wet=0.20, ir_dur=0.8))

    # 08 Alerta chat El Taller
    al = np.zeros((int(SR * 1.4), 2))
    add_stereo(al, warm_bell("G#4", 0.45, 0.48, -0.2), 0.02)
    add_stereo(al, warm_bell("B4", 0.45, 0.48, 0.2), 0.13)
    add_stereo(al, warm_bell("E5", 0.85, 0.56, 0.0), 0.24)
    save_raw("08-alerta-taller-chat.wav", apply_reverb(al, wet=0.20, ir_dur=0.85))

    # 09 Outro Daury DiCaprio
    bpm = 107.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 6.0 * bar  # ~13.46s
    outro = np.zeros((int(SR * dur), 2))
    for b in range(4):
        chord, bass = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(outro, rhodes_chord(chord, bar * 0.96, 0.62), t0)
        add_stereo(outro, fingered_bass(bass, bar * 0.90, 0.38), t0)
        add_stereo(outro, studio_kick(0.36), t0)
    add_stereo(outro, rhodes_chord(CHORDS[0][0], 3.8, 0.65), 4 * bar)
    add_stereo(outro, warm_bell("B4", 1.2, 0.52, -0.15), 4 * bar + 0.08)
    add_stereo(outro, warm_bell("E5", 1.8, 0.56, 0.15), 4 * bar + 0.30)
    outro = apply_reverb(outro, wet=0.24, ir_dur=1.4)
    save_raw("09-outro-daury-dicaprio.wav", outro)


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
    print("Generando identidades sonoras de Daury DiCaprio (El Taller)...")
    build_logo()
    build_intro_el_taller()
    build_fondo_taller()
    build_fondo_academia()
    build_espera_el_taller()
    build_espera_lounge()
    build_sfx_and_outro()
    print("Masterizando y verificando a 48 kHz / 24-bit...")
    master_and_verify_all()
