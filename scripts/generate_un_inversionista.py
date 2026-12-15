#!/usr/bin/env python3
"""
Un Inversionista Sonic Identity Generator & 2-Pass Master (48 kHz / 24-bit, -16 LUFS).
Key: D minor / F Major (Dm9 - Gm9 - Bbmaj7 - A7sus4) | Tempo: 88–96 BPM.
Palette: Expressive Tenor Saxophone, Karplus-Strong Nylon Guitar, Upright Bass,
         Warm Brass Swell, Brushed Jazz/Editorial Percussion. (ZERO piano/keys).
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
RAW_DIR = os.path.join(ROOT, "scripts", "raw_ui")
OUT_DIR = os.path.join(ROOT, "projects", "03-un-inversionista")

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


def apply_reverb(stereo: np.ndarray, wet: float = 0.22, ir_dur: float = 1.25, lpf_hz: float = 3400.0, loop: bool = False) -> np.ndarray:
    rng = np.random.default_rng(303)
    ir_len = int(SR * ir_dur)
    t = np.linspace(0, ir_dur, ir_len, endpoint=False)
    decay = np.exp(-5.0 * t / ir_dur)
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
# NON-PIANO DSP INSTRUMENTS (SAXO, NYLON GUITAR, UPRIGHT BASS, BRASS, BRUSHES)
# ==============================================================================
def synth_tenor_sax(note: str, dur: float, vel: float = 0.55, pan: float = 0.12, rng=None) -> np.ndarray:
    """Expressive tenor saxophone: reed waveshaping + pitch scoop + delayed vibrato + breath."""
    rng = rng or np.random.default_rng(13)
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f0 = note_to_hz(note)

    # Subtle upward pitch scoop on attack + delayed 4.8 Hz vibrato
    scoop = 1.0 - 0.018 * np.exp(-t / 0.032)
    vib_depth = 0.0045 * np.clip((t - 0.14) / 0.25, 0.0, 1.0)
    inst_freq = f0 * scoop * (1.0 + vib_depth * np.sin(2 * np.pi * 4.8 * t))
    phase = 2 * np.pi * np.cumsum(inst_freq) / SR

    # Asymmetric reed waveform via waveshaping + odd/even partials
    raw_reed = np.tanh(1.55 * np.sin(phase) + 0.55 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase))
    # Formant-like warm low-pass + mid presence
    sos_lp = signal.butter(2, min(f0 * 4.2, 2600.0), btype="low", fs=SR, output="sos")
    body = signal.sosfilt(sos_lp, raw_reed)

    # Subtle breath air noise
    air = rng.standard_normal(n)
    sos_air = signal.butter(2, [900.0, 3200.0], btype="band", fs=SR, output="sos")
    breath = signal.sosfilt(sos_air, air) * 0.07

    env = np.ones(n)
    att = min(n, max(1, int(SR * 0.055)))
    rel = min(n, max(1, int(SR * 0.12)))
    env[:att] = np.sin(np.linspace(0, np.pi / 2, att))
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo((body + breath) * env * vel * 0.65, pan)


def synth_nylon_guitar(note: str, dur: float = 1.4, vel: float = 0.45, pan: float = -0.20, rng=None) -> np.ndarray:
    """Warm Karplus-Strong plucked nylon guitar in C via scipy.signal.lfilter."""
    rng = rng or np.random.default_rng(29)
    n = int(SR * dur)
    f0 = note_to_hz(note)
    period = SR / f0
    N = int(np.floor(period))
    frac = period - N

    # Excite delay line with warm low-passed noise burst
    x = np.zeros(n)
    burst_len = min(n, N + 4)
    burst = rng.standard_normal(burst_len)
    sos_ex = signal.butter(2, 2400.0, btype="low", fs=SR, output="sos")
    x[:burst_len] = np.tanh(signal.sosfilt(sos_ex, burst)) * 0.78

    # Feedback filter: y[n] = x[n] + g * ((1-frac)*0.5*(y[n-N]+y[n-N-1]) + frac*0.5*(y[n-N-1]+y[n-N-2]))
    g = 0.992 if f0 < 220 else 0.989
    a = np.zeros(N + 3)
    a[0] = 1.0
    a[N] = -g * 0.5 * (1.0 - frac)
    a[N + 1] = -g * 0.5
    a[N + 2] = -g * 0.5 * frac

    sig = signal.lfilter([1.0], a, x)
    sos_body = signal.butter(2, 3200.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos_body, sig)
    att = min(n, int(SR * 0.004))
    sig[:att] *= np.linspace(0, 1, att)
    rel = min(n, int(SR * 0.06))
    sig[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * vel, pan)


def synth_nylon_chord(notes: list[str], dur: float = 1.6, vel: float = 0.36, strum_s: float = 0.032, pan: float = -0.22, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(31)
    out = np.zeros((int(SR * dur), 2))
    for i, note in enumerate(notes):
        ofs = i * strum_s
        rem = dur - ofs
        if rem > 0.1:
            g = synth_nylon_guitar(note, rem, vel / np.sqrt(len(notes)), pan + (i - 1.5) * 0.06, rng)
            add_stereo(out, g, ofs)
    return out


def synth_upright_bass(note: str, dur: float, vel: float = 0.65) -> np.ndarray:
    """Woody acoustic upright bass with finger pluck transient."""
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = note_to_hz(note)
    sig = (
        0.95 * np.sin(2 * np.pi * f * t) * np.exp(-1.4 * t)
        + 0.42 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-3.6 * t)
        + 0.16 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-7.5 * t)
    )
    sos = signal.butter(2, 720.0, btype="low", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)
    att = min(n, int(SR * 0.014))
    rel = min(n, int(SR * 0.07))
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    env[-rel:] *= np.linspace(1, 0, rel)
    return pan_stereo(sig * env * vel, -0.05)


def synth_brass_swell(notes: list[str], dur: float, vel: float = 0.32, fi: float = 0.45, fo: float = 0.65) -> np.ndarray:
    """Warm ensemble brass pad (no keyboard attack)."""
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros((n, 2))
    for i, note in enumerate(notes):
        f = note_to_hz(note)
        s = (
            np.tanh(1.30 * np.sin(2 * np.pi * f * t))
            + 0.35 * np.sin(2 * np.pi * 2 * f * t)
        )
        pan = -0.3 + 0.6 * (i / max(1, len(notes) - 1))
        out += pan_stereo(s, pan)
    out /= max(1, len(notes))
    sos = signal.butter(2, 1350.0, btype="low", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos, out[:, 0])
    out[:, 1] = signal.sosfilt(sos, out[:, 1])
    env = np.ones(n)
    fi_n = min(n, max(1, int(SR * fi)))
    fo_n = min(n, max(1, int(SR * fo)))
    env[:fi_n] = np.sin(np.linspace(0, np.pi / 2, fi_n))
    env[-fo_n:] *= np.cos(np.linspace(0, np.pi / 2, fo_n))
    return out * (env * vel)[:, None]


def synth_warm_kick(vel: float = 0.62) -> np.ndarray:
    dur = 0.24
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 46.0 + 65.0 * np.exp(-34.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-10.5 * t) * np.minimum(1.0, t / 0.004)
    rel = min(n, max(1, int(SR * 0.025)))
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, 0.0)


def synth_brush_swish(vel: float = 0.24, pan: float = 0.18, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(41)
    dur = 0.14
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.sin(np.pi * t / dur) * np.exp(-12.0 * t)
    sos = signal.butter(2, [2200.0, 7500.0], btype="band", fs=SR, output="sos")
    return pan_stereo(signal.sosfilt(sos, noise) * vel, pan)


def synth_ride_tick(vel: float = 0.14, pan: float = -0.25, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(43)
    dur = 0.09
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n) * np.exp(-38.0 * t)
    sos = signal.butter(2, [4800.0, 10500.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, noise)
    att = min(n, max(1, int(SR * 0.002)))
    rel = min(n, max(1, int(SR * 0.006)))
    sig[:att] *= np.linspace(0.0, 1.0, att)
    sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return pan_stereo(sig * vel, pan)


# ==============================================================================
# PROGRESSION: D MINOR / F MAJOR (Dm9 -> Gm9 -> Bbmaj7 -> A7sus4)
# ==============================================================================
CHORDS = [
    (["D3", "F3", "A3", "C4", "E4"], "D2", "A4"),    # Dm9
    (["G3", "Bb3", "D4", "F4", "A4"], "G1", "F4"),   # Gm9
    (["Bb2", "D3", "F3", "A3", "C4"], "Bb1", "D5"),  # Bbmaj7
    (["A2", "D3", "E3", "G3", "C#4"], "A1", "E5"),   # A7sus4->A7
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
    rms = np.sqrt(np.mean(audio ** 2)) + 1e-12
    if peak > 0:
        x = audio / peak
        abs_x = np.abs(x)
        if peak > 4.5 * rms:
            thresh = 0.50
            span = 0.30
            peak_soft = np.where(
                abs_x > thresh,
                np.sign(x) * (thresh + span * np.tanh((abs_x - thresh) / span)),
                x,
            )
        else:
            peak_soft = np.where(
                abs_x > 0.75,
                np.sign(x) * (0.75 + 0.25 * np.tanh((abs_x - 0.75) / 0.25)),
                x,
            )
        audio = peak_soft * min(peak, 0.92)
    wavfile.write(os.path.join(RAW_DIR, name), SR, audio.astype(np.float32))


def build_logo():
    dur = 5.0
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(501)
    add_stereo(buf, synth_warm_kick(0.60), 0.05)
    add_stereo(buf, synth_upright_bass("D2", 2.8, 0.65), 0.05)
    add_stereo(buf, synth_nylon_chord(CHORDS[0][0], 3.8, 0.45, 0.03, -0.24, rng), 0.07)
    add_stereo(buf, synth_brass_swell(["D3", "A3", "E4"], 3.6, 0.28, fi=0.25, fo=1.4), 0.12)
    # Signature 3-note sax motif
    add_stereo(buf, synth_tenor_sax("A4", 0.42, 0.48, 0.16, rng), 0.18)
    add_stereo(buf, synth_tenor_sax("C5", 0.42, 0.48, 0.16, rng), 0.48)
    add_stereo(buf, synth_tenor_sax("E5", 1.85, 0.56, 0.14, rng), 0.78)
    save_raw("00-logo-un-inversionista.wav", apply_reverb(buf, wet=0.24, ir_dur=1.4))


def build_intro():
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 6  # 15.0s
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(502)

    for b in range(bars):
        chord, bass, sax_note = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_nylon_chord(chord, bar * 0.95, 0.40, 0.03, -0.24, rng), t0)
        add_stereo(buf, synth_brass_swell(chord[:3], bar * 1.02, 0.22, fi=0.3, fo=0.5), t0)
        add_stereo(buf, synth_upright_bass(bass, 1.8 * beat, 0.54), t0)
        add_stereo(buf, synth_upright_bass(bass, 1.5 * beat, 0.48), t0 + 2.0 * beat)
        add_stereo(buf, synth_warm_kick(0.52), t0)
        add_stereo(buf, synth_warm_kick(0.42), t0 + 2.5 * beat)
        add_stereo(buf, synth_brush_swish(0.24, 0.20, rng), t0 + beat)
        add_stereo(buf, synth_brush_swish(0.24, 0.20, rng), t0 + 3 * beat)
        for s in range(4):
            add_stereo(buf, synth_ride_tick(0.14, -0.25, rng), t0 + s * beat)
        if b % 2 == 0:
            add_stereo(buf, synth_tenor_sax(sax_note, 1.4 * beat, 0.46, 0.16, rng), t0 + 1.5 * beat)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.2)
    fo = int(SR * 1.1)
    buf[-fo:] *= np.linspace(1, 0, fo)[:, None]
    save_raw("01-intro-mercado.wav", buf)


def build_fondo_analisis_saxo():
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 24  # 60.0s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(503)

    for b in range(bars):
        chord, bass, sax_note = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_nylon_chord(chord[:4], 2.2 * beat, 0.36, 0.035, -0.25, rng), t0 + 0.012, loop_wrap=True)
        add_stereo(buf, synth_nylon_chord(chord[:4], 1.6 * beat, 0.32, 0.035, -0.22, rng), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_upright_bass(bass, 1.8 * beat, 0.30), t0, loop_wrap=True)
        add_stereo(buf, synth_upright_bass(bass, 1.4 * beat, 0.24), t0 + 2.0 * beat, loop_wrap=True)
        add_stereo(buf, synth_warm_kick(0.24), t0, loop_wrap=True)
        add_stereo(buf, synth_brush_swish(0.14, 0.22, rng), t0 + 2 * beat, loop_wrap=True)
        add_stereo(buf, synth_ride_tick(0.09, -0.26, rng), t0 + beat, loop_wrap=True)
        add_stereo(buf, synth_ride_tick(0.09, -0.26, rng), t0 + 3 * beat, loop_wrap=True)
        # Discreet warm sax breath every 4 bars so speech stays crystal clear
        if b % 4 == 1:
            add_stereo(buf, synth_tenor_sax(sax_note, 1.6 * beat, 0.38, 0.18, rng), t0 + 2.0 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.3, lpf_hz=3000.0, loop=True)
    save_raw("02-fondo-analisis-saxo-loop.wav", buf)


def build_fondo_estrategia():
    bpm = 88.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 22  # 60.0s exact loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(504)

    for b in range(bars):
        chord, bass, _ = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_brass_swell(chord[:3], bar * 1.04, 0.22, fi=0.4, fo=0.6), t0, loop_wrap=True)
        add_stereo(buf, synth_upright_bass(bass, bar * 0.88, 0.40), t0, loop_wrap=True)
        for i, n_name in enumerate(chord[:4]):
            add_stereo(buf, synth_nylon_guitar(n_name, 1.2 * beat, 0.30, -0.25 + 0.15 * i, rng), t0 + i * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.24, ir_dur=1.4, lpf_hz=2900.0, loop=True)
    save_raw("03-fondo-estrategia-lounge-loop.wav", buf)


def build_espera_wall_street_chill():
    bpm = 88.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    bars = 16  # 43.64s exact 16-bar loop
    dur = bars * bar
    buf = np.zeros((int(SR * dur), 2))
    rng = np.random.default_rng(505)

    for b in range(bars):
        chord, bass, sax_note = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(buf, synth_nylon_chord(chord, 2.0 * beat, 0.38, 0.03, -0.24, rng), t0, loop_wrap=True)
        add_stereo(buf, synth_nylon_chord(chord, 1.8 * beat, 0.30, 0.03, -0.24, rng), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_upright_bass(bass, 1.8 * beat, 0.60), t0, loop_wrap=True)
        add_stereo(buf, synth_upright_bass(bass, 1.4 * beat, 0.52), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_warm_kick(0.60), t0, loop_wrap=True)
        add_stereo(buf, synth_warm_kick(0.48), t0 + 2.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_brush_swish(0.24, 0.20, rng), t0 + beat, loop_wrap=True)
        add_stereo(buf, synth_brush_swish(0.24, 0.20, rng), t0 + 3 * beat, loop_wrap=True)
        for s in range(8):
            add_stereo(buf, synth_ride_tick(0.13 if s % 2 == 0 else 0.07, -0.24, rng), t0 + s * 0.5 * beat, loop_wrap=True)

        # Expressive sax melody
        add_stereo(buf, synth_tenor_sax(sax_note, 1.5 * beat, 0.44, 0.16, rng), t0 + 0.5 * beat, loop_wrap=True)
        add_stereo(buf, synth_tenor_sax(chord[3], 1.1 * beat, 0.38, 0.16, rng), t0 + 2.5 * beat, loop_wrap=True)

    buf = apply_reverb(buf, wet=0.22, ir_dur=1.25, loop=True)
    save_raw("04-espera-wall-street-chill-loop.wav", buf)


def build_sfx_and_outro():
    rng = np.random.default_rng(506)

    # 05 Transicion portafolio
    tr = np.zeros((int(SR * 2.0), 2))
    add_stereo(tr, synth_brush_swish(0.28, -0.2, rng), 0.10)
    add_stereo(tr, synth_nylon_chord(["D3", "F3", "A3", "E4"], 1.7, 0.42, 0.04, -0.18, rng), 0.15)
    add_stereo(tr, synth_tenor_sax("A4", 0.9, 0.45, 0.20, rng), 0.35)
    tr_rev = apply_reverb(tr, wet=0.24, ir_dur=1.0)
    fo_tr = min(len(tr_rev), int(SR * 0.15))
    tr_rev[-fo_tr:] *= np.cos(np.linspace(0, np.pi / 2, fo_tr))[:, None]
    save_raw("05-transicion-portafolio.wav", tr_rev)

    # 06 Alerta oportunidad
    al = np.zeros((int(SR * 1.3), 2))
    add_stereo(al, synth_nylon_guitar("A4", 0.7, 0.48, -0.2, rng), 0.02)
    add_stereo(al, synth_nylon_guitar("D5", 0.9, 0.52, 0.2, rng), 0.12)
    add_stereo(al, synth_tenor_sax("F5", 0.75, 0.46, 0.05, rng), 0.22)
    al_rev = apply_reverb(al, wet=0.20, ir_dur=0.8)
    fo_al = min(len(al_rev), int(SR * 0.15))
    al_rev[-fo_al:] *= np.cos(np.linspace(0, np.pi / 2, fo_al))[:, None]
    save_raw("06-alerta-oportunidad.wav", al_rev)

    # 07 Outro Un Inversionista
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 5.0 * bar  # 12.5s
    outro = np.zeros((int(SR * dur), 2))
    for b in range(4):
        chord, bass, sax_note = CHORDS[b % 4]
        t0 = b * bar
        add_stereo(outro, synth_nylon_chord(chord, bar * 0.95, 0.38, 0.03, -0.22, rng), t0)
        add_stereo(outro, synth_brass_swell(chord[:3], bar * 1.02, 0.22, fi=0.25, fo=0.5), t0)
        add_stereo(outro, synth_upright_bass(bass, bar * 0.88, 0.55), t0)
    add_stereo(outro, synth_nylon_chord(CHORDS[0][0], 2.4, 0.44, 0.03, -0.2, rng), 4 * bar)
    add_stereo(outro, synth_tenor_sax("A4", 0.8, 0.48, 0.15, rng), 4 * bar + 0.1)
    add_stereo(outro, synth_tenor_sax("D5", 1.8, 0.54, 0.15, rng), 4 * bar + 0.55)
    outro = apply_reverb(outro, wet=0.25, ir_dur=1.4)
    fo = min(len(outro), int(SR * 1.2))
    outro[-fo:] *= np.cos(np.linspace(0, np.pi / 2, fo))[:, None]
    save_raw("07-outro-un-inversionista.wav", outro)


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
    print("Generando identidades sonoras de Un Inversionista (saxo, guitarra nylon, contrabajo)...")
    build_logo()
    build_intro()
    build_fondo_analisis_saxo()
    build_fondo_estrategia()
    build_espera_wall_street_chill()
    build_sfx_and_outro()
    print("Masterizando y verificando a 48 kHz / 24-bit...")
    master_and_verify_all()
