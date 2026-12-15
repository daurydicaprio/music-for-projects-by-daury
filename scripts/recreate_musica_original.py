#!/usr/bin/env python3
"""
Recreación de estudio 100% desde cero (síntesis DSP pura en Python, cero samples externos)
basada en el promedio coherente en fase de 22 ciclos completos de `musica.m4a` (3m40s).

Descubrimientos exactos del análisis de 22 ciclos (`musica.m4a`):
  1. Tempo exacto: 107.142857 BPM (4 compases = 8.960000 s = 430,080 muestras @ 48 kHz).
  2. Progresión armónica real (1 acorde por compás):
       - Compás 1: Dmaj9  (D - F# - A - C# - E)
       - Compás 2: E6/9   (E - G# - B - C# - E - G#)
       - Compás 3: F#m7   (F# - A - C# - E - F#)
       - Compás 4: C#7    (C# - E#[F] - G# - B, con #9 = E5 en 3.& y resolución E#5 -> F#5 al Dmaj9)
  3. Bolsillo rítmico exacto ("French-Touch / Nu-Disco Offbeat Pocket"):
       - Tiempos fuertes 1, 2, 3, 4 (pasos 0, 4, 8, 12): Bombo four-on-the-floor + Caja/Clap seca en 2 y 4
         con efecto sidechain/respiro sobre la armonía.
       - Contratiempos 1&, 2&, 3&, 4& (pasos 2, 6, 10, 14): Golpes principales de Piano/Wurlitzer +
         Guitarra Funk Stratocaster + Hook melódico superior + Charles disco abierto ("psshh!" largo al
         cerrar los compases 2 y 4).

Genera 4 variantes de estudio (16 compases = 35.84 s c/u, 48 kHz / 24-bit, -16 LUFS, 0 clips):
  - 06-recreacion-exacta-original-offbeat-disco-loop.wav (Clon 1:1 de estudio de musica.m4a)
  - 07-variante-fiel-rhodes-hammond-warm-loop.wav        (Variante cálida Rhodes + Hammond B3 para hablar encima)
  - 08-variante-fiel-clavinet-guitar-funk-loop.wav       (Variante energética Doble Strat + Clavinet + Poly-Synth)
  - 09-variante-fiel-nu-disco-sincopado-loop.wav         (Variante Nu-Disco con síncopa 1.0 + 2.&)
"""

import json
import os
import re
import subprocess
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
LOOP4_DUR = 8.9600
BPM = 16.0 * 60.0 / LOOP4_DUR         # 107.142857 BPM
BEAT = LOOP4_DUR / 16.0               # 0.5600 s
STEP = BEAT / 4.0                     # 0.1400 s (6,720 muestras exactas)
BAR = 4.0 * BEAT                      # 2.2400 s
NUM_BARS = 16                         # 35.8400 s
TOTAL_SAMPLES = int(round(NUM_BARS * BAR * SR))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "projects", "09-inspiracion-y-referencias")

NOTE_OFFSETS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "E#": 5, "F": 5,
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
    pan = float(np.clip(pan, -1.0, 1.0))
    angle = (pan + 1.0) * (np.pi / 4.0)
    return np.column_stack((mono * np.cos(angle), mono * np.sin(angle)))


def add_stereo_wrap(buf: np.ndarray, audio: np.ndarray, start_s: float, gain: float = 1.0) -> None:
    n = len(buf)
    idx = int(round(start_s * SR)) % n
    chunk = audio * gain
    m = min(len(chunk), n)
    first = min(m, n - idx)
    buf[idx : idx + first] += chunk[:first]
    rem = m - first
    if rem > 0:
        buf[:rem] += chunk[first : first + rem]


def apply_studio_room(stereo: np.ndarray, wet: float = 0.10, rt60: float = 0.58, lpf_hz: float = 5200.0) -> np.ndarray:
    """Reverb corta de sala de estudio (normalizada L2 en Mid/Side sobre búfer doble 2x)."""
    rng = np.random.default_rng(107)
    ir_len = int(0.75 * SR)
    t = np.arange(ir_len) / SR
    decay = np.exp(-6.9078 * t / rt60)
    mid = rng.standard_normal(ir_len) * decay
    side = rng.standard_normal(ir_len) * decay * 0.45
    for tap_ms, amp in [(13, 0.52), (22, 0.38), (33, 0.25)]:
        k = int(tap_ms * 0.001 * SR)
        if k < ir_len:
            mid[k] += amp
            side[k] += amp * (0.5 if tap_ms % 2 == 0 else -0.5)

    ir = np.column_stack((mid + side, mid - side))
    sos_bp = signal.butter(2, [195.0, lpf_hz], btype="band", fs=SR, output="sos")
    ir[:, 0] = signal.sosfilt(sos_bp, ir[:, 0])
    ir[:, 1] = signal.sosfilt(sos_bp, ir[:, 1])

    pre = int(0.010 * SR)
    ir = np.vstack((np.zeros((pre, 2)), ir[:-pre]))
    ir[:, 0] /= np.sqrt(np.sum(ir[:, 0] ** 2)) + 1e-12
    ir[:, 1] /= np.sqrt(np.sum(ir[:, 1] ** 2)) + 1e-12

    src = np.vstack((stereo, stereo))
    wl = signal.oaconvolve(src[:, 0], ir[:, 0], mode="full")[: len(src)]
    wr = signal.oaconvolve(src[:, 1], ir[:, 1], mode="full")[: len(src)]
    n = len(stereo)
    wet_sig = np.column_stack((wl[n : 2 * n], wr[n : 2 * n]))
    return stereo * (1.0 - wet * 0.30) + wet_sig * wet


def build_sidechain_curve(depth: float = 0.42) -> np.ndarray:
    """Curva de bombeo sidechain Nu-Disco / French-House suave en cada golpe de bombo (1, 2, 3, 4)."""
    beat_n = int(round(BEAT * SR))
    t_b = np.arange(beat_n) / SR
    # Cae rápido en el golpe del bombo (0..25ms) y recupera con groove hacia el contratiempo (& = 0.28s)
    duck = 1.0 - depth * np.exp(-t_b / 0.085) * (1.0 - np.exp(-t_b / 0.004))
    # Asegura continuidad en borde de beat
    duck[0] = 1.0
    n_beats = NUM_BARS * 4
    curve = np.tile(duck, n_beats)
    if len(curve) < TOTAL_SAMPLES:
        curve = np.pad(curve, (0, TOTAL_SAMPLES - len(curve)), constant_values=1.0)
    return curve[:TOTAL_SAMPLES, None]


# ==============================================================================
# INSTRUMENTOS DE ESTUDIO
# ==============================================================================
def synth_wurlitzer_ep(notes: list[str], dur: float, vel: float = 0.55, pan: float = -0.14, bright: float = 1.0) -> np.ndarray:
    """Piano eléctrico Wurlitzer/Rhodes con calidez analógica y chorus sutil."""
    total = dur + 0.12
    n = int(SR * total)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))

    for i, note in enumerate(notes):
        f = note_to_hz(note)
        ofs = int(i * 0.0035 * SR)
        rem = n - ofs
        if rem <= 80:
            continue
        tr = t[:rem]
        for det, p_off in [(0.9987, -0.10), (1.0013, 0.10)]:
            fd = f * det
            reed = (
                1.00 * np.sin(2 * np.pi * fd * tr) * np.exp(-3.0 * tr)
                + (0.48 * bright) * np.sin(2 * np.pi * 2.0005 * fd * tr) * np.exp(-5.4 * tr)
                + (0.25 * bright) * np.sin(2 * np.pi * 3.0015 * fd * tr) * np.exp(-8.8 * tr)
                + (0.12 * bright) * np.sin(2 * np.pi * 4.003 * fd * tr) * np.exp(-14.0 * tr)
                + (0.06 * bright) * np.sin(2 * np.pi * 6.008 * fd * tr) * np.exp(-24.0 * tr)
            )
            reed = np.tanh(1.20 * reed)
            out[ofs:] += pan_stereo(reed * 0.5, pan + p_off + (i - 1.5) * 0.04)

    out /= max(1.0, len(notes) ** 0.78)
    sos_hp = signal.butter(2, 165.0, btype="high", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos_hp, out[:, 0])
    out[:, 1] = signal.sosfilt(sos_hp, out[:, 1])

    atk = 1.0 - np.exp(-t / 0.0025)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.032))
    rel = np.ones(n)
    rl = min(n, int(0.022 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return out * (atk * gate * rel * vel)[:, None]


def synth_nu_disco_piano_chop(notes: list[str], dur: float, vel: float = 0.54, pan: float = 0.08, rng=None) -> np.ndarray:
    """Piano de estudio percusivo estilo French-Disco / House (acordes staccato en contratiempo)."""
    rng = rng or np.random.default_rng(41)
    total = dur + 0.09
    n = int(SR * total)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))

    hlen = min(n, int(0.009 * SR))
    ham = rng.standard_normal(hlen) * np.exp(-380.0 * t[:hlen])
    sos_h = signal.butter(2, [950.0, 3900.0], btype="band", fs=SR, output="sos")
    ham = signal.sosfilt(sos_h, ham) * 0.22

    for i, note in enumerate(notes):
        f = note_to_hz(note)
        s = np.zeros(n)
        for det in (0.9993, 1.0007):
            fd = f * det
            s += 0.5 * (
                1.00 * np.sin(2 * np.pi * fd * t) * np.exp(-5.6 * t)
                + 0.54 * np.sin(2 * np.pi * 2.0012 * fd * t) * np.exp(-8.2 * t)
                + 0.28 * np.sin(2 * np.pi * 3.0035 * fd * t) * np.exp(-11.8 * t)
                + 0.14 * np.sin(2 * np.pi * 4.0070 * fd * t) * np.exp(-16.8 * t)
                + 0.06 * np.sin(2 * np.pi * 5.0120 * fd * t) * np.exp(-23.0 * t)
            )
        s[:hlen] += ham
        out += pan_stereo(s, pan + (i - 0.5 * (len(notes) - 1)) * 0.06)

    out /= max(1.0, len(notes) ** 0.80)
    sos_bp = signal.butter(2, [230.0, 6500.0], btype="band", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos_bp, out[:, 0])
    out[:, 1] = signal.sosfilt(sos_bp, out[:, 1])

    atk = 1.0 - np.exp(-t / 0.0018)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.026))
    rel = np.ones(n)
    rl = min(n, int(0.020 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return out * (atk * gate * rel * vel)[:, None]


def synth_hammond_warm_pad(notes: list[str], dur: float, vel: float = 0.22, pan: float = -0.06) -> np.ndarray:
    """Colchón cálido de órgano soul B3 / poly-synth filtrado (pegamento de fondo)."""
    total = dur + 0.14
    n = int(SR * total)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    leslie_l = 1.0 + 0.05 * np.sin(2 * np.pi * 5.3 * t)
    leslie_r = 1.0 + 0.05 * np.cos(2 * np.pi * 5.3 * t)

    for i, note in enumerate(notes):
        f = note_to_hz(note)
        tone = (
            1.00 * np.sin(2 * np.pi * f * t + 0.007 * np.sin(2 * np.pi * 5.3 * t))
            + 0.42 * np.sin(2 * np.pi * 2.0 * f * t)
            + 0.15 * np.sin(2 * np.pi * 2.9966 * f * t)
            + 0.07 * np.sin(2 * np.pi * 4.0 * f * t)
        )
        st = pan_stereo(tone, pan + (i - 1.5) * 0.08)
        out[:, 0] += st[:, 0] * leslie_l
        out[:, 1] += st[:, 1] * leslie_r

    out /= max(1.0, len(notes) ** 0.85)
    sos_bp = signal.butter(2, [160.0, 2800.0], btype="band", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos_bp, out[:, 0])
    out[:, 1] = signal.sosfilt(sos_bp, out[:, 1])

    atk = 1.0 - np.exp(-t / 0.016)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.050))
    rel = np.ones(n)
    rl = min(n, int(0.035 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return out * (atk * gate * rel * vel)[:, None]


def synth_clavinet_funk(notes: list[str], dur: float, vel: float = 0.42, pan: float = -0.16) -> np.ndarray:
    """Hohner Clavinet D6 funk percusivo."""
    total = dur + 0.07
    n = int(SR * total)
    t = np.arange(n) / SR
    mono = np.zeros(n)
    for i, note in enumerate(notes):
        f = note_to_hz(note)
        ofs = int(i * 0.003 * SR)
        rem = n - ofs
        if rem <= 60:
            continue
        tr = t[:rem]
        s = np.zeros(rem)
        for h in range(1, 10):
            if f * h < 8800.0:
                w = (1.0 / (h ** 0.82)) * (1.25 if h in (2, 3, 5) else 0.85)
                s += w * np.sin(2 * np.pi * h * f * tr) * np.exp(-tr * (2.6 + 1.4 * h))
        mono[ofs:] += np.tanh(1.18 * s) / max(1.0, len(notes) ** 0.8)

    sos_bp = signal.butter(2, [380.0, 4700.0], btype="band", fs=SR, output="sos")
    mono = signal.sosfilt(sos_bp, mono)
    atk = 1.0 - np.exp(-t / 0.0016)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.020))
    return pan_stereo(mono * atk * gate * vel, pan)


def synth_poly_synth_brass_stab(notes: list[str], dur: float, vel: float = 0.30, pan: float = -0.20) -> np.ndarray:
    """Poly-synth analógico estilo Juno/Prophet Nu-Disco."""
    total = dur + 0.09
    n = int(SR * total)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for i, note in enumerate(notes):
        f = note_to_hz(note)
        for det, p_off in [(0.9976, -0.18), (1.0024, 0.18)]:
            fd = f * det
            saw = np.zeros(n)
            for h in range(1, 9):
                if fd * h < 7200.0:
                    saw += (1.0 / h) * np.sin(2 * np.pi * h * fd * t) * np.exp(-t * (2.2 + 2.8 * h))
            out += pan_stereo(saw * 0.5, pan + p_off + (i - 1.5) * 0.04)
    out /= max(1.0, len(notes) ** 0.8)
    sos_hp = signal.butter(2, 220.0, btype="high", fs=SR, output="sos")
    out[:, 0] = signal.sosfilt(sos_hp, out[:, 0])
    out[:, 1] = signal.sosfilt(sos_hp, out[:, 1])
    atk = 1.0 - np.exp(-t / 0.0045)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.030))
    return out * (atk * gate * vel)[:, None]


def synth_strat_funk_chop(notes: list[str], dur: float = 0.18, vel: float = 0.44, pan: float = 0.26, rng=None) -> np.ndarray:
    """Guitarra funk limpia estilo Nile Rodgers (Karplus-Strong afinado por interpolación fraccional exacta)."""
    rng = rng or np.random.default_rng(71)
    n = int(SR * (dur + 0.05))
    out = np.zeros(n)
    for i, note in enumerate(notes):
        f0 = note_to_hz(note)
        ofs = int(i * 0.005 * SR)
        rem = n - ofs
        if rem < 200:
            continue
        period = SR / f0
        N = int(np.floor(period))
        alpha = period - N
        exc = rng.standard_normal(min(rem, N + 2))
        sos_exc = signal.butter(2, min(6500.0, f0 * 9.0), btype="low", fs=SR, output="sos")
        exc = signal.sosfilt(sos_exc, exc)
        x = np.zeros(rem)
        x[: len(exc)] = exc
        g = 0.986 if f0 < 520 else 0.980
        a = np.zeros(N + 2)
        a[0] = 1.0
        a[N] = -g * (1.0 - alpha)
        a[N + 1] = -g * alpha
        s = signal.lfilter([1.0], a, x)
        out[ofs:] += s / max(1.0, len(notes) ** 0.8)

    sos = signal.butter(2, [680.0, 5800.0], btype="band", fs=SR, output="sos")
    out = signal.sosfilt(sos, out)
    out /= np.max(np.abs(out)) + 1e-9
    t = np.arange(n) / SR
    atk = 1.0 - np.exp(-t / 0.0014)
    gate = np.where(t <= dur, np.exp(-6.8 * t), np.exp(-6.8 * dur) * np.exp(-(t - dur) / 0.016))
    return pan_stereo(out * atk * gate * vel, pan)


def synth_guitar_chicka(vel: float = 0.20, pan: float = 0.28, rng=None) -> np.ndarray:
    """Rasgueo percusivo muteado ('chicka') de guitarra funk."""
    rng = rng or np.random.default_rng(73)
    dur = 0.046
    n = int(SR * dur)
    t = np.arange(n) / SR
    mono = np.zeros(n)
    for ms, g in [(0.0, 0.7), (3.0, 1.0), (6.0, 0.8)]:
        k = int(ms * 0.001 * SR)
        rem = n - k
        if rem > 0:
            mono[k:] += rng.standard_normal(rem) * np.exp(-85.0 * t[:rem]) * g
    sos = signal.butter(2, [1400.0, 5200.0], btype="band", fs=SR, output="sos")
    mono = signal.sosfilt(sos, mono)
    mono /= np.max(np.abs(mono)) + 1e-9
    atk = 1.0 - np.exp(-t / 0.0018)
    rel = np.ones(n)
    rl = min(n, int(0.005 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return pan_stereo(mono * atk * rel * vel, pan)


def synth_nu_disco_bass(note: str, dur: float, vel: float = 0.76, pop: bool = False) -> np.ndarray:
    """Bajo eléctrico Fender Jazz Nu-Disco/Funk con corte staccato limpio."""
    total = dur + 0.030
    n = int(SR * total)
    t = np.arange(n) / SR
    f = note_to_hz(note)
    h2 = 0.62 if pop else 0.46
    h3 = 0.36 if pop else 0.22
    h4 = 0.18 if pop else 0.08
    sig = (
        1.00 * np.sin(2 * np.pi * f * t)
        + h2 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-3.5 * t)
        + h3 * np.sin(2 * np.pi * 3.0 * f * t) * np.exp(-7.5 * t)
        + h4 * np.sin(2 * np.pi * 4.0 * f * t) * np.exp(-13.0 * t)
    )
    pluck = np.sin(2 * np.pi * 5.0 * f * t) * np.exp(-46.0 * t) * (0.20 if pop else 0.10)
    sig = np.tanh(1.28 * (sig + pluck))
    sos = signal.butter(2, [36.0, 1250.0 if pop else 860.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, sig)

    atk = 1.0 - np.exp(-t / 0.0038)
    gate = np.where(t <= dur, 1.0 - 0.12 * (t / max(dur, 1e-3)), np.exp(-(t - dur) / 0.013))
    rel = np.ones(n)
    rl = min(n, int(0.011 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return pan_stereo(sig * atk * np.maximum(0.0, gate) * rel * vel, 0.0)


def synth_disco_kick(vel: float = 0.80) -> np.ndarray:
    """Bombo Nu-Disco redondo, seco y con pegada clara (four-on-the-floor)."""
    dur = 0.18
    n = int(SR * dur)
    t = np.arange(n) / SR
    freq = 51.0 + 98.0 * np.exp(-58.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-16.5 * t)
    punch = np.sin(2 * np.pi * 162.0 * t) * np.exp(-54.0 * t) * 0.24
    click = np.sin(2 * np.pi * 2050.0 * t) * np.exp(-350.0 * t) * 0.19
    sig = np.tanh(1.16 * (body + punch + click)) * (1.0 - np.exp(-t / 0.0012))
    sos_hp = signal.butter(2, 34.0, btype="high", fs=SR, output="sos")
    sig = signal.sosfilt(sos_hp, sig)
    return pan_stereo(sig * vel, 0.0)


def synth_disco_snare_clap(vel: float = 0.68, rng=None) -> np.ndarray:
    """Caja seca y crujiente estilo Nu-Disco 70s + palmada corta en tiempos 2 y 4."""
    rng = rng or np.random.default_rng(81)
    dur = 0.16
    n = int(SR * dur)
    t = np.arange(n) / SR
    f_body = 204.0 + 74.0 * np.exp(-68.0 * t)
    body = np.sin(2 * np.pi * np.cumsum(f_body) / SR) * np.exp(-30.0 * t) * 0.56
    sos_w = signal.butter(2, [1350.0, 8800.0], btype="band", fs=SR, output="sos")
    wires = signal.sosfilt(sos_w, rng.standard_normal(n)) * np.exp(-25.0 * t) * 0.68
    sos_c = signal.butter(2, [1150.0, 4500.0], btype="band", fs=SR, output="sos")
    cn_l = signal.sosfilt(sos_c, rng.standard_normal(n))
    cn_r = signal.sosfilt(sos_c, rng.standard_normal(n))
    clap_l = np.zeros(n)
    clap_r = np.zeros(n)
    for ofs_ms, g in [(0.0, 0.48), (7.5, 0.68), (14.5, 0.88)]:
        k = int(ofs_ms * 0.001 * SR)
        rem = n - k
        if rem > 0:
            tk = np.arange(rem) / SR
            env_c = np.exp(-36.0 * tk) * g
            clap_l[k:] += cn_l[:rem] * env_c
            clap_r[k:] += cn_r[:rem] * env_c

    atk = 1.0 - np.exp(-t / 0.0008)
    left = (body + wires + 0.58 * clap_l) * atk * vel
    right = (body + wires + 0.58 * clap_r) * atk * vel
    return np.column_stack((left, right))


def synth_disco_hihat(vel: float = 0.24, open_dur: float = 0.0, pan: float = -0.18, rng=None) -> np.ndarray:
    """Charles disco de bronce real (cerrado en 16avos o abierto 'psshh!' en contratiempos)."""
    rng = rng or np.random.default_rng(83)
    is_open = open_dur > 0.05
    dur = open_dur if is_open else 0.044
    n = int(SR * (dur + 0.03))
    t = np.arange(n) / SR

    freqs = [3310.0, 4670.0, 5980.0, 7390.0, 8920.0, 10780.0]
    metal = np.zeros(n)
    mod = np.sin(2 * np.pi * 1870.0 * t) * 0.35
    for idx, fh in enumerate(freqs):
        metal += (0.85 ** idx) * np.sin(2 * np.pi * fh * t + mod * (idx + 1) * 0.4)
    metal /= 3.2

    air = rng.standard_normal(n)
    raw = 0.30 * metal + 0.70 * air
    lo_cut = 4800.0 if is_open else 6300.0
    sos = signal.butter(2, [lo_cut, 12500.0], btype="band", fs=SR, output="sos")
    sig = signal.sosfilt(sos, raw)

    if is_open:
        atk = 1.0 - np.exp(-t / 0.004)
        decay = np.exp(-t / (open_dur * 0.62))
        choke = np.where(t <= open_dur, 1.0, np.exp(-(t - open_dur) / 0.009))
        env = atk * decay * choke
    else:
        env = (1.0 - np.exp(-t / 0.0018)) * np.exp(-84.0 * t)

    return pan_stereo(sig * env * vel, pan)


# ==============================================================================
# PARTITURA FIEL DE 4 COMPASES DE `musica.m4a` (CONTRATIEMPOS 1&, 2&, 3&, 4&)
# ==============================================================================
BARS_SCORE = [
    # COMPÁS 1: Dmaj9 (D - F# - A - C# - E)
    {
        "pad": ["D3", "F#3", "A3", "C#4"],
        # Los 4 golpes offbeat icónicos en pasos 2 (1&), 6 (2&), 10 (3&), 14 (4&)
        "offbeats": [
            # (step, ep_voicing, piano_top_hook, gtr_voicing, dur_steps, vel)
            (2,  ["D3", "F#3", "A3", "C#4"], ["A4", "D5", "E5", "F#5"], ["A4", "D5", "F#5"], 1.85, 1.00),
            (6,  ["D3", "F#3", "A3", "C#4"], ["A4", "C#5", "F#5"],      ["A4", "C#5", "F#5"], 1.75, 0.94),
            (10, ["D3", "F#3", "A3", "C#4"], ["A4", "C#5", "E5"],       ["A4", "C#5", "E5"],  1.85, 0.96),
            (14, ["D3", "F#3", "A3", "C#4"], ["A4", "D5", "F#5"],       ["A4", "D5", "F#5"],  1.65, 0.84),
        ],
        # Adorno melódico sutil de respuesta en paso 11/12 detectado en el espectro 22x
        "grace": [(12, ["F#5", "A5"], 0.9, 0.42)],
        "bass": [
            (0,  "D2",  2.3, 0.82, False),
            (3,  "D2",  1.6, 0.70, False),
            (6,  "A2",  1.8, 0.76, True),
            (8,  "D2",  0.90, 0.76, False),
            (10, "A2",  1.7, 0.70, True),
            (12, "D2",  0.90, 0.74, False),
            (15, "D#2", 0.95, 0.70, False),
        ],
        "end_open_hat": False,
    },
    # COMPÁS 2: E6/9 (E - G# - B - C# - E - G#)
    {
        "pad": ["E3", "G#3", "B3", "F#4"],
        "offbeats": [
            (2,  ["E3", "G#3", "B3", "F#4"], ["B4", "E5", "G#5"], ["B4", "E5", "G#5"], 1.85, 1.00),
            (6,  ["E3", "G#3", "B3", "C#4"], ["B4", "E5", "G#5"], ["B4", "E5", "G#5"], 1.75, 0.94),
            (10, ["E3", "G#3", "B3", "F#4"], ["B4", "E5"],        ["B4", "E5", "G#5"], 1.85, 0.96),
            (14, ["E3", "G#3", "B3", "F#4"], ["B4", "E5", "G#5"], ["B4", "E5", "G#5"], 1.65, 0.84),
        ],
        "grace": [(12, ["E5", "G#5"], 0.9, 0.40)],
        "bass": [
            (0,  "E2",  2.3, 0.82, False),
            (3,  "E2",  1.6, 0.70, False),
            (6,  "B2",  1.8, 0.76, True),
            (8,  "E2",  0.90, 0.76, False),
            (10, "B2",  1.7, 0.70, True),
            (12, "E2",  0.90, 0.74, False),
            (15, "F2",  0.95, 0.70, False),
        ],
        "end_open_hat": True,
    },
    # COMPÁS 3: F#m9 (F# - A - C# - E - F#)
    {
        "pad": ["F#3", "A3", "C#4", "E4"],
        "offbeats": [
            (2,  ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "F#5"], ["A4", "C#5", "F#5"], 1.85, 1.00),
            (6,  ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "F#5"], ["A4", "C#5", "F#5"], 1.75, 0.94),
            (10, ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "E5"],  ["A4", "C#5", "E5"],  1.85, 0.96),
            (14, ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "E5"],  ["A4", "C#5", "E5"],  1.65, 0.84),
        ],
        "grace": [(12, ["F#5", "A5"], 0.9, 0.42)],
        "bass": [
            (0,  "F#1", 2.3, 0.84, False),
            (3,  "F#2", 1.6, 0.70, False),
            (6,  "C#2", 1.8, 0.76, True),
            (8,  "F#2", 0.90, 0.76, False),
            (10, "C#2", 1.7, 0.70, True),
            (12, "F#2", 0.90, 0.74, False),
            (15, "E2",  0.95, 0.70, False),
        ],
        "end_open_hat": False,
    },
    # COMPÁS 4: C#7 soul (C# - E#[F] - G# - B, con #9 = E5 limpio en 3& y resolución E#5 -> F#5 al Dmaj9)
    {
        "pad": ["C#3", "F3", "G#3", "B3"],
        "offbeats": [
            (2,  ["C#3", "F3", "G#3", "B3"], ["B4", "F5", "G#5"],       ["G#4", "C#5", "F5"], 1.85, 1.00),
            (6,  ["C#3", "F3", "G#3", "B3"], ["B4", "C#5", "F5", "G#5"],["G#4", "C#5", "F5"], 1.75, 0.94),
            (10, ["C#3", "G#3", "B3"],       ["B4", "E5", "G#5"],       ["G#4", "B4", "E5"],  1.85, 0.96),
            (14, ["C#3", "F3", "G#3", "B3"], ["B4", "F5", "G#5"],       ["G#4", "B4", "F5"],  1.65, 0.86),
        ],
        "grace": [(12, ["E5", "G#5"], 0.9, 0.40)],
        "bass": [
            (0,  "C#2", 2.3, 0.82, False),
            (3,  "C#2", 1.6, 0.70, False),
            (6,  "G#2", 1.8, 0.76, True),
            (8,  "C#2", 0.90, 0.76, False),
            (10, "G#2", 1.7, 0.70, True),
            (12, "C#2", 0.90, 0.74, False),
            (15, "C#2", 0.95, 0.70, False),
        ],
        "end_open_hat": True,
    },
]


def render_variant(mode: str) -> np.ndarray:
    """
    mode:
      - 'exact_offbeat': Clon 1:1 de musica.m4a (golpes offbeat 1&, 2&, 3&, 4& + bombeo sidechain French-Disco)
      - 'warm_rhodes':   Variante cálida Rhodes + Hammond B3 en bolsillo offbeat (ideal para hablar encima)
      - 'upbeat_clav':   Variante energética Doble Strat + Clavinet D6 + Poly-Synth en bolsillo offbeat
      - 'syncopated_nd': Variante Nu-Disco sincopada (golpes en 1.0 y 2.&, estilo funk-house moderno)
    """
    seeds = {"exact_offbeat": 2026, "warm_rhodes": 2027, "upbeat_clav": 2028, "syncopated_nd": 2029}
    rng = np.random.default_rng(seeds[mode])

    harm_bus = np.zeros((TOTAL_SAMPLES, 2))
    perc_amb = np.zeros((TOTAL_SAMPLES, 2))
    dry_bus  = np.zeros((TOTAL_SAMPLES, 2))

    def t_s(bar_t0: float, step_idx: int) -> float:
        sw = 0.0035 if (step_idx % 2 == 1) else 0.0
        return bar_t0 + step_idx * STEP + sw

    for b in range(NUM_BARS):
        sc = BARS_SCORE[b % 4]
        t0 = b * BAR

        # 1. Cama cálida de fondo (se mueve con el sidechain en tiempos 1, 2, 3, 4)
        pad_lvl = {"exact_offbeat": 0.16, "warm_rhodes": 0.27, "upbeat_clav": 0.12, "syncopated_nd": 0.16}[mode]
        add_stereo_wrap(harm_bus, synth_hammond_warm_pad(sc["pad"], 3.92 * BEAT, pad_lvl, -0.08), t_s(t0, 0))

        # 2. Comping armónico + Hook superior + Guitarra Stratocaster Funk
        if mode in ("exact_offbeat", "warm_rhodes", "upbeat_clav"):
            # Toque suave de entrada en Beat 1.0 solo en registro medio para anclar el cambio de acorde sin tapar el bombo
            add_stereo_wrap(harm_bus, synth_wurlitzer_ep(sc["pad"], 1.3 * STEP, 0.22, -0.14, bright=0.75), t_s(t0, 0))

            for s_idx, ep_v, hook_v, gtr_v, dur_st, v_w in sc["offbeats"]:
                if mode == "exact_offbeat":
                    add_stereo_wrap(harm_bus, synth_wurlitzer_ep(ep_v, dur_st * STEP, 0.50 * v_w, -0.16, bright=1.02), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_nu_disco_piano_chop(hook_v, dur_st * STEP, 0.54 * v_w, 0.08, rng), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_strat_funk_chop(gtr_v, 1.45 * STEP, 0.46 * v_w, 0.26, rng), t_s(t0, s_idx))

                elif mode == "warm_rhodes":
                    add_stereo_wrap(harm_bus, synth_wurlitzer_ep(ep_v, (dur_st + 0.4) * STEP, 0.54 * v_w, -0.18, bright=0.70), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_wurlitzer_ep(hook_v, (dur_st + 0.3) * STEP, 0.42 * v_w, 0.12, bright=0.82), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_strat_funk_chop(gtr_v, 1.35 * STEP, 0.30 * v_w, 0.24, rng), t_s(t0, s_idx))

                elif mode == "upbeat_clav":
                    add_stereo_wrap(harm_bus, synth_clavinet_funk(ep_v, dur_st * STEP, 0.40 * v_w, -0.18), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_poly_synth_brass_stab(hook_v, dur_st * STEP, 0.32 * v_w, -0.14), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_nu_disco_piano_chop(hook_v, 1.4 * STEP, 0.40 * v_w, 0.08, rng), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_strat_funk_chop(gtr_v, 1.45 * STEP, 0.52 * v_w, 0.28, rng), t_s(t0, s_idx))
                    add_stereo_wrap(harm_bus, synth_strat_funk_chop(gtr_v, 1.35 * STEP, 0.38 * v_w, -0.28, rng), t_s(t0, s_idx) + 0.006)

            for gs, g_notes, g_dur, g_vel in sc["grace"]:
                if mode == "warm_rhodes":
                    add_stereo_wrap(harm_bus, synth_wurlitzer_ep(g_notes, g_dur * STEP, g_vel * 0.85, 0.12, bright=0.80), t_s(t0, gs))
                else:
                    add_stereo_wrap(harm_bus, synth_nu_disco_piano_chop(g_notes, g_dur * STEP, g_vel, 0.10, rng), t_s(t0, gs))

        else:
            # Variante 09 ('syncopated_nd'): golpes sincopados en 0 (1.0), 2 (1.&), 6 (2.&), 10 (3.&), 14 (4.&)
            ob = sc["offbeats"]
            add_stereo_wrap(harm_bus, synth_wurlitzer_ep(ob[0][1], 4.8 * STEP, 0.46, -0.16, bright=1.0), t_s(t0, 0))
            add_stereo_wrap(harm_bus, synth_nu_disco_piano_chop(ob[0][2], 1.4 * STEP, 0.48, 0.08, rng), t_s(t0, 0))
            for s_idx, ep_v, hook_v, gtr_v, dur_st, v_w in ob:
                w = 1.05 if s_idx == 6 else 0.82
                add_stereo_wrap(harm_bus, synth_wurlitzer_ep(ep_v, dur_st * STEP, 0.40 * w, -0.16, bright=1.02), t_s(t0, s_idx))
                add_stereo_wrap(harm_bus, synth_nu_disco_piano_chop(hook_v, 1.4 * STEP, 0.44 * w, 0.10, rng), t_s(t0, s_idx))
                add_stereo_wrap(harm_bus, synth_strat_funk_chop(gtr_v, 1.35 * STEP, 0.42 * w, 0.26, rng), t_s(t0, s_idx))

        # Rasgueos muteados "chicka" de guitarra funk
        chk_lvl = {"exact_offbeat": 0.19, "warm_rhodes": 0.12, "upbeat_clav": 0.25, "syncopated_nd": 0.18}[mode]
        for cs, cw in [(1, 0.55), (3, 0.85), (4, 0.85), (7, 0.65), (9, 0.80), (11, 0.95), (12, 0.80), (15, 0.90)]:
            add_stereo_wrap(harm_bus, synth_guitar_chicka(chk_lvl * cw, pan=0.28, rng=rng), t_s(t0, cs))

        # 3. Bajo eléctrico Disco-Funk
        for s_idx, b_note, dur_st, b_vel, is_pop in sc["bass"]:
            add_stereo_wrap(dry_bus, synth_nu_disco_bass(b_note, dur_st * STEP, b_vel, pop=is_pop), t_s(t0, s_idx))

        # 4. Batería Nu-Disco (Four-on-the-floor + Caja/Clap en 2 y 4 + Charles abierto "psshh!")
        for ks, kv in [(0, 0.84), (4, 0.78), (8, 0.82), (12, 0.78)]:
            add_stereo_wrap(dry_bus, synth_disco_kick(kv), t_s(t0, ks))
        if sc["end_open_hat"]:
            add_stereo_wrap(dry_bus, synth_disco_kick(0.45), t_s(t0, 15))

        sn_2 = synth_disco_snare_clap(0.70, rng)
        sn_4 = synth_disco_snare_clap(0.73, rng)
        add_stereo_wrap(dry_bus,  sn_2, t_s(t0, 4),  gain=0.84)
        add_stereo_wrap(perc_amb, sn_2, t_s(t0, 4),  gain=0.20)
        add_stereo_wrap(dry_bus,  sn_4, t_s(t0, 12), gain=0.84)
        add_stereo_wrap(perc_amb, sn_4, t_s(t0, 12), gain=0.20)

        for hs in range(16):
            if sc["end_open_hat"] and hs == 14:
                oh = synth_disco_hihat(0.34, open_dur=1.88 * STEP, pan=-0.18, rng=rng)
                add_stereo_wrap(dry_bus,  oh, t_s(t0, hs), gain=0.82)
                add_stereo_wrap(perc_amb, oh, t_s(t0, hs), gain=0.24)
            elif hs in (2, 10):
                oh = synth_disco_hihat(0.26, open_dur=1.05 * STEP, pan=-0.18, rng=rng)
                add_stereo_wrap(dry_bus,  oh, t_s(t0, hs), gain=0.84)
                add_stereo_wrap(perc_amb, oh, t_s(t0, hs), gain=0.18)
            elif sc["end_open_hat"] and hs == 15:
                continue
            else:
                hv = 0.21 if (hs % 4 == 0) else (0.23 if hs in (9, 11) else (0.18 if hs % 2 == 0 else 0.13))
                add_stereo_wrap(dry_bus, synth_disco_hihat(hv, open_dur=0.0, pan=-0.18, rng=rng), t_s(t0, hs))

    # Bombeo sidechain French-Disco sobre el bus armónico para que el contratiempo (&) respire idéntico al original
    sc_depth = {"exact_offbeat": 0.44, "warm_rhodes": 0.36, "upbeat_clav": 0.42, "syncopated_nd": 0.24}[mode]
    harm_bus *= build_sidechain_curve(depth=sc_depth)

    wet_amt = {"exact_offbeat": 0.10, "warm_rhodes": 0.14, "upbeat_clav": 0.10, "syncopated_nd": 0.11}[mode]
    amb_wet = apply_studio_room(harm_bus + perc_amb, wet=wet_amt, rt60=0.58, lpf_hz=5200.0)
    mix = dry_bus + amb_wet

    # Compresión bus suave tipo cinta/SSL
    win = int(0.012 * SR)
    rms_env = np.sqrt(np.convolve(np.mean(mix ** 2, axis=1), np.ones(win) / win, mode="same") + 1e-12)
    thresh = 0.26
    gr = np.where(rms_env > thresh, (thresh / rms_env) ** 0.24, 1.0)
    mix *= gr[:, None]

    # Control de picos transparente (lookahead suave) para mantener loudnorm en modo lineal (Peak <= -1.8 dBFS)
    from scipy.ndimage import maximum_filter1d
    pk_ceil = 1.24
    pk_env = maximum_filter1d(np.max(np.abs(mix), axis=1), size=int(0.004 * SR) | 1)
    k_len = int(0.006 * SR) | 1
    ker = np.hanning(k_len + 2)[1:-1]
    ker /= np.sum(ker)
    pk_smooth = np.maximum(pk_env, np.convolve(pk_env, ker, mode="same"))
    pk_gr = np.where(pk_smooth > pk_ceil, pk_ceil / (pk_smooth + 1e-12), 1.0)
    pk_gr = np.convolve(pk_gr, ker, mode="same")
    mix *= pk_gr[:, None]

    # Limpieza subsónica en búfer doble 2x (sin salto de fase en frontera)
    sos_sub = signal.butter(2, 32.0, btype="high", fs=SR, output="sos")
    dbl = np.vstack((mix, mix))
    dbl[:, 0] = signal.sosfilt(sos_sub, dbl[:, 0])
    dbl[:, 1] = signal.sosfilt(sos_sub, dbl[:, 1])
    mix = dbl[TOTAL_SAMPLES:]

    peak = np.max(np.abs(mix))
    if peak > 0.90:
        mix *= 0.88 / peak
    return mix


def master_and_verify(stereo: np.ndarray, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".raw32.wav"
    wavfile.write(tmp_path, SR, np.clip(stereo, -1.0, 1.0).astype(np.float32))

    p1 = subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_path, "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    txt = p1.stderr
    stats = json.loads(txt[txt.rfind("{") : txt.rfind("}") + 1])

    af = (
        f"loudnorm=I=-16.0:TP=-1.5:LRA=11.0:linear=true:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_path, "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", out_path],
        capture_output=True, text=True, check=True,
    )
    os.remove(tmp_path)

    sr, data = wavfile.read(out_path)
    assert sr == 48000 and data.dtype == np.int32
    x = data.astype(np.float64) / (2 ** 31)
    peak = float(np.max(np.abs(x)))
    clips = int(np.sum(np.abs(x) >= 0.9999))
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    seam = float(np.sqrt(np.mean((x[0] - x[-1]) ** 2)))
    print(
        f"  -> OK {os.path.basename(out_path)}: dur={len(x)/sr:.2f}s | LUFS_in={stats['input_i']} -> -16.0 | "
        f"peak={20*np.log10(peak+1e-12):.2f} dBFS | clips={clips} | corr={corr:.3f} | seam={seam:.5f}"
    )


def main():
    # Limpia nombres previos de prueba si existían
    for old_name in (
        "06-recreacion-fiel-nu-disco-original-loop.wav",
        "07-recreacion-fiel-rhodes-organ-warm-loop.wav",
        "08-recreacion-fiel-funk-guitar-clav-upbeat-loop.wav",
    ):
        old_p = os.path.join(OUT_DIR, old_name)
        if os.path.exists(old_p):
            os.remove(old_p)

    variants = [
        ("exact_offbeat", "06-recreacion-exacta-original-offbeat-disco-loop.wav"),
        ("warm_rhodes",   "07-variante-fiel-rhodes-hammond-warm-loop.wav"),
        ("upbeat_clav",   "08-variante-fiel-clavinet-guitar-funk-loop.wav"),
        ("syncopated_nd", "09-variante-fiel-nu-disco-sincopado-loop.wav"),
    ]
    for mode, fname in variants:
        print(f"Synthesizing [{mode}] -> {fname} ...")
        mix = render_variant(mode)
        master_and_verify(mix, os.path.join(OUT_DIR, fname))


if __name__ == "__main__":
    main()
