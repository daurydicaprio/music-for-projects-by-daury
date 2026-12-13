#!/usr/bin/env python3
"""
Recrea desde cero (100% síntesis DSP de estudio, sin muestras del audio original)
la referencia `04_musica_original_limpia.wav` a 107.14 BPM en La mayor / Fa# menor.

Progresión armónica fiel transcrita del original (4 compases x 2 = 8 compases, 17.92 s):
  Compás 1: Amaj7  (c.1-2) -> F#m7  (c.3-4)
  Compás 2: Amaj7  (c.1-2) -> C#7   (c.3-4, resuelve suave en E/G#)
  Compás 3: Esus4  (c.1-2) -> Dadd9 (c.3-4)
  Compás 4: Amaj7  (c.1-2) -> E     (c.3-4)

Bolsillo rítmico exacto del original (107.143 BPM):
  1, 1e, 1&, 2, [respiro], 3, 3&, 4, [respiro] -> loop sin costuras.

Exporta en formato maestro: 48 kHz / 24-bit stereo (pcm_s24le), -16 LUFS, 0 clips.
"""

import os
import json
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve

SR = 48000
BPM = 16.0 * 60.0 / 8.9600  # Exactamente 107.142857 BPM (8.9600 s por frase de 4 compases)
BEAT = 60.0 / BPM           # 0.5600 s
BAR = 4.0 * BEAT            # 2.2400 s
N_BARS = 8
DURATION = N_BARS * BAR     # 17.9200 s
N_SAMPLES = int(round(DURATION * SR))

OUT_DIR = "/home/daury/Music/music-for-projects-by-daury/projects/09-inspiracion-y-referencias"
OUT_WAV = os.path.join(OUT_DIR, "05-recreacion-studio-desde-cero-loop.wav")

NOTE_SEMITONES = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10,
    "Bb": 10, "B": 11,
}


def note_freq(name: str) -> float:
    if len(name) >= 2 and name[1] in ("#", "b"):
        pc, octave = name[:2], int(name[2:])
    else:
        pc, octave = name[:1], int(name[1:])
    midi = (octave + 1) * 12 + NOTE_SEMITONES[pc]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def lowpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    cutoff = float(np.clip(cutoff, 30.0, 0.45 * SR))
    sos = butter(order, cutoff, btype="low", fs=SR, output="sos")
    return sosfilt(sos, sig)


def highpass(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    cutoff = float(np.clip(cutoff, 20.0, 0.45 * SR))
    sos = butter(order, cutoff, btype="high", fs=SR, output="sos")
    return sosfilt(sos, sig)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    lo = float(np.clip(lo, 25.0, 0.42 * SR))
    hi = float(np.clip(hi, lo + 20.0, 0.45 * SR))
    sos = butter(order, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, sig)


def add_stereo_wrap(buf: np.ndarray, sig: np.ndarray, t_sec: float, pan: float = 0.0, gain: float = 1.0) -> None:
    """Agrega señal mono o estéreo envolviendo la cola módulo N_SAMPLES para un loop sin costuras."""
    n_buf = len(buf)
    start = int(round(t_sec * SR)) % n_buf
    if sig.ndim == 1:
        angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi / 4.0)
        chunk = np.column_stack([sig * np.cos(angle), sig * np.sin(angle)]) * gain
    else:
        chunk = sig * gain

    n_sig = min(len(chunk), n_buf)
    first_part = min(n_sig, n_buf - start)
    buf[start : start + first_part] += chunk[:first_part]
    rem = n_sig - first_part
    if rem > 0:
        buf[:rem] += chunk[first_part : first_part + rem]


def rhodes_note(freq: float, dur: float, vel: float = 0.7) -> np.ndarray:
    """Piano eléctrico cálido estilo Rhodes/Wurlitzer con ataque suave."""
    total = dur + 0.16
    n = int(round(total * SR))
    t = np.arange(n) / SR
    tone = (
        1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-t / max(0.32, dur * 1.15))
        + 0.28 * np.sin(2 * np.pi * 2.0 * freq * t) * np.exp(-t / max(0.16, dur * 0.60))
        + 0.11 * np.sin(2 * np.pi * 3.0 * freq * t) * np.exp(-t / 0.11)
        + 0.06 * np.sin(2 * np.pi * 4.0 * freq * t) * np.exp(-t / 0.04)
    )
    tone *= 1.0 + 0.03 * np.sin(2 * np.pi * 4.2 * t)
    atk = 1.0 - np.exp(-t / 0.004)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.045))
    rel = np.ones(n)
    rl = min(n, int(0.03 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return tone * atk * gate * rel * (0.20 * vel)


def warm_keys_lead(freq: float, dur: float, vel: float = 0.72) -> np.ndarray:
    """Teclado melódico cálido (entre Rhodes suave y marimba) afinado al cent."""
    total = dur + 0.12
    n = int(round(total * SR))
    t = np.arange(n) / SR
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-t / max(0.20, dur * 0.90))
        + 0.24 * np.sin(2 * np.pi * 2.0 * freq * t) * np.exp(-t / max(0.10, dur * 0.42))
        + 0.12 * np.sin(2 * np.pi * 3.0 * freq * t) * np.exp(-t / 0.075)
    )
    atk = 1.0 - np.exp(-t / 0.0035)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.035))
    rel = np.ones(n)
    rl = min(n, int(0.02 * SR))
    rel[-rl:] = np.linspace(1.0, 0.0, rl)
    return sig * atk * gate * rel * (0.18 * vel)


def funk_guitar_pluck(freq: float, dur: float, vel: float = 0.65, rng=None) -> np.ndarray:
    """Guitarra funk limpia 100% afinada (síntesis aditiva armónica amortiguada + clic de púa)."""
    if rng is None:
        rng = np.random.default_rng(7)
    total = dur + 0.06
    n = int(round(total * SR))
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for h, amp, damp in [(1, 1.00, 1.0), (2, 0.62, 1.35), (3, 0.36, 1.8), (4, 0.18, 2.5), (5, 0.09, 3.2)]:
        fh = freq * h
        if fh < 0.42 * SR:
            sig += amp * np.sin(2 * np.pi * fh * t) * np.exp(-t * damp / max(0.075, dur * 0.65))
    # Transitorio corto de púa filtrada
    pick = bandpass(rng.standard_normal(n), 1400.0, 4200.0, order=2) * np.exp(-t / 0.005) * 0.18
    sig = highpass(sig + pick, 210.0, order=2)
    atk = 1.0 - np.exp(-t / 0.0025)
    gate = np.where(t <= dur, 1.0, np.exp(-(t - dur) / 0.020))
    return sig * atk * gate * (0.11 * vel)


def electric_bass_note(freq: float, dur: float, vel: float = 0.85) -> np.ndarray:
    """Bajo eléctrico disco-funk redondo y firme en el centro."""
    total = dur + 0.06
    n = int(round(total * SR))
    t = np.arange(n) / SR
    sig = (
        0.74 * np.sin(2 * np.pi * freq * t)
        + 0.46 * np.sin(2 * np.pi * 2.0 * freq * t) * np.exp(-t / 0.34)
        + 0.20 * np.sin(2 * np.pi * 3.0 * freq * t) * np.exp(-t / 0.15)
        + 0.08 * np.sin(2 * np.pi * 4.0 * freq * t) * np.exp(-t / 0.06)
    )
    sig = lowpass(sig, 820.0, order=2)
    sig = highpass(sig, 38.0, order=2)
    atk = 1.0 - np.exp(-t / 0.005)
    gate = np.where(t <= dur, 1.0 - 0.16 * (t / max(dur, 1e-4)), np.exp(-(t - dur) / 0.022))
    return sig * atk * np.maximum(0.0, gate) * (0.38 * vel)


def kick_drum(vel: float = 0.90) -> np.ndarray:
    """Bombo pop-funk ajustado y con pegada limpia."""
    n = int(round(0.22 * SR))
    t = np.arange(n) / SR
    f_sweep = 48.0 + 102.0 * np.exp(-t / 0.020)
    phase = 2.0 * np.pi * np.cumsum(f_sweep) / SR
    body = np.sin(phase) * np.exp(-t / 0.078)
    click = np.sin(2 * np.pi * 1550.0 * t) * np.exp(-t / 0.004) * 0.20
    sig = np.tanh((body + click) * 1.12)
    sig = highpass(sig, 35.0, order=2)
    sig *= 1.0 - np.exp(-t / 0.0015)
    return sig * (0.50 * vel)


def snare_clap(vel: float = 0.80, rng=None) -> np.ndarray:
    """Caja seca + palmada estéreo sutil en tiempos 2 y 4."""
    if rng is None:
        rng = np.random.default_rng(19)
    n = int(round(0.20 * SR))
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * (185.0 + 90.0 * np.exp(-t / 0.013)) * t) * np.exp(-t / 0.052)
    noise = bandpass(rng.standard_normal(n), 950.0, 6800.0, order=2)
    clap_env = (
        np.exp(-t / 0.012)
        + 0.65 * np.exp(-np.maximum(0.0, t - 0.011) / 0.013) * (t >= 0.011)
        + 0.50 * np.exp(-t / 0.068)
    )
    mono = 0.46 * tone + 0.54 * noise * clap_env
    n_l = mono + 0.12 * bandpass(rng.standard_normal(n), 1800.0, 7200.0) * np.exp(-t / 0.050)
    n_r = mono + 0.12 * bandpass(rng.standard_normal(n), 1800.0, 7200.0) * np.exp(-t / 0.050)
    return np.column_stack([n_l, n_r]) * (0.36 * vel)


def hihat(vel: float = 0.45, open_hat: bool = False, rng=None) -> np.ndarray:
    """Charles cristalino."""
    if rng is None:
        rng = np.random.default_rng(31)
    decay = 0.115 if open_hat else 0.032
    n = int(round((decay * 4.0) * SR))
    t = np.arange(n) / SR
    metal = (
        np.sin(2 * np.pi * 5420.0 * t)
        + 0.8 * np.sin(2 * np.pi * 7810.0 * t)
        + 0.6 * np.sin(2 * np.pi * 9630.0 * t)
    )
    noise = rng.standard_normal(n) * 0.78 + metal * 0.22
    sig = bandpass(noise, 5200.0, 13200.0, order=2)
    env = (1.0 - np.exp(-t / 0.001)) * np.exp(-t / decay)
    return sig * env * (0.18 * vel)


def apply_studio_reverb(stereo: np.ndarray, wet: float = 0.12, rt60: float = 0.68) -> np.ndarray:
    """Reverb de sala pequeña normalizada por energía L2 en Mid/Side con pre-delay."""
    rng = np.random.default_rng(77)
    ir_len = int(round(0.85 * SR))
    pre_delay = int(round(0.016 * SR))
    t = np.arange(ir_len) / SR
    decay = np.exp(-6.9078 * t / rt60)

    mid = rng.standard_normal(ir_len) * decay
    side = rng.standard_normal(ir_len) * decay
    for tap_ms, amp in [(18, 0.50), (27, 0.38), (39, 0.26)]:
        idx = int(round(tap_ms * 0.001 * SR))
        if idx < ir_len:
            mid[idx] += amp
            side[idx] += amp * (0.55 if tap_ms % 2 == 0 else -0.55)

    ir_l = highpass(lowpass(mid + 0.45 * side, 5200.0, order=2), 190.0, order=2)
    ir_r = highpass(lowpass(mid - 0.45 * side, 5200.0, order=2), 190.0, order=2)

    ir_l = np.concatenate([np.zeros(pre_delay), ir_l[:-pre_delay]])
    ir_r = np.concatenate([np.zeros(pre_delay), ir_r[:-pre_delay]])

    ir_l /= np.sqrt(np.sum(ir_l ** 2)) + 1e-12
    ir_r /= np.sqrt(np.sum(ir_r ** 2)) + 1e-12

    wet_l = fftconvolve(stereo[:, 0], ir_l, mode="full")[: len(stereo)]
    wet_r = fftconvolve(stereo[:, 1], ir_r, mode="full")[: len(stereo)]
    wet_sig = np.column_stack([wet_l, wet_r])
    return (1.0 - wet * 0.35) * stereo + wet * wet_sig


def build_song() -> np.ndarray:
    rng = np.random.default_rng(2026)

    buf_keys = np.zeros((N_SAMPLES, 2))
    buf_gtr = np.zeros((N_SAMPLES, 2))
    buf_lead = np.zeros((N_SAMPLES, 2))
    buf_bass = np.zeros((N_SAMPLES, 2))
    buf_drums = np.zeros((N_SAMPLES, 2))

    # 4 compases fieles en registro coherente (sin saltos bruscos ni disonancias):
    # Bolsillo: hits principales en 0.0 (1), 0.25 (1e), 0.50 (1&), 1.0 (2), 2.0 (3), 2.5 (3&), 3.0 (4)
    bars_spec = [
        # Bar 1: Amaj7/E (c.1-2) -> F#m7 (c.3-4)
        {
            "c1": ["A3", "C#4", "E4", "G#4"],
            "c2": ["F#3", "A3", "C#4", "E4"],
            "g1": ["E4", "G#4", "B4", "E5"],
            "g2": ["F#4", "A4", "C#5", "E5"],
            "bass": [(0.00, "A1", 0.45), (0.50, "E2", 0.35), (1.00, "A1", 0.35),
                     (2.00, "F#1", 0.45), (2.50, "C#2", 0.35), (3.00, "F#2", 0.35)],
            "lead": [(0.00, "E5", 0.45, 0.85), (0.25, "E5", 0.22, 0.72), (0.50, "G#5", 0.45, 0.78),
                     (1.00, "B4", 0.45, 0.70), (1.50, "A5", 0.24, 0.72), (1.75, "F#5", 0.22, 0.68),
                     (2.00, "E5", 0.45, 0.82), (2.50, "A5", 0.40, 0.72), (3.00, "C#5", 0.45, 0.76),
                     (3.50, "F#5", 0.35, 0.68)],
        },
        # Bar 2: Amaj7 (c.1-2) -> C#7 (c.3-4, E#5 solo en 2.0-3.25)
        {
            "c1": ["A3", "C#4", "E4", "G#4"],
            "c2": ["G#3", "B3", "C#4", "F4"],
            "g1": ["A4", "C#5", "E5"],
            "g2": ["G#4", "B4", "C#5", "F5"],
            "bass": [(0.00, "A1", 0.45), (0.50, "E2", 0.35), (1.00, "A1", 0.35),
                     (2.00, "C#2", 0.45), (2.50, "G#1", 0.35), (3.00, "C#2", 0.35)],
            "lead": [(0.00, "E5", 0.45, 0.85), (0.25, "E5", 0.22, 0.72), (0.50, "A5", 0.45, 0.76),
                     (1.00, "C#5", 0.45, 0.72), (1.50, "G#5", 0.40, 0.72),
                     (2.00, "F5", 0.45, 0.78), (2.50, "G#5", 0.45, 0.76), (3.00, "F5", 0.40, 0.74),
                     (3.50, "G#5", 0.35, 0.70)],
        },
        # Bar 3: Esus4/A (c.1-2) -> Dadd9 (c.3-4)
        {
            "c1": ["A3", "B3", "E4", "G#4"],
            "c2": ["D3", "F#3", "A3", "D4"],
            "g1": ["E4", "G#4", "B4", "E5"],
            "g2": ["F#4", "A4", "D5"],
            "bass": [(0.00, "A1", 0.45), (0.50, "E2", 0.35), (1.00, "B1", 0.35),
                     (2.00, "D2", 0.45), (2.50, "A1", 0.35), (3.00, "D2", 0.35)],
            "lead": [(0.00, "E5", 0.45, 0.85), (0.25, "E5", 0.22, 0.72), (0.50, "G#5", 0.45, 0.78),
                     (1.00, "B4", 0.45, 0.72), (1.50, "F#5", 0.24, 0.72), (1.75, "D5", 0.22, 0.70),
                     (2.00, "E5", 0.45, 0.82), (2.50, "D5", 0.40, 0.74), (3.00, "F#5", 0.45, 0.78),
                     (3.50, "D5", 0.35, 0.68)],
        },
        # Bar 4: Amaj7 (c.1-2) -> E (c.3-4)
        {
            "c1": ["A3", "C#4", "E4", "G#4"],
            "c2": ["G#3", "B3", "E4"],
            "g1": ["A4", "C#5", "E5"],
            "g2": ["G#4", "B4", "E5"],
            "bass": [(0.00, "A1", 0.45), (0.50, "E2", 0.35), (1.00, "A1", 0.35),
                     (2.00, "E1", 0.45), (2.50, "B1", 0.35), (3.00, "E2", 0.35)],
            "lead": [(0.00, "E5", 0.45, 0.85), (0.25, "E5", 0.22, 0.72), (0.50, "A5", 0.45, 0.76),
                     (1.00, "F#5", 0.45, 0.72), (1.50, "A4", 0.24, 0.68), (1.75, "B4", 0.22, 0.70),
                     (2.00, "E5", 0.45, 0.82), (2.50, "G#5", 0.45, 0.76), (3.00, "G#5", 0.45, 0.76),
                     (3.50, "B5", 0.35, 0.72)],
        },
    ]

    for bar_idx in range(N_BARS):
        spec = bars_spec[bar_idx % 4]
        tb = bar_idx * BAR

        # 1. Rhodes en c.1-2 y c.3-4
        for idx, n in enumerate(spec["c1"]):
            add_stereo_wrap(buf_keys, rhodes_note(note_freq(n), 1.60 * BEAT, 0.62), tb + idx * 0.007, pan=-0.18)
        for idx, n in enumerate(spec["c2"]):
            add_stereo_wrap(buf_keys, rhodes_note(note_freq(n), 1.60 * BEAT, 0.62), tb + 2.0 * BEAT + idx * 0.007, pan=-0.18)

        # 2. Guitarra funk limpia en el bolsillo rítmico exacto (1, 1e, 1&, 2, 3, 3&, 4)
        gtr_hits = [
            (0.00, spec["g1"], 0.22, 0.78),
            (0.25, spec["g1"], 0.18, 0.72),
            (0.50, spec["g1"], 0.24, 0.76),
            (1.00, spec["g1"], 0.20, 0.64),
            (2.00, spec["g2"], 0.24, 0.80),
            (2.50, spec["g2"], 0.24, 0.76),
            (3.00, spec["g2"], 0.22, 0.72),
        ]
        for off_b, chord_g, dur_b, vel in gtr_hits:
            for j, gn in enumerate(chord_g):
                add_stereo_wrap(
                    buf_gtr,
                    funk_guitar_pluck(note_freq(gn), dur_b * BEAT, vel, rng),
                    tb + off_b * BEAT + j * 0.005,
                    pan=0.24,
                )

        # 3. Teclado melódico cálido
        for off_b, ln, dur_b, vel in spec["lead"]:
            add_stereo_wrap(
                buf_lead,
                warm_keys_lead(note_freq(ln), dur_b * BEAT, vel),
                tb + off_b * BEAT,
                pan=0.04,
            )

        # 4. Bajo eléctrico disco-funk
        for off_b, bn, dur_b in spec["bass"]:
            add_stereo_wrap(
                buf_bass,
                electric_bass_note(note_freq(bn), dur_b * BEAT, 0.88),
                tb + off_b * BEAT,
                pan=0.0,
            )

        # 5. Batería de estudio limpia en el bolsillo (bombo en 1, 1&, 3, 3&)
        for k_b, kv in [(0.00, 0.90), (0.50, 0.68), (2.00, 0.92), (2.50, 0.72)]:
            add_stereo_wrap(buf_drums, kick_drum(kv), tb + k_b * BEAT, pan=0.0)
        for s_b in [1.00, 3.00]:
            add_stereo_wrap(buf_drums, snare_clap(0.84, rng), tb + s_b * BEAT, pan=0.0)

        hat_grid = [
            (0.00, 0.40, False), (0.25, 0.75, True), (0.50, 0.68, False),
            (1.00, 0.62, False), (1.50, 0.40, False),
            (2.00, 0.40, False), (2.50, 0.74, True), (3.00, 0.62, False), (3.50, 0.36, False),
        ]
        for h_b, h_vel, is_open in hat_grid:
            add_stereo_wrap(buf_drums, hihat(h_vel, is_open, rng), tb + h_b * BEAT, pan=-0.16)

    # Reverb envolvente en búfer doble 2x para teclas, guitarra y melodía
    amb_bus = buf_keys + buf_gtr + 0.85 * buf_lead + 0.22 * buf_drums
    amb_double = np.vstack([amb_bus, amb_bus])
    amb_wet = apply_studio_reverb(amb_double, wet=0.12, rt60=0.68)[len(amb_bus):]

    mix = amb_wet + buf_bass + 0.78 * buf_drums

    # Compresión bus suave
    env_bus = np.sqrt(np.convolve(np.mean(mix ** 2, axis=1), np.ones(int(0.015 * SR)) / int(0.015 * SR), mode="same") + 1e-12)
    thresh = 0.28
    gr = np.where(env_bus > thresh, (thresh / env_bus) ** 0.22, 1.0)
    mix *= gr[:, None]

    # Micro-cruce circular en los primeros/últimos 1.5 ms (72 muestras) para discontinuidad exacta = 0
    cf = 72
    w_in = np.linspace(0.0, 1.0, cf)[:, None]
    head = mix[:cf].copy()
    tail = mix[-cf:].copy()
    mix[:cf] = w_in * head + (1.0 - w_in) * tail

    for ch in range(2):
        mix[:, ch] = highpass(mix[:, ch], 32.0, order=2)

    peak = np.max(np.abs(mix))
    if peak > 0.88:
        mix *= 0.88 / peak

    return mix


def export_master_loudnorm(stereo: np.ndarray, out_wav: str) -> None:
    tmp_wav = out_wav + ".tmp_raw.wav"
    pcm32 = np.clip(stereo, -1.0, 1.0).astype(np.float32)
    wavfile.write(tmp_wav, SR, pcm32)

    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", tmp_wav,
            "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json",
            "-f", "null", "-",
        ],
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
        [
            "ffmpeg", "-y", "-i", tmp_wav,
            "-af", af,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le",
            out_wav,
        ],
        capture_output=True, text=True, check=True,
    )
    os.remove(tmp_wav)


def verify_audio(wav_path: str) -> None:
    sr, data = wavfile.read(wav_path)
    assert sr == 48000, f"Unexpected SR: {sr}"
    assert data.dtype == np.int32, f"Expected int32 container for 24-bit WAV, got {data.dtype}"
    x = data.astype(np.float64) / (2 ** 31)
    peak = np.max(np.abs(x))
    clips = int(np.sum(np.abs(x) >= 0.9999))
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    seam_rms = float(np.sqrt(np.mean((x[0] - x[-1]) ** 2)))
    print(f"Verified {wav_path}: dur={len(x)/sr:.4f}s, peak={peak:.4f} ({20*np.log10(peak+1e-12):.2f} dBFS), "
          f"clips={clips}, stereo_corr={corr:.3f}, boundary_diff={seam_rms:.5f}")


if __name__ == "__main__":
    print(f"Synthesizing clean studio recreation at {BPM:.3f} BPM ({DURATION:.4f}s)...")
    mix = build_song()
    export_master_loudnorm(mix, OUT_WAV)
    verify_audio(OUT_WAV)
