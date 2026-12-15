#!/usr/bin/env python3
"""
8 versatile editing & live-streaming SFX (48 kHz stereo float):
1. riser-tension-crescendo.wav (2.5s)
2. sub-drop-transicion.wav (1.6s)
3. error-mito-desmentido.wav (0.9s)
4. moneda-dinero-acierto.wav (1.1s)
5. camera-shutter-foto.wav (0.4s)
6. teclado-rafaga-texto.wav (1.2s)
7. glitch-digital-corte.wav (0.75s)
8. logro-desbloqueado-brillo.wav (2.2s)
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

import generate_v2_library as v2

SR = 48000
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_SFX = os.path.join(BASE, "raw_sfx")


def save_sfx(name: str, audio: np.ndarray):
    os.makedirs(RAW_SFX, exist_ok=True)
    audio = v2.soft_headroom(audio, knee=0.76, is_loop=False)
    fo = min(len(audio) // 8, int(0.03 * SR))
    if fo > 0:
        audio[-fo:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo) / fo)))[:, None]
    peak = np.max(np.abs(audio))
    if peak > 0.88:
        audio = audio * (0.85 / peak)
    wavfile.write(os.path.join(RAW_SFX, name), SR, audio.astype(np.float32))


def build_extra_sfx():
    rng = np.random.default_rng(3030)

    # 1. riser-tension-crescendo.wav (2.5s)
    print("Building riser-tension-crescendo.wav...")
    n = int(2.5 * SR)
    t = np.linspace(0.0, 1.0, n)
    freq = 110.0 * (2.0 ** (3.2 * t))
    ph = 2.0 * math.pi * np.cumsum(freq) / SR
    tone = (0.6 * np.sin(ph) + 0.3 * np.sin(2 * ph)) * (t ** 1.8)
    noise = signal.sosfilt(signal.butter(2, [500.0 / (0.5 * SR), 6000.0 / (0.5 * SR)], btype="bandpass", output="sos"), rng.standard_normal(n))
    riser = (tone * 0.35 + noise * (t ** 2.2) * 0.40)
    riser[-int(0.04 * SR):] *= np.linspace(1.0, 0.0, int(0.04 * SR))
    save_sfx("riser-tension-crescendo.wav", v2.apply_reverb(v2.pan_stereo(riser, 0.0), 0.22, 0.9))

    # 2. sub-drop-transicion.wav (1.6s)
    print("Building sub-drop-transicion.wav...")
    n = int(1.6 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    freq = 32.0 + 68.0 * np.exp(-3.5 * t)
    sub = np.sin(2.0 * math.pi * np.cumsum(freq) / SR) * np.exp(-1.9 * t) * 0.72
    sub[: int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))
    save_sfx("sub-drop-transicion.wav", v2.pan_stereo(sub, 0.0))

    # 3. error-mito-desmentido.wav (0.9s)
    print("Building error-mito-desmentido.wav...")
    buf = np.zeros((int(0.9 * SR), 2))
    for idx, (hz, off, d) in enumerate([(240.0, 0.02, 0.22), (175.0, 0.22, 0.45)]):
        nn = int(d * SR)
        tt = np.arange(nn, dtype=np.float64) / SR
        sig = (0.7 * np.sin(2 * math.pi * hz * tt) + 0.3 * np.sin(4 * math.pi * hz * tt)) * np.exp(-6.0 * tt) * 0.45
        sig[: int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))
        v2.add_stereo(buf, v2.pan_stereo(sig, 0.0), off)
    save_sfx("error-mito-desmentido.wav", v2.apply_reverb(buf, 0.14, 0.5))

    # 4. moneda-dinero-acierto.wav (1.1s)
    print("Building moneda-dinero-acierto.wav...")
    buf = np.zeros((int(1.1 * SR), 2))
    v2.add_stereo(buf, v2.synth_fm_bell("B5", 0.35, 0.55, 1.8, -0.08), 0.02)
    v2.add_stereo(buf, v2.synth_fm_bell("E6" if False else "E5", 0.75, 0.62, 1.6, 0.08), 0.10)
    # Use high octave E6 (~1318.5 Hz) directly for crisp coin sparkle
    nn = int(0.75 * SR)
    tt = np.arange(nn, dtype=np.float64) / SR
    coin = (np.sin(2 * math.pi * 1318.5 * tt) * np.exp(-4.5 * tt) + 0.35 * np.sin(2 * math.pi * 2637.0 * tt) * np.exp(-8.0 * tt)) * 0.36
    coin[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    v2.add_stereo(buf, v2.pan_stereo(coin, 0.08), 0.10)
    save_sfx("moneda-dinero-acierto.wav", v2.apply_reverb(buf, 0.18, 0.6))

    # 5. camera-shutter-foto.wav (0.4s)
    print("Building camera-shutter-foto.wav...")
    buf = np.zeros((int(0.4 * SR), 2))
    for off, fc, amp in [(0.02, 2200.0, 0.72), (0.085, 3400.0, 0.58)]:
        nn = int(0.045 * SR)
        tt = np.arange(nn, dtype=np.float64) / SR
        cl = signal.sosfilt(signal.butter(2, [fc * 0.5 / (0.5 * SR), min(10500.0, fc * 2.0) / (0.5 * SR)], btype="bandpass", output="sos"), rng.standard_normal(nn))
        atk = int(0.0015 * SR)
        env = np.exp(-95.0 * tt) * amp
        env[:atk] *= np.linspace(0.0, 1.0, atk)
        cl *= env
        v2.add_stereo(buf, v2.pan_stereo(cl, 0.0), off)
    save_sfx("camera-shutter-foto.wav", v2.apply_reverb(buf, 0.10, 0.3))

    # 6. teclado-rafaga-texto.wav (1.2s)
    print("Building teclado-rafaga-texto.wav...")
    buf = np.zeros((int(1.2 * SR), 2))
    t_cur = 0.03
    for i in range(11):
        nn = int(0.032 * SR)
        tt = np.arange(nn, dtype=np.float64) / SR
        fc = 1800.0 + rng.uniform(-350.0, 450.0)
        key = signal.sosfilt(signal.butter(2, [fc * 0.6 / (0.5 * SR), min(9500.0, fc * 1.8) / (0.5 * SR)], btype="bandpass", output="sos"), rng.standard_normal(nn))
        atk = int(0.0015 * SR)
        env = np.exp(-110.0 * tt) * rng.uniform(0.45, 0.78)
        env[:atk] *= np.linspace(0.0, 1.0, atk)
        key *= env
        v2.add_stereo(buf, v2.pan_stereo(key, rng.uniform(-0.15, 0.15)), t_cur)
        t_cur += rng.uniform(0.065, 0.105)
    save_sfx("teclado-rafaga-texto.wav", v2.apply_reverb(buf, 0.12, 0.35))

    # 7. glitch-digital-corte.wav (0.75s) - band-limited crisp digital glitch without ultrasonic aliasing
    print("Building glitch-digital-corte.wav...")
    buf = np.zeros((int(0.75 * SR), 2))
    sos_gl = signal.butter(2, [650.0 / (0.5 * SR), 9800.0 / (0.5 * SR)], btype="bandpass", output="sos")
    for i in range(7):
        off = 0.02 + i * 0.075
        nn = int(0.055 * SR)
        tt = np.arange(nn, dtype=np.float64) / SR
        hz = rng.choice([320.0, 640.0, 1280.0, 2200.0])
        sq = np.zeros(nn)
        for k in range(1, 12, 2):
            if hz * k < 9200.0:
                sq += (1.0 / k) * np.sin(2 * math.pi * hz * k * tt)
        sq *= 0.28
        nz = signal.sosfilt(sos_gl, rng.standard_normal(nn)) * 0.22
        gl = (sq + nz) * np.hanning(nn)
        v2.add_stereo(buf, v2.pan_stereo(gl, rng.uniform(-0.45, 0.45)), off)
    save_sfx("glitch-digital-corte.wav", v2.apply_reverb(buf, 0.16, 0.5, 4200.0))

    # 8. logro-desbloqueado-brillo.wav (2.2s)
    print("Building logro-desbloqueado-brillo.wav...")
    buf = np.zeros((int(2.2 * SR), 2))
    for idx, n_nm in enumerate(["C5", "E5", "G5", "B5"]):
        v2.add_stereo(buf, v2.synth_fm_bell(n_nm, 1.3, 0.48, 1.4, -0.25 + 0.17 * idx), 0.03 + idx * 0.08)
    v2.add_stereo(buf, v2.synth_supersaw_pad(["C4", "E4", "G4", "B4"], 1.8, 0.25, 0.2, 1.1, 2400.0), 0.10)
    save_sfx("logro-desbloqueado-brillo.wav", v2.apply_reverb(buf, 0.26, 1.1))


if __name__ == "__main__":
    build_extra_sfx()
    print("All 8 extra SFX generated.")
