#!/usr/bin/env python3
"""
Generates 3 distinct waiting-screen / pre-stream intro loops per project (12 loops total):
- FinanzasConLibertad (bossa-chill, lofi-esperanza, neo-soul-cafe)
- Techdicto (synth-pop-arpegio, future-chill, cyber-lofi)
- Racionalitico (newsroom-pulse, documental-tension, editorial-moderno)
- Racionadicto (ambient-arpa-pulso, zen-downtempo, nocturno-estoico)
All seamless circular loops at 48 kHz stereo float.
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

import generate_v2_library as v2
import generate_all_packs as ap
import generate_groove_ref as gr

SR = 48000
BASE = os.path.dirname(os.path.abspath(__file__))
RAW_ESP = os.path.join(BASE, "raw_espera")


def save_esp(folder: str, name: str, audio: np.ndarray):
    os.makedirs(os.path.join(RAW_ESP, folder), exist_ok=True)
    audio = v2.soft_headroom(audio, knee=0.72, is_loop=True)
    peak = np.max(np.abs(audio))
    if peak > 0.88:
        audio = audio * (0.85 / peak)
    wavfile.write(os.path.join(RAW_ESP, folder, name), SR, audio.astype(np.float32))


def soft_shaker(vel: float = 0.25, pan: float = 0.2, rng=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(1)
    n = int(0.075 * SR)
    noise = rng.standard_normal(n)
    sh = signal.sosfilt(signal.butter(2, [2800.0 / (0.5 * SR), 6200.0 / (0.5 * SR)], btype="bandpass", output="sos"), noise)
    env = np.sin(math.pi * np.linspace(0, 1, n)) ** 1.8
    return v2.pan_stereo(sh * env * vel * 0.16, pan)


# ==============================================================================
# 1. FINANZAS CON LIBERTAD (3 Waiting-Screen Loops)
# ==============================================================================
def build_fcl_espera():
    print("Building FinanzasConLibertad waiting loops...")
    rng = np.random.default_rng(2001)

    # 1. FCL_espera_01_bossa_calida (104 BPM, 16 bars = 36.923 s)
    bpm = 104.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    prog = [(["F3", "A3", "C4", "E4"], "F2", "C2"), (["G3", "B3", "D4", "F4"], "G2", "D2"),
            (["E3", "G3", "B3", "D4"], "E2", "B1"), (["A3", "C4", "E4", "G4"], "A2", "E2")]
    for b in range(16):
        ch, r1, r2 = prog[b % 4]
        tb = b * bar
        # Bossa clave guitar chord comping (0, 1.5, 3.0)
        for off in [0.0, 1.5, 3.0]:
            for idx, n in enumerate(ch):
                v2.add_stereo(buf, ap.synth_pluck(n, 0.7 * beat, 0.44, 0.22, 3200.0, rng), tb + off * beat + idx * 0.01, True)
        # Warm Rhodes melody hook every 2 bars
        if b % 2 == 0:
            for n, off, d in [("A4", 0.0, 0.8), ("C5", 1.0, 0.8), ("E5", 2.0, 1.4)]:
                v2.add_stereo(buf, ap.synth_rhodes(n, d * beat, 0.46, 0.9), tb + off * beat, True)
        # Bossa bass (1 and 3)
        v2.add_stereo(buf, ap.synth_bass(r1, 1.6 * beat, 0.72, 550.0), tb, True)
        v2.add_stereo(buf, ap.synth_bass(r2, 1.4 * beat, 0.65, 550.0), tb + 2.0 * beat, True)
        for st in range(8):
            v2.add_stereo(buf, soft_shaker(0.28 if st % 2 == 0 else 0.16, -0.2, rng), tb + st * 0.5 * beat, True)
    save_esp("FinanzasConLibertad", "FCL_espera_01_bossa_calida.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.20, 1.0)[len(buf):])

    # 2. FCL_espera_02_lofi_esperanza (88 BPM, 12 bars = 32.727 s)
    bpm = 88.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 12.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    prog2 = [(["G3", "B3", "D4", "F#4"], "G1"), (["E3", "G3", "B3", "D4"], "E1"),
             (["C3", "E3", "G3", "B3"], "C2"), (["D3", "F#3", "A3", "C4"], "D2")]
    for b in range(12):
        ch, rt = prog2[b % 4]
        tb = b * bar
        for idx, n in enumerate(ch):
            v2.add_stereo(buf, ap.synth_rhodes(n, 3.2 * beat, 0.54, 0.88), tb + idx * 0.02, True)
        for st in [0, 2, 4, 6]:
            v2.add_stereo(buf, ap.synth_pluck(ch[st % 4], 0.9 * beat, 0.40, 0.18, 2800.0, rng), tb + st * 0.5 * beat, True)
        v2.add_stereo(buf, ap.synth_bass(rt, 2.5 * beat, 0.54, 480.0), tb, True)
        v2.add_stereo(buf, gr.kick_drum(0.58), tb, True)
        v2.add_stereo(buf, gr.kick_drum(0.48), tb + 2.5 * beat, True)
        v2.add_stereo(buf, gr.snare_clap(0.44, rng), tb + 1.0 * beat, True)
        v2.add_stereo(buf, gr.snare_clap(0.44, rng), tb + 3.0 * beat, True)
        for st in range(8):
            v2.add_stereo(buf, gr.hihat_closed(0.22, False, rng), tb + st * 0.5 * beat, True)
    save_esp("FinanzasConLibertad", "FCL_espera_02_lofi_esperanza.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.22, 1.1, 2400.0)[len(buf):])

    # 3. FCL_espera_03_neo_soul_cafe (98 BPM, 16 bars = 39.184 s)
    bpm = 98.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(16):
        ch, rt = prog2[b % 4]
        tb = b * bar
        for off in [0.0, 1.5, 2.75]:
            for n in ch:
                v2.add_stereo(buf, ap.synth_rhodes(n, 0.9 * beat, 0.56, 1.02), tb + off * beat, True)
        for off, d in [(0.0, 0.6), (1.5, 0.6), (2.25, 0.5), (3.0, 0.6)]:
            v2.add_stereo(buf, ap.synth_bass(rt, d * beat, 0.56, 650.0), tb + off * beat, True)
        for k in [0.0, 1.75, 2.5]:
            v2.add_stereo(buf, gr.kick_drum(0.62), tb + k * beat, True)
        for s in [1.0, 3.0]:
            v2.add_stereo(buf, gr.snare_clap(0.48, rng), tb + s * beat, True)
        for st in range(16):
            v2.add_stereo(buf, gr.hihat_closed(0.24 if st % 2 == 0 else 0.14, False, rng), tb + st * 0.25 * beat, True)
    save_esp("FinanzasConLibertad", "FCL_espera_03_neo_soul_cafe.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.18, 0.9)[len(buf):])


# ==============================================================================
# 2. TECHDICTO (3 Waiting-Screen Loops)
# ==============================================================================
def build_td_espera():
    print("Building Techdicto waiting loops...")
    rng = np.random.default_rng(2002)

    # 1. TD_espera_01_synth_pop_arpegio (120 BPM, 16 bars = 32.000 s exact!)
    bpm = 120.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    prog = [(["A3", "C4", "E4", "G4"], "A1"), (["F3", "A3", "C4", "E4"], "F1"),
            (["C3", "E3", "G3", "B3"], "C2"), (["G3", "B3", "D4", "F#4"], "G1")]
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_supersaw_pad(ch, bar * 1.06, 0.22, 0.25, 0.3, 1400.0), tb, True)
        for st in range(16):
            v2.add_stereo(buf, v2.synth_fm_bell(ch[st % 4], 0.25, 0.30 if st % 4 == 0 else 0.18, 1.8, -0.2 + 0.13 * (st % 4)), tb + st * 0.25 * beat, True)
        for st in range(8):
            v2.add_stereo(buf, v2.synth_synth_bass(rt, 0.35 * beat, 0.58 if st % 2 == 0 else 0.42, 620.0), tb + st * 0.5 * beat, True)
        for k in [0.0, 1.0, 2.0, 3.0]:
            v2.add_stereo(buf, v2.synth_ekick(0.68), tb + k * beat, True)
        for s in [1.0, 3.0]:
            v2.add_stereo(buf, gr.snare_clap(0.45, rng), tb + s * beat, True)
    save_esp("Techdicto", "TD_espera_01_synth_pop_arpegio.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.18, 0.9, 3800.0)[len(buf):])

    # 2. TD_espera_02_future_chill (108 BPM, 16 bars = 35.556 s)
    bpm = 108.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        for off in [0.0, 1.5, 3.0]:
            v2.add_stereo(buf, v2.synth_supersaw_pad(ch, 1.2 * beat, 0.34, 0.12, 0.35, 1850.0), tb + off * beat, True)
        v2.add_stereo(buf, v2.synth_synth_bass(rt, 2.2 * beat, 0.54, 540.0), tb, True)
        v2.add_stereo(buf, v2.synth_fm_bell(ch[3], 0.8, 0.42, 2.0, 0.25), tb + 2.0 * beat, True)
        for k in [0.0, 2.5]:
            v2.add_stereo(buf, v2.synth_ekick(0.62), tb + k * beat, True)
        for s in [1.0, 3.0]:
            v2.add_stereo(buf, gr.snare_clap(0.46, rng), tb + s * beat, True)
    save_esp("Techdicto", "TD_espera_02_future_chill.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.24, 1.1, 3800.0)[len(buf):])

    # 3. TD_espera_03_cyber_lofi (96 BPM, 12 bars = 30.000 s exact!)
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 12.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(12):
        ch, rt = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_supersaw_pad(ch, bar * 1.12, 0.32, 0.4, 0.4, 1280.0), tb, True)
        for st in [0, 3, 5]:
            v2.add_stereo(buf, v2.synth_fm_bell(ch[st % 4], 0.7, 0.38, 1.5, -0.2), tb + st * 0.5 * beat, True)
        v2.add_stereo(buf, v2.synth_synth_bass(rt, 3.0 * beat, 0.48, 480.0), tb, True)
        for k in [0.0, 2.25]:
            v2.add_stereo(buf, v2.synth_ekick(0.54), tb + k * beat, True)
        for st in range(8):
            v2.add_stereo(buf, v2.synth_tick(0.24, 0.22, rng), tb + st * 0.5 * beat, True)
    save_esp("Techdicto", "TD_espera_03_cyber_lofi.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.24, 1.1, 3400.0)[len(buf):])


# ==============================================================================
# 3. RACIONALÍTICO (3 Waiting-Screen Loops)
# ==============================================================================
def build_rac_espera():
    print("Building Racionalitico waiting loops...")
    rng = np.random.default_rng(2003)
    prog = [(["D3", "F3", "A3"], "D2"), (["Bb2", "D3", "F3"], "Bb1"),
            (["G2", "Bb2", "D3"], "G1"), (["A2", "C#3", "E3"], "A1")]

    # 1. RAC_espera_01_newsroom_pulse (108 BPM, 16 bars = 35.556 s)
    bpm = 108.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch, bar * 1.10, 0.32, 0.35, 0.4), tb, True)
        for st in range(8):
            v2.add_stereo(buf, v2.synth_marimba(ch[st % 3], 0.28, 0.48 if st % 2 == 0 else 0.30, 0.18), tb + st * 0.5 * beat, True)
        for bt in range(4):
            v2.add_stereo(buf, v2.synth_tick(0.32 if bt == 0 else 0.18, -0.22, rng), tb + bt * beat, True)
        v2.add_stereo(buf, v2.synth_timpani(rt, 0.55), tb, True)
    save_esp("Racionalitico", "RAC_espera_01_newsroom_pulse.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.20, 0.9, 2900.0)[len(buf):])

    # 2. RAC_espera_02_documental_tension (96 BPM, 12 bars = 30.000 s exact!)
    bpm = 96.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 12.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(12):
        ch, rt = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch, bar * 1.15, 0.38, 0.5, 0.5), tb, True)
        for st in range(8):
            v2.add_stereo(buf, v2.synth_synth_bass(rt, 0.35 * beat, 0.52 if st % 2 == 0 else 0.35, 420.0), tb + st * 0.5 * beat, True)
        if b % 2 == 0:
            v2.add_stereo(buf, v2.synth_timpani(rt, 0.65), tb, True)
        v2.add_stereo(buf, v2.synth_marimba(ch[2], 0.5, 0.42, -0.15), tb + 1.5 * beat, True)
        v2.add_stereo(buf, v2.synth_marimba(ch[1], 0.5, 0.38, 0.15), tb + 3.0 * beat, True)
    save_esp("Racionalitico", "RAC_espera_02_documental_tension.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.24, 1.1, 2700.0)[len(buf):])

    # 3. RAC_espera_03_editorial_moderno (100 BPM, 16 bars = 38.400 s)
    bpm = 100.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 16.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(16):
        ch, rt = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch, bar * 1.08, 0.36, 0.4, 0.4), tb, True)
        for off in [0.0, 1.5, 2.5, 3.0]:
            v2.add_stereo(buf, ap.synth_bass(rt, 0.45 * beat, 0.52, 580.0), tb + off * beat, True)
        for k in [0.0, 2.0]:
            v2.add_stereo(buf, v2.synth_ekick(0.48), tb + k * beat, True)
        for s in [1.0, 3.0]:
            v2.add_stereo(buf, v2.synth_tick(0.32, 0.15, rng), tb + s * beat, True)
    save_esp("Racionalitico", "RAC_espera_03_editorial_moderno.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.18, 0.9, 2800.0)[len(buf):])


# ==============================================================================
# 4. RACIONADICTO (3 Waiting-Screen Loops)
# ==============================================================================
def build_rd_espera():
    print("Building Racionadicto waiting loops...")
    rng = np.random.default_rng(2004)
    prog = [["D3", "A3", "E4", "F4"], ["C3", "G3", "D4", "E4"], ["Bb2", "F3", "C4", "D4"], ["A2", "E3", "B3", "C#4"]]

    # 1. RD_espera_01_ambient_arpa_pulso (72 BPM, 12 bars = 40.000 s exact!)
    bpm = 72.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 12.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(12):
        ch = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch[:3], bar * 1.15, 0.26, 0.7, 0.7), tb, True)
        for st in range(8):
            v2.add_stereo(buf, v2.synth_harp(ch[st % 4], 1.6, 0.44 if st % 2 == 0 else 0.30, -0.2 + 0.13 * (st % 4), rng), tb + st * 0.5 * beat, True)
        v2.add_stereo(buf, ap.synth_bass(ch[0][:-1] + "2", 2.5 * beat, 0.45, 360.0), tb, True)
    save_esp("Racionadicto", "RD_espera_01_ambient_arpa_pulso.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.32, 1.4, 2800.0)[len(buf):])

    # 2. RD_espera_02_zen_downtempo (80 BPM, 12 bars = 36.000 s exact!)
    bpm = 80.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 12.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(12):
        ch = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch[:3], bar * 1.15, 0.24, 0.6, 0.6), tb, True)
        if b % 2 == 0:
            v2.add_stereo(buf, v2.synth_singing_bowl(ch[2], 4.5, 0.48, -0.15), tb, True)
        for st in range(4):
            v2.add_stereo(buf, v2.synth_harp(ch[st], 1.8, 0.42, 0.18, rng), tb + st * beat, True)
        for st in range(8):
            v2.add_stereo(buf, soft_shaker(0.16 if st % 2 == 0 else 0.10, -0.25, rng), tb + st * 0.5 * beat, True)
    save_esp("Racionadicto", "RD_espera_02_zen_downtempo.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.32, 1.4, 2700.0)[len(buf):])

    # 3. RD_espera_03_nocturno_estoico (68 BPM, 10 bars = 35.294 s)
    bpm = 68.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    dur = 10.0 * bar
    buf = np.zeros((int(round(dur * SR)), 2))
    for b in range(10):
        ch = prog[b % 4]
        tb = b * bar
        v2.add_stereo(buf, v2.synth_bowed_strings(ch[:3], bar * 1.18, 0.30, 0.8, 0.8), tb, True)
        v2.add_stereo(buf, v2.synth_singing_bowl(ch[1], 3.8, 0.40, 0.15), tb + 0.5 * beat, True)
        v2.add_stereo(buf, v2.synth_harp(ch[3], 2.2, 0.44, -0.15, rng), tb + 2.0 * beat, True)
        v2.add_stereo(buf, v2.synth_harp(ch[2], 2.0, 0.38, 0.15, rng), tb + 3.0 * beat, True)
    save_esp("Racionadicto", "RD_espera_03_nocturno_estoico.wav", v2.apply_reverb(np.vstack([buf, buf]), 0.34, 1.5, 2600.0)[len(buf):])


if __name__ == "__main__":
    build_fcl_espera()
    build_td_espera()
    build_rac_espera()
    build_rd_espera()
    print("All 12 waiting loops generated.")
