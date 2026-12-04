#!/usr/bin/env python3
"""
Procedural DSP synthesizer for "Finanzas con Libertad" podcast sonic identity.
Generates 6 stereo pieces at 48 kHz in 64-bit float, ready for 24-bit mastering.
Key: F Major | Tempo: 72 BPM (1 beat = 0.833333 s, 1 bar = 3.333333 s)
"""

import os
import math
import numpy as np
from scipy import signal
import scipy.io.wavfile as wavfile

SR = 48000
BPM = 72.0
BEAT = 60.0 / BPM          # 0.8333333333 s
BAR = 4.0 * BEAT           # 3.3333333333 s

OUT_DIR = os.path.dirname(os.path.abspath(__file__)) + "/raw"
os.makedirs(OUT_DIR, exist_ok=True)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


# Note constants (F Major)
NOTE_MAP = {
    "Bb1": 34, "C2": 36, "D2": 38, "E2": 40, "F2": 41, "G2": 43, "A2": 45, "Bb2": 46,
    "C3": 48, "D3": 50, "E3": 52, "F3": 53, "G3": 55, "A3": 57, "Bb3": 58,
    "C4": 60, "D4": 62, "E4": 64, "F4": 65, "G4": 67, "A4": 69, "Bb4": 70,
    "C5": 72, "D5": 74, "E5": 76, "F5": 77, "G5": 79, "A5": 81, "Bb5": 82,
    "C6": 84,
}


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power stereo panning. pan in [-1.0 (L), +1.0 (R)]."""
    angle = (pan + 1.0) * 0.25 * math.pi
    l_gain = math.cos(angle)
    r_gain = math.sin(angle)
    return np.column_stack([mono * l_gain, mono * r_gain])


def add_stereo(buf: np.ndarray, audio: np.ndarray, start_s: float, loop_wrap: bool = False):
    """Mix stereo audio into buf at start_s, optionally wrapping around for seamless loops."""
    idx = int(round(start_s * SR))
    n = len(audio)
    total = len(buf)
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
        if rem > 0:
            # Wrap remainder (if longer than total, wrap in chunks)
            pos = first
            while rem > 0:
                chunk = min(rem, total)
                buf[:chunk] += audio[pos : pos + chunk]
                pos += chunk
                rem -= chunk


def felt_piano_note(note_name: str, dur_s: float, vel: float = 0.65, brightness: float = 1.0) -> np.ndarray:
    """Warm, soft felt-piano synthesis with unison detune and gentle hammer attack."""
    midi = NOTE_MAP[note_name]
    f0 = midi_to_hz(midi)
    total_dur = dur_s + 0.9
    n_samples = int(total_dur * SR)
    t = np.arange(n_samples, dtype=np.float64) / SR

    # Soft hammer attack (14 ms cosine rise)
    atk_n = int(0.014 * SR)
    env = np.ones(n_samples, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk_n) / atk_n))

    # Release curve after dur_s
    rel_start = int(dur_s * SR)
    rel_n = n_samples - rel_start
    if rel_n > 0:
        env[rel_start:] *= np.exp(-np.linspace(0.0, 6.5, rel_n))

    # Modal partials with gentle decay & subtle string inharmonicity
    B = 0.00014
    max_harm = min(10, int((SR * 0.4) / f0))
    sig = np.zeros(n_samples, dtype=np.float64)

    for k in range(1, max_harm + 1):
        fk = k * f0 * math.sqrt(1.0 + B * k * k)
        amp = (1.0 / (k ** 2.15)) * (0.45 + 0.55 * vel)
        if k > 3:
            amp *= brightness
        decay_rate = (0.45 + 0.25 * (midi - 48) / 24.0) * (1.0 + 0.38 * (k - 1))
        decay_rate = max(0.25, decay_rate)
        partial_env = np.exp(-decay_rate * t)
        # 2 unison strings for warmth on fundamentals and lower partials
        if k <= 3:
            s1 = np.sin(2.0 * math.pi * fk * t)
            s2 = np.sin(2.0 * math.pi * (fk * 1.00045) * t + 0.4)
            sig += amp * 0.5 * (s1 + s2) * partial_env
        else:
            sig += amp * np.sin(2.0 * math.pi * fk * t + 0.2 * k) * partial_env

    # Subtle felt thump (filtered low transient)
    sig *= env * (0.28 * vel)

    # Warm low-pass filter
    cutoff = min(4500.0, (1400.0 + 2200.0 * vel) * brightness)
    sos = signal.butter(2, cutoff / (0.5 * SR), btype="low", output="sos")
    sig = signal.sosfilt(sos, sig)

    pan = np.clip((midi - 62) / 30.0, -0.35, 0.35)
    return pan_stereo(sig, float(pan))


def acoustic_guitar_note(
    note_name: str,
    dur_s: float,
    vel: float = 0.6,
    pan: float = 0.18,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Clean fingerpicked acoustic guitar via extended Karplus-Strong + body resonance."""
    if rng is None:
        rng = np.random.default_rng(42)
    midi = NOTE_MAP[note_name]
    f0 = midi_to_hz(midi)
    total_dur = dur_s + 0.7
    n_samples = int(total_dur * SR)

    delay_f = SR / f0
    N = int(math.floor(delay_f))
    frac = delay_f - N

    # Soft finger-pluck excitation (filtered noise + smooth window)
    exc = rng.standard_normal(N + 8)
    sos_exc = signal.butter(2, min(2600.0, f0 * 5.5) / (0.5 * SR), btype="low", output="sos")
    exc = signal.sosfilt(sos_exc, exc)[:N]
    exc *= np.hanning(N)

    # Karplus-Strong loop via C-accelerated lfilter
    x = np.zeros(n_samples, dtype=np.float64)
    x[:N] = exc * vel * 0.55

    rho = 0.9965 - 0.0008 * max(0.0, (midi - 55) / 20.0)
    a = np.zeros(N + 3, dtype=np.float64)
    a[0] = 1.0
    a[N] = -rho * (0.52 * (1.0 - frac))
    a[N + 1] = -rho * (0.52 * frac + 0.48 * (1.0 - frac))
    a[N + 2] = -rho * (0.48 * frac)
    ring = signal.lfilter([1.0], a, x)

    # Smooth release after dur_s
    rel_start = int(dur_s * SR)
    rel_n = n_samples - rel_start
    if rel_n > 0:
        ring[rel_start:] *= np.exp(-np.linspace(0.0, 5.5, rel_n))

    # Acoustic guitar body resonance (subtle woody warmth around 105 Hz & 215 Hz)
    sos_b1 = signal.butter(2, [85.0 / (0.5 * SR), 130.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sos_b2 = signal.butter(2, [185.0 / (0.5 * SR), 255.0 / (0.5 * SR)], btype="bandpass", output="sos")
    body = 0.14 * signal.sosfilt(sos_b1, ring) + 0.10 * signal.sosfilt(sos_b2, ring)

    # Gentle high-cut to avoid any metallic fizz
    sos_lp = signal.butter(2, 3600.0 / (0.5 * SR), btype="low", output="sos")
    out = signal.sosfilt(sos_lp, ring + body)

    # Remove any DC
    out -= np.mean(out)
    return pan_stereo(out * 0.72, pan)


def ambient_pad_chord(
    note_names: list[str],
    dur_s: float,
    vel: float = 0.35,
    fade_in_s: float = 0.9,
    fade_out_s: float = 1.1,
    cutoff_hz: float = 950.0,
) -> np.ndarray:
    """Lush, serene stereo ambient pad using detuned warm triangle+sine layers."""
    n_samples = int(dur_s * SR)
    t = np.arange(n_samples, dtype=np.float64) / SR

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    for idx, name in enumerate(note_names):
        f0 = midi_to_hz(NOTE_MAP[name])
        # 3 detuned voices per note for wide, calm shimmer
        detunes = [-0.0022, 0.0, 0.0024]
        pans = [-0.45, 0.0, 0.45]
        for d_idx, (det, p) in enumerate(zip(detunes, pans)):
            f = f0 * (1.0 + det)
            phase = 0.7 * idx + 1.3 * d_idx
            # Warm triangle + sine blend
            tri = (2.0 / math.pi) * np.arcsin(np.sin(2.0 * math.pi * f * t + phase))
            sin = np.sin(2.0 * math.pi * f * t + phase)
            # Slow organic breathing LFO
            lfo = 0.88 + 0.12 * np.sin(2.0 * math.pi * (0.14 + 0.03 * idx) * t + phase)
            voice = (0.65 * sin + 0.35 * tri) * lfo
            angle = (p + 1.0) * 0.25 * math.pi
            left += voice * math.cos(angle)
            right += voice * math.sin(angle)

    norm = 1.0 / (max(1, len(note_names)) * 2.2)
    stereo = np.column_stack([left * norm, right * norm]) * vel

    # Smooth fade in/out envelope
    env = np.ones(n_samples, dtype=np.float64)
    fi_n = min(n_samples // 2, int(fade_in_s * SR))
    fo_n = min(n_samples // 2, int(fade_out_s * SR))
    if fi_n > 0:
        env[:fi_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(fi_n) / fi_n))
    if fo_n > 0:
        env[-fo_n:] = 0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n))
    stereo *= env[:, None]

    sos = signal.butter(3, cutoff_hz / (0.5 * SR), btype="low", output="sos")
    stereo[:, 0] = signal.sosfilt(sos, stereo[:, 0])
    stereo[:, 1] = signal.sosfilt(sos, stereo[:, 1])
    return stereo


def warm_chime_note(note_name: str, dur_s: float = 1.2, vel: float = 0.65, pan: float = 0.0) -> np.ndarray:
    """Warm, non-harsh celesta/bell chime for key-idea cue."""
    f0 = midi_to_hz(NOTE_MAP[note_name])
    n_samples = int(dur_s * SR)
    t = np.arange(n_samples, dtype=np.float64) / SR

    # Soft 6ms attack
    atk_n = int(0.006 * SR)
    env = np.ones(n_samples, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(math.pi * np.arange(atk_n) / atk_n))

    # Warm bell/celesta partials (no harsh metallic ratios)
    partials = [
        (1.0, 1.00, 1.8),
        (2.0, 0.32, 3.8),
        (3.0, 0.10, 7.0),
        (4.0, 0.03, 11.0),
    ]
    sig = np.zeros(n_samples, dtype=np.float64)
    for ratio, amp, decay in partials:
        sig += amp * np.sin(2.0 * math.pi * (f0 * ratio) * t) * np.exp(-decay * t)

    sig *= env * vel * 0.35
    sos = signal.butter(2, 3600.0 / (0.5 * SR), btype="low", output="sos")
    sig = signal.sosfilt(sos, sig)
    return pan_stereo(sig, pan)


def soft_shaker_hit(vel: float = 0.15, pan: float = -0.25, rng: np.random.Generator = None) -> np.ndarray:
    """Very light, soft brushed shaker for the 30s challenge loop."""
    if rng is None:
        rng = np.random.default_rng(7)
    n_samples = int(0.085 * SR)
    noise = rng.standard_normal(n_samples)
    sos = signal.butter(2, [2600.0 / (0.5 * SR), 5800.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sh = signal.sosfilt(sos, noise)
    t = np.linspace(0.0, 1.0, n_samples)
    env = np.sin(math.pi * t) ** 1.8
    return pan_stereo(sh * env * vel * 0.14, pan)


def apply_fdn_reverb(stereo: np.ndarray, wet: float = 0.24, rt60_scale: float = 0.82) -> np.ndarray:
    """Warm stereo convolution reverb using a velvet-noise room impulse response."""
    n = len(stereo)
    ir_dur = 1.6 * (0.6 + 0.5 * rt60_scale)
    ir_len = int(ir_dur * SR)
    rng = np.random.default_rng(777)

    # Generate stereo velvet-noise IR with warm exponential decay & early reflections
    t = np.arange(ir_len, dtype=np.float64) / SR
    decay = np.exp(-3.8 * t / ir_dur)
    sos_lp = signal.butter(2, 3000.0 / (0.5 * SR), btype="low", output="sos")

    def make_ir(seed_offset: int) -> np.ndarray:
        r = np.random.default_rng(777 + seed_offset)
        ir = r.standard_normal(ir_len) * decay
        # Pre-delay 18 ms + smooth attack on diffuse tail
        pre = int(0.018 * SR)
        ir[:pre] = 0.0
        # Early reflections
        for er_ms, amp in [(12, 0.35), (21, 0.25), (34, 0.18), (47, 0.12)]:
            ir[int(er_ms * 0.001 * SR)] += amp * (1 if seed_offset == 0 else -1)
        ir = signal.sosfilt(sos_lp, ir)
        ir /= np.sqrt(np.sum(ir * ir)) + 1e-12
        return ir * 0.45

    ir_l = make_ir(0)
    ir_r = make_ir(1)

    mono_in = 0.5 * (stereo[:, 0] + stereo[:, 1])
    rev_l = signal.oaconvolve(mono_in, ir_l, mode="full")[:n]
    rev_r = signal.oaconvolve(mono_in, ir_r, mode="full")[:n]

    out = stereo.copy()
    out[:, 0] = (1.0 - wet * 0.35) * stereo[:, 0] + wet * rev_l
    out[:, 1] = (1.0 - wet * 0.35) * stereo[:, 1] + wet * rev_r
    return out


def save_float_wav(path: str, audio: np.ndarray):
    """Save 32-bit float WAV for ffmpeg 24-bit mastering."""
    peak = np.max(np.abs(audio))
    if peak > 0.95:
        audio = audio * (0.90 / peak)
    wavfile.write(path, SR, audio.astype(np.float32))


# Chord voicings in F Major
CHORDS = {
    "Fmaj7": ["F2", "C3", "E3", "A3", "C4"],
    "C/E": ["E2", "C3", "G3", "C4", "E4"],
    "Dm9": ["D2", "A2", "E3", "F3", "A3", "C4"],
    "Bbmaj7": ["Bb2", "F3", "A3", "D4"],
}

PAD_CHORDS = {
    "Fmaj7": ["F3", "A3", "C4", "E4"],
    "C/E": ["E3", "G3", "C4", "E4"],
    "Dm9": ["D3", "F3", "A3", "E4"],
    "Bbmaj7": ["Bb2", "D3", "F3", "A3"],
}

ARPEGGIO_NOTES = {
    "Fmaj7": ["F3", "C4", "E4", "A4", "C4", "E4", "A4", "C4"],
    "C/E": ["E3", "C4", "G4", "E4", "C4", "G4", "E4", "C4"],
    "Dm9": ["D3", "A3", "E4", "F4", "A3", "E4", "F4", "A3"],
    "Bbmaj7": ["Bb2", "F3", "A3", "D4", "F3", "A3", "D4", "F3"],
}


def add_motif(buf: np.ndarray, start_s: float, vel: float = 0.65, loop_wrap: bool = False):
    """Core melodic motif (2 bars = 8 beats) on felt piano."""
    # Bar 1: A4(0.5) C5(0.5) D5(1.5) C5(0.5) A4(1.0)
    # Bar 2: G4(0.5) A4(0.5) F4(2.5)
    notes = [
        ("A4", 0.0, 0.55),
        ("C5", 0.5, 0.55),
        ("D5", 1.0, 1.45),
        ("C5", 2.5, 0.55),
        ("A4", 3.0, 0.95),
        ("G4", 4.0, 0.55),
        ("A4", 4.5, 0.55),
        ("F4", 5.0, 2.50),
    ]
    for name, b_off, b_dur in notes:
        n_audio = felt_piano_note(name, b_dur * BEAT, vel=vel)
        add_stereo(buf, n_audio, start_s + b_off * BEAT, loop_wrap=loop_wrap)


def build_intro():
    """FCL_01_intro: 15.0 s. Delicate start, motif, warm guitar, smooth fade-out for voice."""
    dur = 15.0
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(101)

    # Pad progression across 4.5 bars
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Fmaj7"], BAR * 1.15, vel=0.30, fade_in_s=1.0, fade_out_s=0.6), 0.0)
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["C/E"], BAR * 1.15, vel=0.34, fade_in_s=0.5, fade_out_s=0.6), BAR * 1.0)
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Dm9"], BAR * 1.15, vel=0.34, fade_in_s=0.5, fade_out_s=0.6), BAR * 2.0)
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Bbmaj7"], BAR * 0.85, vel=0.30, fade_in_s=0.4, fade_out_s=0.7), BAR * 3.0)
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Fmaj7"], 3.8, vel=0.26, fade_in_s=0.5, fade_out_s=2.2), 11.2)

    # Opening delicate motif teaser (Bar 1)
    add_stereo(buf, felt_piano_note("A4", 0.5 * BEAT, vel=0.48), 0.5 * BEAT)
    add_stereo(buf, felt_piano_note("C5", 0.5 * BEAT, vel=0.52), 1.0 * BEAT)
    add_stereo(buf, felt_piano_note("D5", 1.8 * BEAT, vel=0.56), 1.5 * BEAT)

    # Guitar arpeggios enter softly at Bar 2
    for bar_idx, chord in enumerate(["C/E", "Dm9", "Bbmaj7"], start=1):
        arp = ARPEGGIO_NOTES[chord]
        for step in range(8):
            t_pos = bar_idx * BAR + step * (0.5 * BEAT)
            if t_pos < 12.8:
                g = acoustic_guitar_note(arp[step], 0.9 * BEAT, vel=0.42, pan=0.20, rng=rng)
                add_stereo(buf, g, t_pos)

    # Full motif at Bar 2 (3.333 s -> 10.0 s)
    add_motif(buf, BAR * 1.0, vel=0.64)

    # Gentle piano bass support
    add_stereo(buf, felt_piano_note("F2", 2.5 * BEAT, vel=0.42), 0.0)
    add_stereo(buf, felt_piano_note("E2", 2.5 * BEAT, vel=0.45), BAR * 1.0)
    add_stereo(buf, felt_piano_note("D2", 2.5 * BEAT, vel=0.45), BAR * 2.0)
    add_stereo(buf, felt_piano_note("Bb1", 2.5 * BEAT, vel=0.40), BAR * 3.0)

    out = apply_fdn_reverb(buf, wet=0.26, rt60_scale=0.83)

    # Smooth ducking/fade-out from 10.8 s to 15.0 s for voiceover entry
    fade_start = int(10.8 * SR)
    fade_len = len(out) - fade_start
    fade_curve = 0.5 * (1.0 + np.cos(math.pi * np.arange(fade_len) / fade_len))
    out[fade_start:] *= fade_curve[:, None]
    save_float_wav(f"{OUT_DIR}/FCL_01_intro.wav", out)


def build_fondo():
    """FCL_02_fondo: 120.0 s (36 bars) seamless loop. Very discreet bed for voice."""
    dur = 120.0  # Exact 36 bars at 72 BPM
    # Render 2x loop for circular reverb tail wrap, then take 2nd half
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(202)

    prog = ["Fmaj7", "C/E", "Dm9", "Bbmaj7"]
    for bar_idx in range(36):
        chord = prog[bar_idx % 4]
        t_bar = bar_idx * BAR

        # Soft low-passed pad
        pad = ambient_pad_chord(
            PAD_CHORDS[chord],
            BAR * 1.12,
            vel=0.25,
            fade_in_s=0.6,
            fade_out_s=0.6,
            cutoff_hz=720.0,
        )
        add_stereo(buf, pad, t_bar, loop_wrap=True)

        # Gentle, steady fingerpicked guitar (lower-mid register, unobtrusive)
        arp = ARPEGGIO_NOTES[chord]
        for step in [0, 1, 2, 3, 4, 5, 6, 7]:
            # Subtle humanization
            vel_g = 0.30 if step % 2 == 0 else 0.24
            g = acoustic_guitar_note(arp[step], 0.85 * BEAT, vel=vel_g, pan=0.16, rng=rng)
            add_stereo(buf, g, t_bar + step * (0.5 * BEAT), loop_wrap=True)

        # Sparse, soft felt piano root every 2 bars (no lead melody)
        if bar_idx % 2 == 0:
            root = CHORDS[chord][0]
            p_root = felt_piano_note(root, 2.8 * BEAT, vel=0.34, brightness=0.72)
            add_stereo(buf, p_root, t_bar, loop_wrap=True)
            fifth = CHORDS[chord][1]
            p_fifth = felt_piano_note(fifth, 1.8 * BEAT, vel=0.26, brightness=0.70)
            add_stereo(buf, p_fifth, t_bar + 2.0 * BEAT, loop_wrap=True)

    # Double buffer for seamless circular reverb tail
    double_buf = np.vstack([buf, buf])
    double_rev = apply_fdn_reverb(double_buf, wet=0.24, rt60_scale=0.82)
    out = double_rev[len(buf) :]
    save_float_wav(f"{OUT_DIR}/FCL_02_fondo.wav", out)


def build_transicion():
    """FCL_03_transicion: 4.0 s. Brief, gentle motif fragment."""
    dur = 4.0
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(303)

    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Bbmaj7"], 1.8, vel=0.26, fade_in_s=0.4, fade_out_s=0.6), 0.0)
    add_stereo(buf, ambient_pad_chord(PAD_CHORDS["Fmaj7"], 2.6, vel=0.28, fade_in_s=0.5, fade_out_s=1.4), 1.2)

    # Motif fragment: A4 -> C5 -> F5 (warm resolution)
    add_stereo(buf, felt_piano_note("A4", 0.5 * BEAT, vel=0.55), 0.15)
    add_stereo(buf, felt_piano_note("C5", 0.5 * BEAT, vel=0.60), 0.15 + 0.5 * BEAT)
    add_stereo(buf, felt_piano_note("F5", 2.0 * BEAT, vel=0.62), 0.15 + 1.0 * BEAT)

    # Soft guitar chord arpeggio
    for idx, n in enumerate(["F3", "C4", "A4"]):
        add_stereo(buf, acoustic_guitar_note(n, 1.6, vel=0.38, pan=0.22, rng=rng), 0.15 + idx * 0.14)

    out = apply_fdn_reverb(buf, wet=0.28, rt60_scale=0.80)
    # Clean fade-out at end
    fo_n = int(0.65 * SR)
    out[-fo_n:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n)))[:, None]
    save_float_wav(f"{OUT_DIR}/FCL_03_transicion.wav", out)


def build_campanilla():
    """FCL_04_campanilla: 1.5 s. Warm, non-harsh chime for key ideas."""
    dur = 1.5
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)

    # 2-note warm chime derived from motif interval (C5 -> F5) + soft F4 felt bed
    add_stereo(buf, warm_chime_note("C5", dur_s=0.95, vel=0.60, pan=-0.10), 0.03)
    add_stereo(buf, warm_chime_note("F5", dur_s=1.15, vel=0.68, pan=0.10), 0.22)
    add_stereo(buf, felt_piano_note("F4", dur_s=0.75, vel=0.32, brightness=0.80), 0.22)

    out = apply_fdn_reverb(buf, wet=0.22, rt60_scale=0.72)
    fo_n = int(0.30 * SR)
    out[-fo_n:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n)))[:, None]
    save_float_wav(f"{OUT_DIR}/FCL_04_campanilla.wav", out)


def build_reto():
    """FCL_05_reto: 30.0 s (9 bars) seamless loop. Slightly brighter and motivating."""
    dur = 30.0  # Exact 9 bars at 72 BPM
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(505)

    # 9-bar uplifting progression: 4 + 4 + 1 turnaround
    prog = ["Fmaj7", "C/E", "Dm9", "Bbmaj7", "Fmaj7", "C/E", "Dm9", "Bbmaj7", "C/E"]
    for bar_idx, chord in enumerate(prog):
        t_bar = bar_idx * BAR

        # Brighter pad
        pad = ambient_pad_chord(
            PAD_CHORDS[chord],
            BAR * 1.10,
            vel=0.26,
            fade_in_s=0.45,
            fade_out_s=0.50,
            cutoff_hz=1150.0,
        )
        add_stereo(buf, pad, t_bar, loop_wrap=True)

        # Motivating acoustic guitar pattern (8th notes with gentle accent on 1, 2.5, 4)
        arp = ARPEGGIO_NOTES[chord]
        for step in range(8):
            vel_g = 0.50 if step in (0, 3, 6) else 0.36
            g = acoustic_guitar_note(arp[step], 0.75 * BEAT, vel=vel_g, pan=0.22, rng=rng)
            add_stereo(buf, g, t_bar + step * (0.5 * BEAT), loop_wrap=True)

        # Very light shaker on off-beats
        for beat_i in range(4):
            sh = soft_shaker_hit(vel=0.18, pan=-0.24, rng=rng)
            add_stereo(buf, sh, t_bar + (beat_i + 0.5) * BEAT, loop_wrap=True)

        # Supportive piano bass pulse on beats 1 and 3
        root = CHORDS[chord][0]
        add_stereo(buf, felt_piano_note(root, 1.5 * BEAT, vel=0.46), t_bar, loop_wrap=True)
        add_stereo(buf, felt_piano_note(root, 1.2 * BEAT, vel=0.38), t_bar + 2.0 * BEAT, loop_wrap=True)

    # Uplifting motif variation in bars 1-2 and bars 5-6
    add_motif(buf, 0.0, vel=0.60, loop_wrap=True)
    add_motif(buf, BAR * 4.0, vel=0.64, loop_wrap=True)
    # Ascending turnaround in bar 9
    for idx, (n, off) in enumerate([("G4", 0.0), ("A4", 1.0), ("C5", 2.0), ("E5", 3.0)]):
        add_stereo(buf, felt_piano_note(n, 0.9 * BEAT, vel=0.56), BAR * 8.0 + off * BEAT, loop_wrap=True)

    double_buf = np.vstack([buf, buf])
    double_rev = apply_fdn_reverb(double_buf, wet=0.22, rt60_scale=0.78)
    out = double_rev[len(buf) :]
    save_float_wav(f"{OUT_DIR}/FCL_05_reto.wav", out)


def build_outro():
    """FCL_06_outro: 20.0 s (6 bars). Retakes motif, grows gently, natural ending."""
    dur = 20.0  # Exact 6 bars at 72 BPM
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(606)

    prog = ["Fmaj7", "C/E", "Dm9", "Bbmaj7", "Fmaj7", "Fmaj7"]
    for bar_idx, chord in enumerate(prog):
        t_bar = bar_idx * BAR
        pad_vel = 0.28 if bar_idx < 2 else (0.36 if bar_idx < 4 else 0.24)
        fo = 2.6 if bar_idx == 5 else 0.6
        pad = ambient_pad_chord(PAD_CHORDS[chord], BAR * 1.15, vel=pad_vel, fade_in_s=0.5, fade_out_s=fo, cutoff_hz=1100.0)
        add_stereo(buf, pad, t_bar)

        # Guitar arpeggios stop naturally at bar 5 beat 1
        if bar_idx < 4:
            arp = ARPEGGIO_NOTES[chord]
            for step in range(8):
                vel_g = 0.42 if bar_idx < 2 else 0.48
                g = acoustic_guitar_note(arp[step], 0.9 * BEAT, vel=vel_g, pan=0.20, rng=rng)
                add_stereo(buf, g, t_bar + step * (0.5 * BEAT))
        elif bar_idx == 4:
            # Final gentle strum on Fmaj7
            for idx, n in enumerate(["F3", "C4", "E4", "A4"]):
                add_stereo(buf, acoustic_guitar_note(n, 3.5, vel=0.40, pan=0.18, rng=rng), t_bar + idx * 0.09)

        # Piano bass
        root = CHORDS[chord][0]
        if bar_idx < 5:
            add_stereo(buf, felt_piano_note(root, 3.0 * BEAT, vel=0.48), t_bar)

    # Motif in bars 1-2, then richer octave motif in bars 3-4
    add_motif(buf, 0.0, vel=0.60)
    add_motif(buf, BAR * 2.0, vel=0.66)
    # Gentle octave reinforcement on bars 3-4
    for name, off, b_dur in [("A5", 0.0, 0.55), ("C6", 0.5, 0.55), ("D5", 1.0, 1.45), ("A4", 4.5, 0.55), ("F4", 5.0, 2.5)]:
        add_stereo(buf, felt_piano_note(name, b_dur * BEAT, vel=0.38), BAR * 2.0 + off * BEAT)

    # Final resolution in bars 5-6 (natural ring-out)
    add_stereo(buf, felt_piano_note("A4", 1.0 * BEAT, vel=0.52), BAR * 4.0)
    add_stereo(buf, felt_piano_note("G4", 1.0 * BEAT, vel=0.48), BAR * 4.0 + 1.0 * BEAT)
    add_stereo(buf, felt_piano_note("F4", 4.5 * BEAT, vel=0.54), BAR * 4.0 + 2.0 * BEAT)
    add_stereo(buf, felt_piano_note("C4", 4.5 * BEAT, vel=0.40), BAR * 4.0 + 2.0 * BEAT)
    add_stereo(buf, felt_piano_note("F2", 4.5 * BEAT, vel=0.44), BAR * 4.0 + 2.0 * BEAT)

    out = apply_fdn_reverb(buf, wet=0.28, rt60_scale=0.84)
    # Natural decay fade out over last 1.8 s
    fo_n = int(1.8 * SR)
    out[-fo_n:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n)))[:, None]
    save_float_wav(f"{OUT_DIR}/FCL_06_outro.wav", out)


def build_logo():
    """FCL_00_logo: 5.0 s. Netflix-style warm sonic logo / ident with the FCL motif."""
    dur = 5.0
    buf = np.zeros((int(dur * SR), 2), dtype=np.float64)
    rng = np.random.default_rng(707)

    # Signature "ta-dum" warm double-pulse (0.08 s & 0.34 s) using low felt piano + muted guitar
    add_stereo(buf, felt_piano_note("F2", 0.30, vel=0.58, brightness=0.85), 0.08)
    add_stereo(buf, acoustic_guitar_note("F3", 0.30, vel=0.45, pan=-0.10, rng=rng), 0.08)

    add_stereo(buf, felt_piano_note("F2", 2.20, vel=0.72, brightness=0.95), 0.34)
    add_stereo(buf, felt_piano_note("C3", 2.00, vel=0.55, brightness=0.90), 0.34)
    add_stereo(buf, acoustic_guitar_note("F3", 2.00, vel=0.52, pan=0.12, rng=rng), 0.34)

    # Lush wide Fmaj7 pad bloom peaking around 1.6 - 2.2 s
    add_stereo(
        buf,
        ambient_pad_chord(["F3", "A3", "C4", "E4", "A4"], 4.1, vel=0.38, fade_in_s=0.45, fade_out_s=2.2, cutoff_hz=1450.0),
        0.34,
    )

    # Core motif bloom on felt piano + warm chime shimmer (A4 -> C5 -> F5)
    add_stereo(buf, felt_piano_note("A4", 0.45, vel=0.58), 0.55)
    add_stereo(buf, felt_piano_note("C5", 0.45, vel=0.62), 0.85)
    add_stereo(buf, felt_piano_note("F5", 2.20, vel=0.68), 1.15)
    add_stereo(buf, warm_chime_note("F5", dur_s=1.80, vel=0.42, pan=0.15), 1.15)
    add_stereo(buf, warm_chime_note("C5", dur_s=1.40, vel=0.28, pan=-0.15), 1.15)

    out = apply_fdn_reverb(buf, wet=0.30, rt60_scale=0.86)
    # Natural decay fade-out over the last 1.2 s
    fo_n = int(1.2 * SR)
    out[-fo_n:] *= (0.5 * (1.0 + np.cos(math.pi * np.arange(fo_n) / fo_n)))[:, None]
    save_float_wav(f"{OUT_DIR}/FCL_00_logo.wav", out)


if __name__ == "__main__":
    print("Generating FCL_00_logo...")
    build_logo()
    print("Generating FCL_01_intro...")
    build_intro()
    print("Generating FCL_02_fondo...")
    build_fondo()
    print("Generating FCL_03_transicion...")
    build_transicion()
    print("Generating FCL_04_campanilla...")
    build_campanilla()
    print("Generating FCL_05_reto...")
    build_reto()
    print("Generating FCL_06_outro...")
    build_outro()
    print("Done generating raw 48kHz stereo float WAVs.")
