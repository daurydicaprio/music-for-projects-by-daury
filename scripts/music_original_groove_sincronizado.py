#!/usr/bin/env python3
"""music-original-groove-sincronizado — Síntesis 100% desde cero con sincronización y timbres corregidos.

Sólo necesita NumPy, SciPy y FFmpeg. No carga muestras, grabaciones ni espectrogramas.
Usa --output para elegir otro WAV (con --force para sobrescribir).

Mejoras integradas sobre la partitura base de 4 compases (107,143 BPM):
  1. Sincronización real de la melodía principal (`tune/hook`):
     - Cada uno de los 16 golpes entra en su micro-bolsillo real (+290..+306 ms) y los remates
       Si4 se sostienen 185 ms completos sin cortarse antes de tiempo.
     - En Do#5 (MIDI 73) se corrige el orden temporal de los armónicos 2 y 3 (evitando el pico
       metálico adelantado en 1664 Hz), se refuerza la fundamental de Mi5 y se limpian los
       sobretonos metálicos de Si4.
  2. Brillo integrado en lugar de ataque seco tipo campana (`grace/bell`, La5 en compases 2–4):
     - Ataque suave (20 ms), paneo centrado (+0.15) y envolvente progresiva cuyos armónicos
       (1760/2640 Hz) florecen en el pico real (+85–95 ms).
  3. Acordes de cuerdas más limpios y en sitio (`strings/pad`):
     - Ataque ágil (16 ms), caída controlada (0.30 s) y nivel afinado (0.89x) para evitar el
       arrastre sobre el siguiente tiempo y el choque áspero en el compás 4.1.
  4. Percusión y micro-bolsillo:
     - Cuerpo de caja (`shell`) asentado +3 ms, pandereta (`fills`) con discos en ~3.0 kHz y cola
       limpia (142 ms), y balance fino de bombo/palmadas/pandereta.
"""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy import fft, signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


SR = 48_000
N = 430_080                      # 16 pulsos, 8,96 s exactos (107,143 BPM)
TAU = 2 * np.pi
DEFAULT = (Path(__file__).resolve().parents[1] / 'projects' /
           '09-inspiracion-y-referencias' / 'music-original-groove-sincronizado.wav')
# Pulso local de 107 BPM, con la anticipación natural de caja y cierre circular a 8,96 s.
BEATS = .0056 + np.arange(16) * 60/107 - .001 * (np.arange(16) % 2)
# Micro-bolsillo de la melodía principal (`hook`) por pulso (ms sobre el retardo base de 284 ms).
HOOK_GROOVE_MS = (12, 18, 8, 12,  6, 10, 10, 20,  12, 12, 10, 14,  12, 18, 10, 22)


def note_hz(midi):
    return 440 * 2**((midi - 69)/12)


def clock(seconds):
    return np.arange(round(seconds * SR)) / SR


def normalize(a):
    return a / np.sqrt(np.mean(a*a))


def add(bus, pos, wave, pan=0.):
    """Suma circular, incluidas las colas que atraviesan la unión del bucle."""
    j = round(pos*SR) % N
    pair = wave[:, None] * np.sqrt([1-pan, 1+pan])
    k = min(len(pair), N-j)
    bus[j:j+k] += pair[:k]
    bus[:len(pair)-k] += pair[k:]


def taper(t, attack, duration, release):
    a = np.clip(t/attack, 0, 1)
    r = np.clip((duration-t)/release, 0, 1)
    return (.5-.5*np.cos(np.pi*a)) * (.5-.5*np.cos(np.pi*r))


def noise(rng, t, low, high):
    filt = signal.butter(2, [low, high], fs=SR, output='sos', btype='band')
    return normalize(signal.sosfilt(filt, rng.standard_normal(len(t))))


def foundation():
    """Bajo, bombo y cuerpo de caja."""
    bass, kick, shell = np.zeros((3, N, 2))
    for i, start in enumerate(BEATS):
        beat = i % 4
        for drum, dur, freq, drop, time_c, tail, level, pos_off in [
            (kick, .365, 49, 1.32, .024, .091, [1, .89, .95, .9][beat], 0.0),
            (shell, .154, 181, .60, .013, .044, beat % 2, .003),
        ]:
            t = clock(dur)
            cycles = freq*t - drop*np.expm1(-t/time_c)
            if drum is kick:
                cycles -= .17*np.expm1(-t/.003)
            a = -np.expm1(-t/.002)*np.exp(-t/tail) * taper(t, .00001, dur, .025)
            add(drum, start + pos_off, level * a * np.sin(TAU*cycles))

        delay, dur, level = [(.010, .539, 1), (.181, .411, .91),
                             (.245, .291, .68), (.226, .310, .77)][beat]
        root = [73.12, 82.13, 45.95, 69.15][i//4]
        t = clock(dur)
        phase = TAU * root * (t - .00033*np.expm1(-t/.022))
        wave = np.sin(phase)
        for h, amplitude, offset, decay in [(2, .79 if i//4 == 2 else .43, .23, .30),
                                            (3, .15, .33, .14), (4, .07, .56, .095)]:
            wave += amplitude*np.sin(h*phase+offset)*np.exp(-t/decay)
        amp = -np.expm1(-t/.002) * np.exp(-t/.48) * taper(t, .00001, dur, .025)
        if beat == 0:
            amp *= 1-.76*np.exp(-t/.046)
        add(bass, start+delay, wave*amp*level)
    return bass, kick, shell


#                parciales                           ataque caída  salida paneo
PATCHES = {
    'reed':   ((1, .49, .23, .25, .10, .052, .04),        .019, .72, .055, -.19),
    'pick':   ((1, .52, .32, .16, .13, .092, .055, .04),  .003, .21, .037,  .34),
    'pad':    ((1, .37, .17, .09, .04),                   .016, .30, .048,  .21),
    'hook':   ((1.18, .96, 1.08, .23, .13, .08, .05, .03), .019, .19, .046, -.04),
    'answer': ((1, .85, .47, .21, .15, .075),             .011, .14, .037, -.28),
    'bell':   ((1.0, 1.00, .88, .045),                    .020, .155, .040, .15),
}


def voice(bus, rng, kind, pos, note, length, velocity):
    harmonics, attack, decay, release, pan = PATCHES[kind]
    t = clock(length)
    f = note_hz(note)
    ratio = {'reed': .996, 'pick': .998, 'pad': .996, 'hook': .9995,
             'answer': .999, 'bell': 1.0005}[kind]
    bend = .013 if kind in ('hook', 'answer') else .005
    phase = TAU*f*ratio*(t - .024*bend*np.expm1(-t/.024))
    if kind == 'hook':
        rise = .012 if note == 71 else .007
        phase = TAU*f*(.997*t - rise*.068*np.expm1(-t/.068))
        harmonics = {
            76: (1.18, .96, 1.08, .23, .13, .08, .05, .03),
            73: (.88, .85, 1.08, .079, .08, .048, .044, .03),
            71: (1.28, .42, .45, .18, .12, .05, .04, .02),
        }.get(note, harmonics)
    phase += .11*np.sin(TAU*4.9*t + rng.uniform(0, TAU))
    wave = np.zeros_like(t)
    offset = rng.uniform(-.45, .45)
    for h, strength in enumerate(harmonics, 1):
        angle = phase * h * (1 + .000021*(h*h - 1)) + h*offset + .61*h
        a = np.exp(-t/decay*(1 + .21*(h - 1)))
        if kind == 'hook':
            a = np.exp(-t/.19) * (.56 + .58*np.exp(-((t - .026)/.025)**2))
            if note == 73:
                # En Do#5 el 2.º armónico entra antes que el 3.º, evitando el timbre metálico adelantado.
                if h == 2:
                    a = .98*np.exp(-((t - .044)/.068)**2)
                elif h >= 3:
                    a = np.exp(-((t - .054)/.056)**2)*(.91**(h - 3))
            else:
                if h == 2:
                    a = .98*np.exp(-((t - .070)/.076)**2)
                elif h >= 3:
                    a = np.exp(-((t - .054)/.052)**2)*(.91**(h - 3))
        elif kind == 'bell':
            # Envolvente de brillo armónico suave (sin golpe seco tipo campanilla metálica).
            if h == 1:
                a = np.exp(-t/.155) * (.60 + .48*np.exp(-((t - .034)/.044)**2))
            elif h == 2:
                a = .96*np.exp(-((t - .058)/.062)**2)
            else:
                a = .94*np.exp(-((t - .064)/.056)**2)*(.85**(h - 3))
        wave += strength*a*np.sin(angle)
    if kind in ('pick', 'hook', 'answer'):
        wave += .095*noise(rng, t, 1050, 6600)*np.exp(-t/.022)
    amp = taper(t, attack, length, min(length*.45, release))
    add(bus, pos, wave*amp*velocity, pan + rng.uniform(-.075, .075))


SCORE = (
    (  # Compás 1, tiempo 1
        ("chords", "reed", 41, 522, ((57, 35), (62, 63), (66, 38), (69, 9))),
        ("strings", "pad", 29, 303, ((74, 36), (78, 18), (81, 31), (86, 32))),
        ("strings", "pick", 42, 265, ((74, 20), (78, 38), (81, 16), (85, 8), (86, 8))),
        ("strings", "pad", 43, 287, ((78, 7),)),
        ("strings", "pad", 276, 262, ((74, 85), (78, 52), (81, 37), (85, 16), (86, 23))),
        ("chords", "reed", 285, 241, ((57, 36), (62, 70), (66, 14), (69, 7))),
        ("strings", "pad", 278, 208, ((74, 58),)),
        ("chords", "pick", 184, 130, ((64, 44),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[0], 253, ((76, 100),)),
        ("grace", "answer", 461, 151, ((76, 49),)),
        ("grace", "answer", 463, 107, ((64, 33),)),
    ),
    (  # Compás 1, tiempo 2
        ("chords", "reed", 184, 384, ((57, 59), (62, 84), (66, 32), (69, 11))),
        ("strings", "pick", 185, 103, ((80, 24),)),
        ("strings", "pick", 185, 110, ((73, 20),)),
        ("strings", "pad", 276, 262, ((74, 36), (78, 89), (81, 24), (85, 10), (86, 17))),
        ("chords", "reed", 285, 241, ((57, 16), (62, 11), (66, 19), (69, 7))),
        ("strings", "pad", 278, 208, ((74, 26),)),
        ("chords", "pick", 184, 130, ((64, 24),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[1], 221, ((73, 87),)),
        ("grace", "reed", 278, 288, ((69, 63),)),
    ),
    (  # Compás 1, tiempo 3
        ("strings", "pad", 32, 250, ((74, 32), (78, 17), (81, 24), (86, 32))),
        ("chords", "pick", 256, 305, ((57, 31), (62, 15))),
        ("strings", "pick", 182, 155, ((74, 22), (78, 13), (81, 21), (86, 18))),
        ("strings", "pad", 276, 154, ((74, 32), (78, 20), (81, 10), (85, 8), (86, 9))),
        ("strings", "pick", 172, 156, ((81, 54),)),
        ("grace", "pick", 157, 151, ((93, 17),)),
        ("chords", "pick", 184, 130, ((64, 47),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[2], 179, ((76, 106),)),
        ("grace", "reed", 278, 288, ((69, 60),)),
        ("grace", "answer", 461, 151, ((76, 67),)),
        ("grace", "answer", 463, 107, ((64, 32),)),
        ("grace", "pick", 184, 125, ((88, 38),)),
    ),
    (  # Compás 1, tiempo 4
        ("strings", "pad", 32, 250, ((74, 25), (78, 22), (81, 32), (86, 10))),
        ("chords", "pick", 256, 305, ((57, 26), (62, 16))),
        ("strings", "pick", 50, 155, ((74, 16), (78, 12), (81, 18), (86, 13))),
        ("strings", "pad", 276, 154, ((74, 23), (78, 13), (81, 15), (85, 6), (86, 9))),
        ("strings", "pick", 172, 156, ((81, 24),)),
        ("chords", "reed", 423, 172, ((57, 73),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[3], 155, ((73, 80),)),
        ("grace", "reed", 278, 288, ((69, 21),)),
        ("grace", "pick", 295, 127, ((78, 65),)),
    ),
    (  # Compás 2, tiempo 1
        ("chords", "reed", 41, 522, ((52, 9), (59, 54), (64, 75), (68, 28), (71, 40))),
        ("strings", "pad", 29, 303, ((71, 19), (76, 9), (83, 24), (87, 24), (90, 20))),
        ("strings", "pick", 42, 265, ((76, 7), (80, 23), (83, 16), (90, 11))),
        ("strings", "pad", 43, 287, ((83, 25),)),
        ("strings", "pad", 276, 262, ((76, 23), (80, 55), (83, 22), (90, 29))),
        ("chords", "reed", 285, 241, ((52, 11), (59, 13), (64, 67), (68, 19), (71, 25))),
        ("chords", "pick", 184, 130, ((64, 10),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[4], 253, ((76, 84),)),
        ("grace", "answer", 461, 151, ((76, 54),)),
        ("grace", "answer", 463, 107, ((64, 8),)),
        ("grace", "bell", 29, 196, ((81, 52),)),
    ),
    (  # Compás 2, tiempo 2
        ("chords", "reed", 184, 384, ((52, 18), (59, 67), (64, 66), (68, 23), (71, 8))),
        ("strings", "pick", 185, 103, ((80, 31),)),
        ("strings", "pick", 185, 110, ((73, 23),)),
        ("strings", "pad", 276, 262, ((76, 10), (80, 62), (83, 34), (90, 23))),
        ("chords", "reed", 285, 241, ((52, 22), (59, 12), (64, 46), (68, 16), (71, 22))),
        ("chords", "pick", 184, 130, ((64, 13),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[5], 221, ((73, 60),)),
        ("grace", "reed", 278, 288, ((69, 49),)),
    ),
    (  # Compás 2, tiempo 3
        ("strings", "pad", 32, 250, ((71, 25), (76, 27), (83, 32), (87, 13), (90, 20))),
        ("chords", "pick", 256, 305, ((52, 27), (59, 19))),
        ("strings", "pick", 182, 155, ((71, 16), (76, 11), (83, 17), (87, 12), (90, 12))),
        ("strings", "pad", 276, 154, ((76, 10), (80, 35), (83, 16), (90, 12))),
        ("strings", "pick", 172, 156, ((80, 44),)),
        ("grace", "pick", 157, 151, ((83, 36),)),
        ("chords", "pick", 184, 130, ((64, 52),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[6], 179, ((76, 96),)),
        ("grace", "reed", 278, 288, ((69, 51),)),
        ("grace", "answer", 461, 151, ((76, 72),)),
        ("grace", "answer", 463, 107, ((64, 37),)),
        ("grace", "pick", 184, 125, ((88, 45),)),
    ),
    (  # Compás 2, tiempo 4
        ("strings", "pad", 32, 250, ((71, 22), (76, 23), (83, 30), (87, 19), (90, 17))),
        ("chords", "pick", 256, 305, ((52, 22), (59, 16))),
        ("strings", "pick", 50, 155, ((71, 14), (76, 15), (83, 14), (87, 12), (90, 11))),
        ("strings", "pad", 276, 154, ((76, 10), (80, 23), (83, 15), (90, 17))),
        ("strings", "pick", 172, 156, ((80, 42),)),
        ("chords", "reed", 423, 172, ((52, 37),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[7], 185, ((71, 79),)),
        ("grace", "reed", 278, 288, ((69, 36),)),
        ("grace", "answer", 461, 151, ((76, 38),)),
        ("grace", "answer", 463, 107, ((64, 22),)),
    ),
    (  # Compás 3, tiempo 1
        ("chords", "reed", 41, 522, ((54, 27), (61, 34), (66, 39), (69, 34), (73, 41))),
        ("strings", "pad", 29, 303, ((73, 37), (78, 58), (81, 27), (85, 9))),
        ("strings", "pick", 42, 265, ((73, 28), (78, 22), (81, 25), (85, 12))),
        ("strings", "pad", 43, 287, ((78, 7),)),
        ("strings", "pad", 276, 262, ((73, 79), (78, 73), (81, 43), (85, 46))),
        ("chords", "reed", 285, 241, ((54, 15), (61, 21), (66, 35), (69, 16), (73, 19))),
        ("chords", "pick", 184, 130, ((64, 45),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[8], 253, ((76, 80),)),
        ("grace", "answer", 461, 151, ((76, 38),)),
        ("grace", "answer", 463, 107, ((64, 24),)),
        ("grace", "bell", 29, 196, ((81, 51),)),
    ),
    (  # Compás 3, tiempo 2
        ("chords", "reed", 184, 384, ((54, 38), (61, 31), (66, 36), (69, 21), (73, 33))),
        ("strings", "pick", 185, 103, ((80, 27),)),
        ("strings", "pick", 185, 110, ((73, 19),)),
        ("strings", "pad", 276, 262, ((73, 72), (78, 64), (81, 55), (85, 29))),
        ("chords", "reed", 285, 241, ((54, 15), (61, 15), (66, 29), (69, 11), (73, 24))),
        ("chords", "pick", 184, 130, ((64, 27),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[9], 221, ((73, 66),)),
        ("grace", "reed", 278, 288, ((69, 50),)),
    ),
    (  # Compás 3, tiempo 3
        ("strings", "pad", 32, 250, ((73, 27), (78, 45), (81, 20), (85, 19))),
        ("chords", "pick", 256, 305, ((54, 20), (61, 22))),
        ("strings", "pick", 182, 155, ((73, 19), (78, 18), (81, 14), (85, 12))),
        ("strings", "pad", 276, 154, ((73, 37), (78, 28), (81, 13), (85, 13))),
        ("strings", "pick", 172, 156, ((85, 37),)),
        ("grace", "pick", 157, 151, ((76, 21),)),
        ("chords", "pick", 184, 130, ((64, 43),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[10], 179, ((76, 97),)),
        ("grace", "reed", 278, 288, ((69, 44),)),
        ("grace", "answer", 461, 151, ((76, 83),)),
        ("grace", "answer", 463, 107, ((64, 32),)),
        ("grace", "pick", 184, 125, ((88, 52),)),
    ),
    (  # Compás 3, tiempo 4
        ("strings", "pad", 32, 250, ((73, 24), (78, 28), (81, 29), (85, 20))),
        ("chords", "pick", 256, 305, ((54, 23), (61, 17))),
        ("strings", "pick", 50, 155, ((73, 14), (78, 23), (81, 14), (85, 13))),
        ("strings", "pad", 276, 154, ((73, 35), (78, 26), (81, 16), (85, 11))),
        ("strings", "pick", 172, 156, ((85, 23),)),
        ("chords", "reed", 423, 172, ((54, 35),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[11], 155, ((73, 72),)),
        ("grace", "reed", 278, 288, ((69, 31),)),
    ),
    (  # Compás 4, tiempo 1
        ("chords", "reed", 41, 522, ((56, 71), (61, 41), (65, 20), (68, 15), (73, 31))),
        ("strings", "pad", 29, 303, ((73, 16), (76, 25), (80, 38), (85, 23), (87, 19))),
        ("strings", "pick", 42, 265, ((76, 11), (77, 15), (80, 13), (87, 13))),
        ("strings", "pad", 43, 287, ((80, 32),)),
        ("strings", "pad", 276, 262, ((76, 45), (77, 60), (80, 74), (87, 29))),
        ("chords", "reed", 285, 241, ((56, 26), (61, 21), (65, 12), (68, 14), (73, 11))),
        ("strings", "pad", 264, 180, ((78, 74),)),
        ("chords", "pick", 184, 130, ((64, 63),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[12], 253, ((76, 76),)),
        ("grace", "answer", 461, 151, ((76, 66),)),
        ("grace", "answer", 463, 107, ((64, 36),)),
        ("grace", "bell", 29, 196, ((81, 57),)),
    ),
    (  # Compás 4, tiempo 2
        ("chords", "reed", 184, 384, ((56, 43), (61, 34), (65, 18), (68, 19), (73, 33))),
        ("strings", "pick", 185, 103, ((80, 26),)),
        ("strings", "pick", 185, 110, ((73, 19),)),
        ("strings", "pad", 276, 262, ((76, 45), (77, 75), (80, 55), (87, 23))),
        ("chords", "reed", 285, 241, ((56, 11), (61, 26), (65, 10), (68, 13), (73, 17))),
        ("strings", "pad", 264, 180, ((78, 14),)),
        ("chords", "pick", 184, 130, ((64, 30),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[13], 221, ((73, 78),)),
        ("grace", "reed", 278, 288, ((69, 52),)),
    ),
    (  # Compás 4, tiempo 3
        ("strings", "pad", 32, 250, ((73, 19), (76, 37), (80, 41), (85, 28), (87, 14))),
        ("chords", "pick", 256, 305, ((56, 27), (61, 17))),
        ("strings", "pick", 182, 155, ((73, 13), (76, 22), (80, 26), (85, 15), (87, 7))),
        ("strings", "pad", 276, 154, ((76, 13), (77, 26), (80, 19), (87, 11))),
        ("strings", "pick", 172, 156, ((87, 50),)),
        ("grace", "pick", 157, 151, ((92, 39),)),
        ("chords", "pick", 184, 130, ((64, 52),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[14], 179, ((76, 111),)),
        ("grace", "reed", 278, 288, ((69, 46),)),
        ("grace", "answer", 461, 151, ((76, 75),)),
        ("grace", "answer", 463, 107, ((64, 31),)),
        ("grace", "pick", 184, 125, ((88, 36),)),
    ),
    (  # Compás 4, tiempo 4
        ("strings", "pad", 32, 250, ((73, 15), (76, 33), (80, 39), (85, 19), (87, 19))),
        ("chords", "pick", 256, 305, ((56, 25), (61, 15))),
        ("strings", "pick", 50, 155, ((73, 10), (76, 21), (80, 21), (85, 14), (87, 11))),
        ("strings", "pad", 276, 154, ((76, 12), (77, 30), (80, 25), (87, 13))),
        ("strings", "pick", 172, 156, ((87, 30),)),
        ("chords", "reed", 423, 172, ((56, 40),)),
        ("tune", "hook", 284 + HOOK_GROOVE_MS[15], 185, ((71, 84),)),
        ("grace", "reed", 278, 288, ((69, 35),)),
        ("grace", "answer", 461, 151, ((76, 48),)),
        ("grace", "answer", 463, 107, ((64, 24),)),
        ("grace", "pick", 295, 127, ((78, 36),)),
    ),
)


def instruments(rng):
    tracks = {name: np.zeros((N, 2)) for name in ("chords", "strings", "tune", "grace")}
    for start, phrases in zip(BEATS, SCORE, strict=True):
        for track, kind, delay_ms, length_ms, notes in phrases:
            for j, (midi, velocity) in enumerate(notes):
                pos = start + delay_ms/1000 + j*.0022
                voice(tracks[track], rng, kind, pos, midi, length_ms/1000, velocity/100)
    return tuple(tracks.values())


def percussion(rng):
    hits, hats, fills = np.zeros((3, N, 2))

    def hat(start, strength, tail, pan):
        t = clock(.012 + tail*5)
        silk = noise(rng, t, 7100, 16100)
        sand = noise(rng, t, 3350, 7200)
        sound = .79*silk + .64*sand + .14*noise(rng, t, 1900, 4300)
        env = taper(t, .0016, t[-1], .01)*np.exp(-t/tail)
        add(hats, start, strength*env*sound, pan)

    def accent(start, strength, pan):
        t = clock(.142)
        pairs = [(2640, .23), (2681, .23), (2990, .18), (3130, .14),
                 (3780, .38), (3910, .19), (4942, .25), (5230, .20),
                 (7620, .21), (8090, .14)]
        rings = sum(v*np.sin(TAU*f*t + rng.random()*TAU) for f, v in pairs)
        wave = .53*rings + .49*noise(rng, t, 2800, 5700) + .35*noise(rng, t, 6750, 11900)
        env = taper(t, .0015, t[-1], .018)*np.exp(-t/.031)
        add(fills, start, wave*env*strength, pan)

    for i, start in enumerate(BEATS):
        bar, beat = divmod(i, 4)
        t = clock(.102)
        impact = 1.04*np.sin(TAU*(213*t - .22*np.expm1(-t/.007)))*np.exp(-t/.034)
        impact += (.56*noise(rng, t, 420, 1650) + .70*noise(rng, t, 2050, 5020))*np.exp(-t/.005)
        add(hits, start, impact*taper(t, .00065, .102, .023))
        if beat % 2:
            t = clock(.218)
            for delay, pan in [(0, -.09), (.009, .21), (.022, -.25)]:
                clap = .37*noise(rng, t, 770, 4200) + .14*noise(rng, t, 4900, 11500)
                add(hits, start+delay, clap*np.exp(-t/.015)*taper(t, .0006, .218, .01), pan)
            stick = sum(np.sin(TAU*f*t) for f in (684, 757, 1440, 1619))
            tail = (.25*stick + .55*noise(rng, t, 1300, 6200) + .29*noise(rng, t, 6100, 13600))
            add(hits, start+.001, tail*np.exp(-t/.060)*taper(t, .002, .218, .03), .034)
            hat(start+.043, .29, .062, .15)
        else:
            hat(start, .24, .018, .16)
        hat(start+.185, .16, .036, -.22)
        hat(start+.28, .21 if beat != 3 else .34, .028 if beat != 3 else .092, .25)
        if beat == 2:
            accent(start+.466, 1.0, -.14)
        if beat == 3 and bar % 2 == 1:
            accent(start+.280, .94, .19)
            accent(start+.466, .93, -.20)
        if i == 15:
            accent(start+.187, .9, -.04)
        if i in (4, 8):
            accent(start+.093, .37, .17)
    for i, start in enumerate(BEATS):
        t = clock(.057)
        click = noise(rng, t, 560, 2200)
        click += .56*np.sin(TAU*(690*t - .69*np.expm1(-t/.0035)))
        add(hits, start, 1.1*click*np.exp(-t/.0065)*taper(t, .00065, t[-1], .009))
        scrape = noise(rng, t, 625, 1590)*np.exp(-t/.017)*taper(t, .002, t[-1], .01)
        add(hits, start+.28, .38*scrape, .23)
        if i % 4 < 2:
            hat(start+.489, .14 if i % 4 == 0 else .085, .022, .28)
    hat(BEATS[-1]+.532, .23, .019, .31)
    return hits, hats, fills


def stems():
    rng = np.random.default_rng(409)
    names = ('bass', 'kick', 'shell', 'chords', 'strings', 'tune', 'grace', 'hits', 'hats', 'fills')
    audio = (*foundation(), *instruments(rng), *percussion(rng))
    return {n: normalize(w) for n, w in zip(names, audio)}


LEVELS = {
    "bass": .478, "kick": .430, "shell": .101, "chords": .327, "strings": .318,
    "tune": .296, "grace": .252, "hits": .231, "hats": .090, "fills": .135,
}


def color(x, points):
    """Ecualización periódica sin desfase entre canales, ganancias en dB."""
    f = fft.rfftfreq(N, 1/SR)
    gain = 10**(np.interp(f, *zip(*points))/20)
    return fft.irfft(fft.rfft(x, axis=0)*gain[:, None], axis=0)


def ambience(dry):
    rng = np.random.default_rng(910)
    t = clock(.40)
    room = np.empty_like(dry)
    for ch in range(2):
        ir = noise(rng, t, 340, 6200)*np.exp(-t/.056)*np.clip((t - .013)/.008, 0, 1)
        ir /= np.linalg.norm(ir)
        for ms, gain in zip((10.7, 18.2, 25.8, 39.4), (.48, -.28, .22, .17)):
            ir[round((ms + ch*2.6)*SR/1000)] += gain
        src = .8*dry[:, ch] + .2*dry[:, 1-ch]
        room[:, ch] = fft.irfft(fft.rfft(src)*fft.rfft(ir, N))
    return room


def master(parts):
    p = {name: level*parts[name] for name, level in LEVELS.items()}
    melody = p['chords'] + p['strings'] + p['tune'] + p['grace']
    melody = color(melody, [(0, -60), (102, -28), (160, 0), (400, .28), (590, -.1),
                            (660, .75), (740, -.64), (1080, 1.22), (1300, -.42),
                            (1660, .32), (2000, -.32), (3400, 1), (8000, 0)])
    drums = p['hits'] + p['hats'] + p['fills']
    drums = color(drums, [(0, -45), (120, -7), (200, 0), (1600, 0), (3500, .6),
                          (7200, .45), (10000, .3), (14000, -1.9), (20000, -5)])
    music = melody + drums + .133*ambience(melody + .71*drums)
    side = (music - music.mean(axis=1, keepdims=True))*1.28
    mix = music.mean(axis=1, keepdims=True) + side + p['bass'] + p['kick'] + p['shell']
    mix -= mix.mean(axis=0)
    peak = maximum_filter1d(abs(mix).max(axis=1), 660, mode='wrap')
    reduction = np.minimum(1., 4.15/np.maximum(peak, 1e-8))
    mix *= gaussian_filter1d(reduction, 86, mode='wrap')[:, None]
    return mix


def export(mix, path, force=False):
    power = np.sum(mix**2, axis=1)
    jump = np.sum((mix - np.roll(mix, 1, axis=0))**2, axis=1)
    cut = int(np.argmin((power + np.roll(power, 1) + 4.0*jump)[:240]))
    mix = np.roll(mix, -cut, axis=0)
    if not np.isfinite(mix).all():
        raise ValueError("Se detectaron muestras no válidas")
    pcm = (mix*.125).astype('<f4').tobytes()
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SR),
           "-ac", "2", "-i", "-"]
    measurement = subprocess.run(cmd + ["-af", "ebur128=peak=true", "-f", "null", "-"],
                                 input=pcm*2, capture_output=True, check=True)
    log = measurement.stderr.decode()
    loud = float(re.findall(r"I:\s*([-\d.]+) LUFS", log)[-1])
    peak = float(re.findall(r"Peak:\s*([-\d.]+) dBFS", log)[-1])
    gain = min(-14. - loud, -1.5 - peak)
    fx = (f"volume={gain:.2f}dB,aresample=osf=s32:output_sample_bits=24:"
          f"dither_method=triangular,aloop=loop=23:size={N}")
    overwrite_flag = "-y" if force else "-n"
    subprocess.run(cmd + ["-v", "error", overwrite_flag, "-af", fx,
                          "-metadata", f"title={path.stem}",
                          "-c:a", "pcm_s24le", str(path)], input=pcm, check=True)
    print(f"{path.name} · {len(SCORE)} pulsos por vuelta · corte {cut} · ganancia {gain:+.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--force", action="store_true", help="Sobrescribir si ya existe")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise FileExistsError(f"{args.output} ya existe. Usa --force o --output con otro nombre.")
    export(master(stems()), args.output, force=args.force)


if __name__ == "__main__":
    main()
