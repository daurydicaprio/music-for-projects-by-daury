#!/usr/bin/env python3
"""
Master raw 32-bit float WAVs to 48kHz 24-bit stereo WAVs with consistent loudness
and zero clipping using ffmpeg two-pass loudnorm, then verify with ffprobe & ffmpeg.
"""

import json
import os
import re
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "raw")
OUT_DIR = os.path.join(BASE, "out")
os.makedirs(OUT_DIR, exist_ok=True)

PIECES = [
    ("FCL_00_logo.wav", 5.0),
    ("FCL_01_intro.wav", 15.0),
    ("FCL_02_fondo.wav", 120.0),
    ("FCL_03_transicion.wav", 4.0),
    ("FCL_04_campanilla.wav", 1.5),
    ("FCL_05_reto.wav", 30.0),
    ("FCL_06_outro.wav", 20.0),
]

TARGET_I = -16.0
TARGET_TP = -1.5
TARGET_LRA = 11.0


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


def master_piece(filename: str):
    in_path = os.path.join(RAW_DIR, filename)
    out_path = os.path.join(OUT_DIR, filename)

    # Pass 1: measure loudness
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", in_path,
            "-af", f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm JSON for {filename}:\n{p1.stderr}")
    stats = json.loads(m.group(0))

    # Pass 2: linear loudnorm + 48kHz 24-bit stereo PCM
    af = (
        f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    run([
        "ffmpeg", "-y", "-i", in_path,
        "-af", af,
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le",
        out_path,
    ])
    print(f"Mastered {filename} (input_i={stats['input_i']}, input_tp={stats['input_tp']})")


def verify_piece(filename: str, expected_dur: float):
    path = os.path.join(OUT_DIR, filename)
    probe = run([
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration",
        "-of", "json",
        path,
    ])
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "pcm_s24le", f"{filename}: bad codec {stream['codec_name']}"
    assert int(stream["sample_rate"]) == 48000, f"{filename}: bad SR {stream['sample_rate']}"
    assert int(stream["channels"]) == 2, f"{filename}: bad channels {stream['channels']}"
    assert int(stream["bits_per_raw_sample"]) == 24, f"{filename}: bad bits {stream['bits_per_raw_sample']}"
    dur = float(stream["duration"])
    assert abs(dur - expected_dur) < 0.02, f"{filename}: bad duration {dur} != {expected_dur}"

    # Check true peak & loudness
    p = subprocess.run(
        [
            "ffmpeg", "-i", path,
            "-af", "ebur128=peak=true,astats=metadata=1:reset=0",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    i_match = re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", p.stderr)
    tp_match = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", p.stderr)
    clip_match = re.findall(r"Number of clipped samples:\s*(\d+)", p.stderr)

    lufs = i_match[-1] if i_match else "N/A"
    tp = tp_match[-1] if tp_match else "N/A"
    clips = sum(int(c) for c in clip_match)
    assert clips == 0, f"{filename}: {clips} clipped samples!"
    print(f"VERIFIED {filename}: 48kHz 24-bit stereo | dur={dur:.3f}s | I={lufs} LUFS | TP={tp} dBFS | clips={clips}")


if __name__ == "__main__":
    for fname, _ in PIECES:
        master_piece(fname)
    print("\n--- Verification ---")
    for fname, exp_d in PIECES:
        verify_piece(fname, exp_d)
