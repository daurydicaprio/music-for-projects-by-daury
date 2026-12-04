#!/usr/bin/env python3
"""Master and verify all packs in raw_packs/ -> out_packs/ at 48kHz 24-bit stereo."""

import json
import os
import re
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_PACKS = os.path.join(BASE, "raw_packs")
OUT_PACKS = os.path.join(BASE, "out_packs")


def master_and_verify_one(in_path: str, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", in_path,
            "-af", "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json",
            "-f", "null", "-",
        ],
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
    print(f"OK {os.path.relpath(out_path, OUT_PACKS)}: dur={float(st['duration']):.2f}s | I={lufs} LUFS | TP={tp} dBFS | clips=0")


if __name__ == "__main__":
    for folder in sorted(os.listdir(RAW_PACKS)):
        fdir = os.path.join(RAW_PACKS, folder)
        if not os.path.isdir(fdir):
            continue
        for fname in sorted(os.listdir(fdir)):
            if fname.endswith(".wav"):
                master_and_verify_one(os.path.join(fdir, fname), os.path.join(OUT_PACKS, folder, fname))
