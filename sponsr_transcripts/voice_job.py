"""Compute offline speaker turns for one recording. Contains no network operations."""

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .refine import merge_voices
from .voices import engine, process


def run(source, key, duration, pcm_size=None):
    start = time.time()
    if pcm_size is not None:
        from .shared_pcm import samples

        audio = samples(source, pcm_size)
    else:
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
        audio = np.frombuffer(subprocess.check_output(args), dtype=np.float32)
    seconds = len(audio) / 16000
    if abs(seconds - duration) > max(3, duration * 0.001):
        raise ValueError("incorrect duration")
    path = Path(".cache/turns") / (key + ".json")
    if path.exists():
        turns = json.loads(path.read_text("utf8"))["turns"]
    else:
        turns = process(engine(0.60), audio)
    if not turns:
        raise ValueError("no-speakers")
    turns = merge_voices(audio, turns)
    totals = Counter()
    for x, y, k in turns:
        totals[k] += round(y - x, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"duration": seconds, "turns": turns, "refined": True}), "utf8")
    tmp.replace(path)
    print(
        "VOICES",
        key,
        len(turns),
        {k: round(v, 1) for k, v in totals.items()},
        round(time.time() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2],
        float(sys.argv[3]),
        int(sys.argv[4]) if len(sys.argv) > 4 else None,
    )
