"""Fetch the selected audio rendition only, or use a pre-existing recording."""

import contextlib
import math
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .settings import CACHE, cache_key, read
from .video import PART, VIDEO, check, ffmpeg, part, tracks


def audio_tracks(iframe, url):
    for attempt in range(3):
        try:
            return tracks(iframe, url, audio_only=True)
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response.status_code not in (
                408,
                500,
                502,
                503,
                504,
            ):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


class LongerRecording(Exception):
    """Report an underestimated track before fetching its bytes."""

    def __init__(self, seconds):
        self.seconds = math.ceil(seconds)


def check_duration(seconds, limit):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("bad-duration")
    if seconds > limit:
        raise LongerRecording(seconds)


@contextlib.contextmanager
def recording(job, *, limit=math.inf):
    key, t, r = job
    name = cache_key(key, r)
    for local in (VIDEO / f"{name}.mp4", PART / f"{name}.mp4"):
        if not local.is_file():
            continue
        seconds = r.get("duration_video") or read(CACHE / "sizes" / f"{name}.json")["seconds"]
        seconds = float(seconds)
        check_duration(seconds, limit)
        check(local, seconds)
        yield local, float(seconds), "local"
        return
    player, seconds, streams = audio_tracks(t, r["url"])
    seconds = float(seconds)
    check_duration(seconds, limit)
    if len(streams) != 1:
        raise ValueError("expected-audio")
    size = sum(end - start for _, start, end in streams[0])
    if shutil.disk_usage(".").free < 2 * size + 1_000_000_000:
        raise ValueError("space")
    root = CACHE / "speech"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=key + "-") as tmp:
        folder = Path(tmp)
        tasks = [
            (url, start, end, player, folder / f"{n}.part")
            for n, (url, start, end) in enumerate(streams[0])
        ]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(part, tasks))
        out = folder / "audio.m4a"
        with out.open("wb") as f:
            for *_, src in tasks:
                with src.open("rb") as stream:
                    shutil.copyfileobj(stream, f, 1024 * 1024)
                src.unlink()
        if out.stat().st_size != size:
            raise ValueError("truncated")
        info = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(out)], capture_output=True
        ).stderr.decode(errors="replace")
        if "Video: " in info or "Audio: " not in info:
            raise ValueError("expected-audio")
        print("AUDIO", key, size, "bytes", round(seconds), "sec", flush=True)
        yield out, float(seconds), "audio"
    print("CLEANED", key, flush=True)
