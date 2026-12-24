"""One FFmpeg decode into a named Windows mapping shared by both readers."""

import mmap
import secrets
import subprocess
from contextlib import contextmanager

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

RATE = 16000
BYTES_PER_SECOND = RATE * 4


def samples(name, size):
    # Keep the mapping alive via the ndarray's base until the last reader exits.
    view = mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_READ)
    return np.frombuffer(view, dtype="<f4")


@contextmanager
def decoded(source, seconds):
    limit = int(seconds + max(5, seconds * 0.002) + 1) * BYTES_PER_SECOND
    name = "Local\\AntonovSpeech_" + secrets.token_hex(16)
    with mmap.mmap(-1, limit, tagname=name, access=mmap.ACCESS_WRITE) as buf:
        args = [
            get_ffmpeg_exe(),
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(source),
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
        size = 0
        with subprocess.Popen(
            args, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW
        ) as proc:
            try:
                with memoryview(buf) as dest:
                    while size < limit:
                        n = proc.stdout.readinto(dest[size : size + 1048576])
                        if not n:
                            break
                        size += n
                if size >= limit:
                    raise ValueError("oversized-pcm")
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise ValueError("decode-failed")
        if not size or size % 4 or abs(size / BYTES_PER_SECOND - seconds) > max(3, seconds * 0.001):
            raise ValueError("duration-error")
        yield name, size
