"""Bounded, independent lanes for downloading/decoding, CUDA ASR and CPU diarization."""

import ctypes
import math
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import islice

from .settings import CACHE, PAUSE, cache_key, read, write
from .shared_pcm import decoded
from .speech_source import LongerRecording, recording
from .timed import words_for

MAX_ACTIVE = 6
MAX_SECONDS = 30000
VOICE_WORKERS = 4


def available_mb():
    # MEMORYSTATUSEX begins with two DWORDs, followed by total and free RAM.
    data = (ctypes.c_ulonglong * 8)()
    data[0] = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise ctypes.WinError()
    return data[2] // (1024 * 1024)


def valid_seconds(value):
    # Keep integers as integers. A large JSON integer can overflow float conversion.
    return (type(value) is int and value > 0) or (
        isinstance(value, float) and math.isfinite(value) and value > 0
    )


def cached_seconds(path):
    """An unreadable estimate is optional, even when the file already exists."""
    try:
        data = read(path)
    except (OSError, ValueError, OverflowError, RecursionError):
        return None
    if isinstance(data, dict):
        for field in ("duration", "seconds"):
            value = data.get(field)
            if valid_seconds(value):
                return math.ceil(value)
    return None


def save_duration(path, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, {"seconds": math.ceil(seconds)})


def estimate(job):
    name = cache_key(job[0], job[2])
    for folder in ("durations", "turns", "sizes"):
        seconds = cached_seconds(CACHE / folder / (name + ".json"))
        if seconds is not None:
            return seconds
    duration = job[2].get("duration_video")
    if isinstance(duration, str):
        try:
            duration = float(duration)
        except (ValueError, OverflowError):
            duration = None
    if valid_seconds(duration):
        # Allow the usual one-second margin without rejecting a track at the limit.
        seconds = math.ceil(duration)
        return seconds + 1 if seconds < MAX_SECONDS else seconds
    return 7200.0


@dataclass
class Work:
    job: tuple
    seconds: float
    mode: str = "audio"
    pcm: tuple | None = None
    stack: ExitStack = field(default_factory=ExitStack)
    stages: dict = field(default_factory=dict)
    percent: int = 0
    failure: Exception | None = None

    @property
    def key(self):
        return self.job[0]

    @property
    def cache_key(self):
        return cache_key(self.key, self.job[2])

    def view(self):
        return dict(stages=dict(self.stages), percent=self.percent, seconds=self.seconds)


def prepare(item):
    key = item.key
    words = CACHE / "words" / (item.cache_key + ".json")
    turns = CACHE / "turns" / (item.cache_key + ".json")
    if words.exists() and turns.exists():
        seconds = read(turns)["duration"]
        if not valid_seconds(seconds):
            raise ValueError("bad-duration")
        if seconds > item.seconds:
            raise LongerRecording(seconds)
        item.seconds = seconds
    else:
        source, item.seconds, item.mode = item.stack.enter_context(
            recording(item.job, limit=item.seconds)
        )
        item.pcm = item.stack.enter_context(decoded(source, item.seconds))
        print("DECODED", key, round(item.seconds), item.pcm[1], flush=True)
    # Never replace a damaged estimate with a guess from the feed or the default.
    path = CACHE / "durations" / f"{item.cache_key}.json"
    if path.is_file() and cached_seconds(path) is None:
        save_duration(path, item.seconds)


def recognize(item, model, attempt):
    def progress(value):
        item.percent = value

    words_for(model, item.pcm, item.cache_key, item.seconds, attempt, progress)
    item.percent = 100


def separate(item):
    name, size = item.pcm
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "sponsr_transcripts.voice_job",
            name,
            item.cache_key,
            str(item.seconds),
            str(size),
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
        capture_output=True,
    )
    if result.returncode:
        print(result.stderr.decode("utf8", "replace")[-600:], file=sys.stderr, flush=True)
        raise ValueError("diarization-failed")
    print(result.stdout.decode("utf8", "replace").strip(), flush=True)


def admit(pending, active):
    """Reserve space for the full duration before a worker starts buffering."""
    if not pending or len(active) >= MAX_ACTIVE:
        return None
    used = sum(w.seconds for w in active.values())
    if active and (used >= MAX_SECONDS or available_mb() < 5500):
        return None
    # Give the first jobs priority. Once half the slots are occupied,
    # choose the earliest fit that leaves room for the other available slots.
    window = list(islice(pending, 3 * MAX_ACTIVE))
    slots = MAX_ACTIVE - len(active) if len(active) >= MAX_ACTIVE // 2 else 1
    for count in range(min(slots, len(window)), 0, -1):
        for i, (job, seconds) in enumerate(window):
            if used + seconds > MAX_SECONDS:
                continue
            if count > 1:
                others = sorted(n for j, (_, n) in enumerate(window) if j != i)
                if used + seconds + sum(others[: count - 1]) > MAX_SECONDS:
                    continue
            del pending[i]
            return Work(job, seconds)
    return None


def execute(item, stage, func, args):
    item.stages[stage] = "running"
    start = time.monotonic()
    print("BEGIN", item.key, stage, flush=True)
    func(item, *args)
    print("END", item.key, stage, round(time.monotonic() - start, 2), flush=True)


def run_pass(jobs, active, model, attempt, finish, fail, heartbeat):
    pending = deque()
    for job in jobs:
        if not job[2]["player_id"]:
            fail(job[0], ValueError("missing-player"))
            continue
        seconds = estimate(job)
        if seconds > MAX_SECONDS:
            fail(job[0], ValueError("duration-limit"))
        else:
            pending.append((job, seconds))
    futures = {}
    paused = False
    last_report = 0.0
    signature = None

    def submit(item, stage, func, *args):
        item.stages[stage] = "waiting"
        futures[pools[stage].submit(execute, item, stage, func, args)] = item, stage

    def retire(item):
        try:
            if item.failure is not None:
                fail(item.key, item.failure)
            else:
                finish(item.key, item.job[2], item.seconds, item.mode)
        except Exception as e:
            fail(item.key, e)
        finally:
            item.stack.close()
            del active[item.key]

    try:
        with ExitStack() as resources:
            pools = {
                k: resources.enter_context(ThreadPoolExecutor(n, thread_name_prefix=k))
                for k, n in [("prepare", 1), ("asr", 1), ("voices", VOICE_WORKERS)]
            }
            while pending or active:
                if PAUSE.exists():
                    pending.clear()
                    paused = True
                # A single network worker prefetches ahead of both computing lanes.
                while (item := admit(pending, active)) is not None:
                    active[item.key] = item
                    submit(item, "prepare", prepare)
                if not futures:
                    break
                current = tuple((k, tuple(w.stages.items()), w.percent) for k, w in active.items())
                if current != signature or time.monotonic() - last_report >= 15:
                    heartbeat()
                    signature = current
                    last_report = time.monotonic()
                ready, _ = wait(tuple(futures), timeout=1, return_when=FIRST_COMPLETED)
                # wait returns a set. Keep submission order for simultaneous completions.
                for future in [f for f in futures if f in ready]:
                    item, stage = futures.pop(future)
                    try:
                        future.result()
                    except LongerRecording as e:
                        # No media has been downloaded yet. Resize and reschedule.
                        item.stack.close()
                        del active[item.key]
                        path = CACHE / "durations" / f"{item.cache_key}.json"
                        try:
                            save_duration(path, e.seconds)
                        except OSError as exc:
                            fail(item.key, exc)
                            continue
                        if e.seconds > MAX_SECONDS:
                            fail(item.key, ValueError("duration-limit"))
                        else:
                            pending.appendleft((item.job, e.seconds))
                        continue
                    except Exception as e:
                        item.failure = e
                        item.stages[stage] = "failed"
                    else:
                        item.stages[stage] = "done"
                        if stage == "prepare":
                            if not (CACHE / "turns" / f"{item.cache_key}.json").is_file():
                                submit(item, "voices", separate)
                            if not (CACHE / "words" / f"{item.cache_key}.json").is_file():
                                submit(item, "asr", recognize, model, attempt)
                    # A failed lane cannot close the mapping while its sibling reads it.
                    if not any(w is item for w, _ in futures.values()):
                        retire(item)
    finally:
        # ExitStack joins running workers before closing mappings/audio on interruption.
        for item in list(active.values()):
            item.stack.close()
        active.clear()
    return paused
