"""Run Whisper and offline speaker separation together; resume after interruption."""

import json
import shutil
import sys
import time
import traceback
from html import escape
from pathlib import Path
from uuid import uuid4

from .dialogue import format_dialogue, speakers
from .pipeline import MAX_ACTIVE, MAX_SECONDS, PAUSE, VOICE_WORKERS, run_pass
from .selection import dashboard_items, selected
from .settings import (
    CACHE,
    OUT,
    PROOF,
    STATE,
    cache_key,
    now,
    prefix,
    read,
    settings,
    workspace_lock,
    write,
)
from .transcript import write_text
from .validation import validate
from .video import describe
from .whisper_local import load

BACKUP = CACHE / "before-diarization"
STAGE = CACHE / "speaker-stage"
catalog_id = None


def publish_status(path, content):
    """A locked dashboard must never stop audio processing or invalidate a save."""
    tmp = path.with_suffix(".tmp")
    for delay in (0, 0.05, 0.15, 0.35, 0.7):
        if delay:
            time.sleep(delay)
        try:
            tmp.write_text(content, encoding="utf8")
            tmp.replace(path)
            return True
        except OSError as exc:
            reason = getattr(exc, "winerror", None) or exc.errno
            if not isinstance(exc, PermissionError) and reason not in (32, 33):
                break
    print(now(), "STATUS DEFERRED", path.name, reason, file=sys.stderr, flush=True)
    return False


def report(state, key="", percent=0):
    data = dict(
        state=state,
        catalog_id=catalog_id,
        updated=now(),
        total=len(queue),
        completed=len(done),
        current=key,
        percent=percent,
        seconds=round(sum(v["seconds"] for v in done.values())),
        errors=errors,
        done=done,
        previous=[k for k in previous if k not in done],
        pending=list(active),
        max_active=MAX_ACTIVE,
        max_seconds=MAX_SECONDS,
        reserved_seconds=round(sum(w.seconds for w in active.values())),
        lanes={k: w.view() for k, w in active.items()},
    )
    payload = json.dumps(data, ensure_ascii=False)
    publish_status(STATE, payload)
    publish_status(OUT / "status.js", "window.state=" + payload + ";")
    print(data["updated"], state, key, percent, len(done), "/", len(queue), flush=True)


def finish(key, row, seconds, mode):
    title = row["title"]
    path = prefix(key, row)
    name = cache_key(key, row)
    proof = PROOF / f"{key}.json"
    turns = read(CACHE / "turns" / f"{name}.json")
    if abs(turns["duration"] - seconds) > max(3, 0.001 * seconds):
        raise ValueError("voice-duration")
    words_path = CACHE / "words" / f"{name}.json"
    if len(speakers(turns["turns"])) == 1 and key in previous and not previous[key].get("diarized"):
        count = validate(path, title)
        num = 1
    else:
        data = read(words_path)
        if abs(data["duration"] - seconds) > max(3, 0.001 * seconds):
            raise ValueError("word-duration")
        body, num = format_dialogue(data["words"], turns["turns"])
        ready = STAGE / path.name
        write_text(body, title, ready)
        count = validate(ready, title)
        # An interruption during publication must not leave a proof for another pair.
        proof.unlink(missing_ok=True)
        for ext in [".txt", ".html"]:
            ready.with_suffix(ext).replace(path.with_suffix(ext))
    meta = dict(
        seconds=round(seconds, 2),
        chars=count,
        finished=now(),
        source=mode,
        player_id=row["player_id"],
        base=path.name,
        diarized=True,
        speakers=num,
        revision=2,
    )
    write(proof, meta)
    done[key] = meta
    errors.pop(key, None)
    words_path.unlink(missing_ok=True)
    print("SPEAKERS", key, num, flush=True)
    report("saved", key, 100)


def fail(key, exc):
    errors[key] = describe(exc)
    print("FAILED", key, errors[key], flush=True)
    if isinstance(exc, RuntimeError):
        print(str(exc)[:250], flush=True)
    traceback.print_tb(exc.__traceback__, limit=-4)
    report("retry", key)


def heartbeat():
    for stage, state in [
        ("asr", "transcribing"),
        ("voices", "diarizing"),
        ("prepare", "preparing"),
    ]:
        for key, item in active.items():
            if item.stages.get(stage) == "running":
                report(state, key, item.percent)
                return
    report("preparing", next(iter(active), ""))


def run(model):
    for attempt in range(3):
        todo = [j for j in queue if j[0] not in done]
        if not todo:
            break
        if run_pass(todo, active, model, attempt, finish, fail, heartbeat):
            report("paused")
            return
        if len(done) == len(queue):
            break
        if attempt < 2:
            time.sleep(20)
    report("complete" if len(done) == len(queue) else "incomplete")


def run_queue(resume=False):
    global queue
    cfg = settings()
    for folder in (CACHE, OUT, PROOF, BACKUP, STAGE):
        folder.mkdir(exist_ok=True, parents=True)
    with workspace_lock():
        queue = selected(cfg)
        if resume:
            PAUSE.unlink(missing_ok=True)
        elif PAUSE.exists():
            raise RuntimeError("Установлена пауза. Используйте resume.")
        template = Path(__file__).with_name("index.html").read_text("utf8")
        page = template.replace("@CHANNEL_URL@", escape(cfg.url)).replace(
            "@CHANNEL_TITLE@", escape(cfg.title)
        )
        if not publish_status(OUT / "index.html", page):
            raise RuntimeError("Не удалось записать страницу каталога.")
        return process_queue()


def process_queue():
    global done, errors, active, previous, catalog_id
    print(
        "QUEUE",
        len(queue),
        "large-v3 batch=12 beam=2 voice_shift=0.50",
        "max_active",
        MAX_ACTIVE,
        "max_seconds",
        MAX_SECONDS,
        "voice_workers",
        VOICE_WORKERS,
        flush=True,
    )
    # status.js can remain locked across several runs, even when a player returns.
    catalog_id = uuid4().hex
    catalog = dict(id=catalog_id, items=dashboard_items(queue))
    if not publish_status(
        OUT / "catalog.js", "window.catalog=" + json.dumps(catalog, ensure_ascii=False) + ";"
    ):
        raise RuntimeError("Не удалось записать список выпусков.")
    done = {}
    errors = {}
    active = {}
    previous = {}
    for key, t, r in queue:
        proof = PROOF / f"{key}.json"
        if r["player_id"] and proof.exists():
            try:
                meta = read(proof)
                path = prefix(key, r)
                if meta.get("player_id") != r["player_id"] or meta.get("base") != path.name:
                    continue
                if validate(path, r["title"]) != meta["chars"]:
                    continue
                if meta.get("diarized") and (meta.get("revision") == 2 or meta["speakers"] == 1):
                    done[key] = meta
                else:
                    for ext in (".txt", ".html"):
                        dest = BACKUP / (path.name + ext)
                        if not dest.exists():
                            shutil.copyfile(path.with_suffix(ext), dest)
                    previous[key] = meta
            except (ValueError, OSError):
                pass
    errors = {
        k: "repetition"
        for k, _, r in queue
        if k not in done and (CACHE / "repeat_check" / cache_key(k, r)).exists()
    }
    # Export fully processed jobs before reserving space for new audio.
    cached = {
        p.stem for p in (CACHE / "words").glob("*.json") if (CACHE / "turns" / p.name).is_file()
    }
    queue.sort(
        key=lambda j: (
            cache_key(j[0], j[2]) not in cached,
            j[0] not in previous,
            j[0] not in errors,
        )
    )
    report("loading")
    if PAUSE.exists():
        report("paused")
    elif len(done) == len(queue):
        report("complete")
    else:
        run(load())

    return 0 if len(done) == len(queue) or PAUSE.exists() else 1
