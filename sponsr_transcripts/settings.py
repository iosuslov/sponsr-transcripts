"""Paths are relative to the project directory, never to another checkout."""

import json
import msvcrt
import os
import re
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CACHE = Path(".cache")
OUT = Path("transcripts")
STATE = OUT / "progress.json"
PROOF = CACHE / "speech_done"
PAUSE = CACHE / "speech.pause"


@contextmanager
def workspace_lock():
    """Only one process may change the input catalog or process its entries."""
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "speech.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Уже идёт сканирование или обработка. Проверьте status.") from exc
        yield


@dataclass(frozen=True)
class Settings:
    channel: str
    title: str
    profile: Path
    skip_ote: bool
    keep: frozenset[str]

    @property
    def url(self):
        return f"https://sponsr.ru/{self.channel}/"


def settings():
    path = Path("config.toml")
    if not path.exists():
        raise RuntimeError("Скопируйте config.example.toml в config.toml и укажите канал.")
    config = tomllib.loads(path.read_text("utf-8-sig"))
    channel = config.get("channel", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", channel) or channel == "example":
        raise ValueError("Укажите в config.toml имя канала без https://sponsr.ru/.")
    keep = config.get("keep", [])
    if not isinstance(keep, list) or not isinstance(config.get("skip_ote", False), bool):
        raise ValueError("Проверьте параметры keep и skip_ote.")
    return Settings(
        channel,
        config.get("title") or channel,
        Path(os.path.expandvars(config.get("profile", ".local/chrome"))).resolve(),
        config.get("skip_ote", False),
        frozenset(map(str, keep)),
    )


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def now():
    return datetime.now().isoformat(timespec="seconds")


def prefix(key, row):
    return OUT / (row["date"][:10] + "_" + key)


def cache_key(key, row):
    """A positional key alone can refer to a different player after scan."""
    return f"{key}-{row['player_id']}"
