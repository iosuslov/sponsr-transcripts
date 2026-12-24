"""Build the queue from a local catalog. A checkout holds one channel."""

import re

from .settings import CACHE, prefix, read
from .video import extract_players, jobs

SNAPSHOT_VERSION = 2

OTE = re.compile(r"^\s*(?:[ОO][ТT][ЕE]\b|оперативно[-–— ]тактический\s+еженедельник\b)", re.I)


def in_scope(job, skip_ote=False, keep=()):
    key, _, row = job
    return not skip_ote or key in keep or not OTE.match(row["title"])


def catalog(cfg, *, for_scan=False):
    path = CACHE / "signed.json"
    if not path.exists():
        raise RuntimeError("Нет каталога. Выполните scan --login.")
    data = read(path)
    version = data.get("version", 1)
    if type(version) is not int or version not in (1, SNAPSHOT_VERSION):
        raise ValueError("Неизвестный формат каталога.")
    rows = data["items"]
    if not rows or len(rows) != data["expected"] or len({int(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Неполный каталог. Повторите scan.")
    if any(not r["url"].startswith(cfg.url) for r in rows):
        raise ValueError("Каталог другого канала. Используйте отдельную папку проекта.")
    if version == 1:
        # A legacy scan may have replaced some files before failing. Never promote
        # those files into a new snapshot, but keep offline run/resume available.
        for row in rows:
            if "players" in row:
                raise ValueError("Некорректная версия каталога.")
            if not for_scan and row.get("available"):
                i = int(row["id"])
                try:
                    markup = read(CACHE / f"{i}.json")["text"]["text"]
                    if not isinstance(markup, str):
                        raise ValueError
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Нет данных поста {i}. Выполните scan.") from exc
                row["players"] = extract_players(markup)
    return rows


def selected(cfg):
    queue = [job for job in jobs(catalog(cfg)) if in_scope(job, cfg.skip_ote, cfg.keep)]
    if not queue:
        raise ValueError("Нет доступных выпусков. Проверьте вход, подписку и фильтры.")
    return queue


def dashboard_items(jobs):
    return [
        dict(
            key=k,
            title=r["title"],
            date=r["date"][:10],
            url=r["url"],
            base=prefix(k, r).name,
            player_id=r["player_id"],
        )
        for k, _, r in jobs
    ]
