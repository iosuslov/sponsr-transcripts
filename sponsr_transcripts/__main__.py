"""Entry point for the source checkout."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .settings import CACHE, OUT, PAUSE, PROOF, STATE, prefix, read, settings


def status():
    if not STATE.exists():
        print("Очередь ещё не запускалась.")
        return
    s = read(STATE)
    print(
        f"{s['state']} · {s['completed']}/{s['total']} · {s['seconds'] / 3600:.1f} ч · обновлено {s['updated']}"
    )
    if s["current"]:
        print(f"Выпуск {s['current']} · {s['percent']}%")
    if s["errors"]:
        print("Ошибки", s["errors"])
    if PAUSE.exists():
        print("Запрошена пауза.")
    age = (datetime.now() - datetime.fromisoformat(s["updated"])).total_seconds()
    if s["state"] not in ("complete", "paused", "incomplete") and age > 180:
        print("Статус устарел. Проверьте процесс и журнал перед resume.")
        return 1


def verify():
    from .selection import dashboard_items, selected
    from .validation import validate

    jobs = selected(settings())
    s = read(STATE)
    catalog = json.loads((OUT / "catalog.js").read_text("utf8").split("=", 1)[1].rstrip(";\r\n"))
    dashboard = json.loads((OUT / "status.js").read_text("utf8").split("=", 1)[1].rstrip(";\r\n"))
    ok = 0
    for k, _, r in jobs:
        try:
            meta = read(PROOF / f"{k}.json")
            if not r["player_id"] or meta.get("player_id") != r["player_id"]:
                print(k, "Источник расшифровки неизвестен или изменился.")
                continue
            if (
                meta != s["done"].get(k)
                or meta.get("base") != prefix(k, r).name
                or not meta["diarized"]
                or validate(prefix(k, r), r["title"]) != meta["chars"]
            ):
                raise ValueError("mismatch")
            ok += 1
        except (KeyError, ValueError, OSError) as exc:
            print(k, type(exc).__name__)
    print(f"Проверено пар TXT и HTML: {ok}/{len(jobs)}")
    consistent = (
        len(jobs) == s["completed"] == s["total"] == ok
        and s.get("catalog_id")
        and catalog == dict(id=s["catalog_id"], items=dashboard_items(jobs))
        and set(s["done"]) == {k for k, _, _ in jobs}
        and dashboard == s
        and s["state"] == "complete"
        and not s["errors"]
        and (OUT / "index.html").is_file()
    )
    if not consistent:
        print("Каталог неполон или устарел. Проверьте status и run.")
        return 1
    print("Каталог, отметки готовности и тексты согласованы.")


def doctor():
    import ctranslate2
    from imageio_ffmpeg import get_ffmpeg_exe
    from playwright.sync_api import sync_playwright

    from . import whisper_local
    from .voices import engine

    print("Python", sys.version.split()[0], "· FFmpeg", Path(get_ffmpeg_exe()).is_file())
    with sync_playwright() as pw:
        print("Playwright", pw.chromium.name)
    if not ctranslate2.get_cuda_device_count():
        raise RuntimeError("Не найдено устройство CUDA.")
    print("Проверяю модели на CPU и GPU…")
    engine(0.60)
    whisper_local.load()
    print("Модели готовы.")


def main():
    parser = argparse.ArgumentParser(prog="sponsr.cmd", description="Локальные расшифровки Sponsr")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("models", "Скачать модели"),
        ("doctor", "Проверить библиотеки и загрузить модели в память"),
        ("scan", "Обновить список постов"),
        ("run", "Обработать очередь"),
        ("status", "Показать состояние"),
        ("pause", "Остановиться после активных выпусков"),
        ("resume", "Снять паузу и продолжить"),
        ("verify", "Сверить TXT, HTML и каталог"),
    ]:
        cmd = sub.add_parser(name, help=help_text)
        if name == "scan":
            cmd.add_argument("--login", action="store_true", help="Открыть Chrome для входа")
    args = parser.parse_args()
    if args.command == "status":
        return status()
    if args.command == "verify":
        return verify()
    if args.command == "doctor":
        return doctor()
    if args.command == "models":
        from . import get_model, speaker_models

        get_model.install()
        speaker_models.install()
    if args.command == "scan":
        from .scan import scan

        scan(args.login)
    if args.command == "pause":
        CACHE.mkdir(exist_ok=True)
        PAUSE.touch()
        print("Активные выпуски будут завершены. Дождитесь paused перед resume.")
    if args.command in ("run", "resume"):
        from .queue import run_queue

        return run_queue(resume=args.command == "resume")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(type(error).__name__, str(error), file=sys.stderr)
        sys.exit(1)
