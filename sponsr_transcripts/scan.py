"""Discover posts through a dedicated, user-controlled Chrome session."""

import json
import math
import re
import time
from datetime import date, datetime
from urllib.parse import urljoin

from .selection import SNAPSHOT_VERSION, catalog
from .settings import CACHE, settings, workspace_lock, write
from .video import extract_players, player_url, valid_players


def extract(html):
    tag = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not tag:
        raise ValueError("Нет данных Sponsr. Возможно, изменилась разметка.")
    props = json.loads(tag[1])["props"]["pageProps"]
    if not props.get("isAuthorized"):
        raise RuntimeError("Требуется вход. Выполните scan --login.")
    return props


def get(ctx, url):
    for pause in (0.6, 4, 16):
        time.sleep(pause)
        response = ctx.request.get(url, timeout=40000, max_redirects=0)
        try:
            if response.status == 200:
                return response.body().decode()
            if response.status not in (500, 502, 503, 504):
                break
        finally:
            response.dispose()
    raise RuntimeError(f"Sponsr HTTP {response.status}. Проверьте канал и авторизацию.")


def version(value):
    """Keep comparable modification timestamps, never booleans or empty sentinels."""
    if type(value) is int and value > 0:
        return value
    if isinstance(value, float) and math.isfinite(value) and value > 0:
        return value
    if isinstance(value, str):
        if value.isascii() and value.isdecimal():
            return value if value.strip("0") else None
        try:
            datetime.fromisoformat(value)
        except ValueError:
            return None
        return value
    return None


def full_text(post, *, detail=False):
    truncated = post.get("text_truncated", False if detail else None)
    if truncated is not False and truncated != 0:
        return None
    text = post.get("text")
    if isinstance(text, dict) and isinstance(text.get("text"), str):
        return text["text"]
    return None


def reusable(previous, item):
    if (
        not previous.get("available")
        or item["date_modified"] is None
        or version(previous.get("date_modified")) != item["date_modified"]
        or not valid_players(previous.get("players"))
    ):
        return False
    try:
        for frame in previous["players"]:
            player_url(frame, item["url"])
    except ValueError:
        return False
    return True


def post_players(ctx, post, item, previous, project):
    text = full_text(post)
    if text is not None:
        return extract_players(text)
    if reusable(previous, item):
        return previous["players"]

    detail = extract(get(ctx, item["url"]))
    post = detail["post"]
    text = full_text(post, detail=True)
    modified = version(post.get("date_modified"))
    i = int(item["id"])
    if (
        int(post["id"]) != i
        or (post.get("project_id") is not None and int(post["project_id"]) != project)
        or (
            modified is not None
            and item["date_modified"] is not None
            and modified != item["date_modified"]
        )
        or not post.get("available")
        or not detail.get("available")
        or text is None
    ):
        raise ValueError(f"Пост {i} недоступен целиком.")
    return extract_players(text)


def refresh(ctx, cfg):
    path = CACHE / "signed.json"
    old = {int(r["id"]): r for r in catalog(cfg, for_scan=True)} if path.exists() else {}
    rows = {}
    n = 1
    while True:
        html = get(ctx, cfg.url + f"?page={n}")
        data = extract(html)
        feed = data["posts"]
        if n == 1:
            total = int(feed["total"])
            limit = int(feed["limit"])
            project = int(data["project"]["id"])
            if total <= 0 or limit <= 0:
                raise ValueError("Неполный каталог")
            pages = math.ceil(total / limit)
        if (
            int(feed["page"]) != n
            or int(feed["total"]) != total
            or int(feed["limit"]) != limit
            or int(data["project"]["id"]) != project
            or len(feed["list"]) != min(limit, total - len(rows))
        ):
            raise ValueError("Pagination error")
        links = re.findall(r'href="(/' + re.escape(cfg.channel) + r'/(\d+)/[^"?]*)"', html)
        urls = {int(i): urljoin(cfg.url, link) for link, i in links}
        for post in feed["list"]:
            i = int(post["id"])
            if i in rows:
                raise ValueError(f"Повтор поста {i}. Повторите scan.")
            if int(post["project_id"]) != project:
                raise ValueError("Project mismatch")
            item = {k: post.get(k) for k in ["id", "date", "title", "available", "duration_video"]}
            item["date_modified"] = version(post.get("date_modified"))
            item["url"] = urls.get(i, cfg.url + str(i) + "/")
            if not item["url"].startswith(cfg.url):
                raise ValueError("Unexpected URL")
            if item["available"] not in (True, False):
                raise ValueError(f"Неизвестна доступность поста {i}.")
            rows[i] = item
            if not item["available"]:
                continue
            if not isinstance(item["title"], str) or not isinstance(item["date"], str):
                raise ValueError(f"Неполные данные поста {i}.")
            # The first ten characters are used as part of the output filename.
            date.fromisoformat(item["date"][:10])
            item["players"] = post_players(ctx, post, item, old.get(i, {}), project)
        print(f"Страница {n}/{pages} · {len(rows)}/{total}", flush=True)
        if n >= pages:
            break
        n += 1
    if len(rows) != total:
        raise RuntimeError("Неполный каталог")
    if not any(row["available"] for row in rows.values()):
        raise RuntimeError("Проверьте доступ к каналу.")
    # The previous snapshot stays authoritative until the single atomic replacement.
    write(path, dict(version=SNAPSHOT_VERSION, expected=total, items=list(rows.values())))
    print("Новых постов", len(rows.keys() - old.keys()))


def scan(login):
    from playwright.sync_api import sync_playwright

    cfg = settings()
    with workspace_lock(), sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            str(cfg.profile),
            channel="chrome",
            headless=not login,
            no_viewport=True,
            accept_downloads=False,
        )
        try:
            if login:
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto(cfg.url, wait_until="domcontentloaded", timeout=60000)
                input("Войдите в Sponsr через Chrome и нажмите Enter в этом окне. ")
            refresh(ctx, cfg)
        finally:
            ctx.close()
