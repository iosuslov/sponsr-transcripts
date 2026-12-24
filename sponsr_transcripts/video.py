"""Read Kinescope audio tracks for accessible posts. No video downloader."""

import hashlib
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import imageio_ffmpeg
import requests
from bs4 import BeautifulSoup

from .settings import CACHE

VIDEO = Path("archive/video")
PART = CACHE / "parts"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
tls = threading.local()


def request(url, ref, _redirects=0, **kw):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or not any(
        host == h or host.endswith("." + h)
        for h in ("sponsr.ru", "kinescope.io", "kinescopecdn.net", "kinescope.net")
    ):
        raise ValueError("external-host")
    if not hasattr(tls, "client"):
        tls.client = requests.Session()
    extra = kw.pop("headers", {})
    res = tls.client.get(
        url,
        headers={"Referer": ref, **extra},
        timeout=(12, 45),
        allow_redirects=False,
        **kw,
    )
    if res.is_redirect:
        res.close()
        if _redirects >= 5:
            raise ValueError("redirect-limit")
        return request(
            urljoin(url, res.headers["Location"]),
            ref,
            _redirects=_redirects + 1,
            headers=extra,
            **kw,
        )
    res.raise_for_status()
    return res


def page(url, ref):
    return request(url, ref).content.decode()


def player_url(iframe, ref):
    src = iframe.get("src") or iframe.get("data-url")
    if not src or not src.strip():
        raise ValueError("missing-player")
    return urljoin(ref, src)


def tracks(iframe, ref, *, audio_only=False):
    if not audio_only:
        raise ValueError("audio-only")
    player = player_url(iframe, ref)
    if urlsplit(player).hostname == "sponsr.ru":
        t = BeautifulSoup(page(player, ref), "html.parser").iframe
        if not t:
            raise ValueError("player-page")
        player = urljoin(player, t["src"])
    s = page(player, ref)
    if "var playerOptions = " not in s:
        raise ValueError("player-format")
    p = json.JSONDecoder().raw_decode(s.split("var playerOptions = ")[1])[0]["playlist"][0]
    if p.get("drm") or p["sources"].get("drm"):
        raise ValueError("protected")
    master = p["sources"]["hls"]["src"]
    m = page(master, player)
    a = re.search(r'#EXT-X-MEDIA:TYPE=AUDIO,.*?URI="([^"]+)"', m)
    if not a:
        raise ValueError("no-audio")
    result = []
    for selected in (a[1],):
        h = urljoin(master, selected)
        d = page(h, player)
        if "#EXT-X-KEY" in d or "#EXT-X-ENDLIST" not in d:
            raise ValueError("protected-or-live")
        init = re.search(r'#EXT-X-MAP:URI="([^"]+)",BYTERANGE="(\d+)@0"', d)
        if not init:
            raise ValueError("non-range")
        chunks = [[urljoin(h, init[1]), 0, int(init[2])]]
        ranges = re.findall(r"#EXT-X-BYTERANGE:(\d+)@(\d+)\r?\n([^\r\n]+)", d)
        if not ranges or len(ranges) != d.count("#EXTINF"):
            raise ValueError("ranges")
        for size, offset, src in ranges:
            src = urljoin(h, src)
            size, offset = int(size), int(offset)
            if src == chunks[-1][0] and offset == chunks[-1][2]:
                chunks[-1][2] += size
            else:
                chunks.append([src, offset, offset + size])
        result.append(chunks)
    return player, p["meta"]["duration"], result


def extract_players(markup):
    """Preserve iframe order without storing article text, attachments or fallback HTML."""
    doc = BeautifulSoup(markup, "html.parser")
    return [
        {key: frame[key] for key in ("src", "data-url") if key in frame.attrs}
        for frame in doc.select("iframe")
    ]


def valid_players(players):
    return isinstance(players, list) and all(
        isinstance(frame, dict)
        and frame.keys() <= {"src", "data-url"}
        and all(isinstance(value, str) for value in frame.values())
        for frame in players
    )


def jobs(rows):
    for row in rows:
        if not row.get("available"):
            continue
        i = int(row["id"])
        if not valid_players(row.get("players")):
            raise ValueError(f"Повреждены данные поста {i}. Выполните scan.")
        for n, iframe in enumerate(row["players"], 1):
            key = str(i) if n == 1 else f"{i}_{n}"
            # Keep query parameters in the identity since they can select the recording.
            try:
                url = player_url(iframe, row["url"])
            except ValueError:
                # Leave the invalid entry visible as an individual queue error.
                player_id = None
            else:
                player_id = hashlib.sha256(url.encode()).hexdigest()
            yield key, iframe, dict(row, player_id=player_id)


def describe(e):
    if isinstance(e, requests.HTTPError):
        return "HTTP " + str(e.response.status_code)
    if isinstance(e, ValueError) and re.fullmatch("[a-z0-9-]+", str(e)):
        return str(e)
    return type(e).__name__


def part(task):
    src, start, end, ref, target = task
    for attempt in range(5):
        count = target.stat().st_size if target.exists() else 0
        if count == end - start:
            return
        if count > end - start:
            raise ValueError("size-error")
        try:
            with request(
                src, ref, stream=True, headers={"Range": f"bytes={start + count}-{end - 1}"}
            ) as r:
                if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start + count}-{end - 1}/"
                ):
                    raise ValueError("range-error")
                with target.open("ab") as out:
                    for b in r.iter_content(256 * 1024):
                        out.write(b)
            if target.stat().st_size != end - start:
                raise ValueError("size-error")
            return
        except Exception as e:
            if attempt == 4 or describe(e) in ("HTTP 403", "HTTP 404", "range-error"):
                raise
            time.sleep(2**attempt)


def check(path, seconds):
    info = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True
    ).stderr.decode(errors="replace")
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    if not dur or abs(int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3]) - float(seconds)) > 2:
        raise ValueError("duration-error")
    if not re.search(r"Video: .*\b\d+x720\b", info) or "Audio: " not in info:
        raise ValueError("media-error")
