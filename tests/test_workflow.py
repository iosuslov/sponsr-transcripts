"""End-to-end queue tests on synthetic posts, without a browser, GPU or network."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sponsr_transcripts import queue, scan, video
from sponsr_transcripts.__main__ import verify
from sponsr_transcripts.selection import selected
from sponsr_transcripts.settings import CACHE, OUT, PAUSE, PROOF, read, settings, write


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(chdir(tmp.name))
        CACHE.mkdir()
        Path("config.toml").write_text(
            'channel = "demo"\ntitle = "A & B"\nskip_ote = true\n', encoding="utf8"
        )
        self.cfg = settings()

    def post(self, i=1, title="Разговор", available=True):
        return dict(
            id=i,
            title=title,
            date="2026-01-01",
            project_id=5,
            available=available,
            text_truncated=False,
            text={"text": '<p>private article</p><iframe src="/test"></iframe>'},
        )

    def feed(self, posts):
        data = {
            "props": {
                "pageProps": {
                    "isAuthorized": True,
                    "project": {"id": 5},
                    "posts": {"page": 1, "total": len(posts), "limit": 10, "list": posts},
                }
            }
        }
        html = '<script id="__NEXT_DATA__">' + json.dumps(data) + "</script>"
        with patch.object(scan, "get", return_value=html):
            scan.refresh(None, self.cfg)

    def test_scan_respects_access_and_scope(self):
        self.feed([self.post(), self.post(2, "ОТЕ № 1"), self.post(3, available=False)])
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["1"])
        self.assertNotIn("private article", (CACHE / "1.json").read_text("utf8"))
        self.assertFalse((CACHE / "3.json").exists())
        with self.assertRaises(RuntimeError):
            scan.extract('<script id="__NEXT_DATA__">{"props":{"pageProps":{}}}</script>')

    def test_pause_cached_export_and_resume(self):
        self.feed([self.post()])
        for folder, data in (
            ("words", {"words": [[0, 1, " Добрый"], [1, 2, " день."]]}),
            ("turns", {"turns": [[0, 2, 1]]}),
        ):
            (CACHE / folder).mkdir()
            write(CACHE / folder / "1.json", dict(duration=2, **data))
        PAUSE.touch()
        with self.assertRaises(RuntimeError):
            queue.run_queue()
        with (
            patch.object(queue, "load", return_value=None),
            patch("sponsr_transcripts.pipeline.recording") as record,
            patch("sponsr_transcripts.pipeline.available_mb", return_value=16000),
        ):
            self.assertEqual(queue.run_queue(resume=True), 0)
            record.assert_not_called()
        self.assertFalse(PAUSE.exists())
        self.assertIn("A &amp; B", (OUT / "index.html").read_text("utf8"))
        proof = read(PROOF / "1.json")
        with patch.object(queue, "load", side_effect=AssertionError("restarted")):
            self.assertEqual(queue.run_queue(), 0)
        self.assertEqual(read(PROOF / "1.json"), proof)
        self.assertIsNone(verify())
        (OUT / "2026-01-01_1.txt").write_text("damaged", encoding="utf8")
        self.assertEqual(verify(), 1)

    def test_signed_urls_are_checked_at_each_redirect(self):
        with patch.object(video.tls, "client", create=True) as client:
            first = client.get.return_value
            first.is_redirect = True
            first.headers = {"Location": "https://example.invalid/outside"}
            with self.assertRaisesRegex(ValueError, "external-host"):
                video.request("https://kinescope.io/track", self.cfg.url)
            client.get.assert_called_once()

    def test_protected_stream_is_rejected(self):
        page = 'var playerOptions = {"playlist":[{"drm":true}]}'
        with patch.object(video, "page", return_value=page):
            with self.assertRaisesRegex(ValueError, "protected"):
                video.tracks({"src": "https://kinescope.io/test"}, self.cfg.url, audio_only=True)
