"""End-to-end queue tests on synthetic posts, without a browser, GPU or network."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sponsr_transcripts import pipeline, queue, scan, speech_source, video
from sponsr_transcripts.__main__ import verify
from sponsr_transcripts.selection import selected
from sponsr_transcripts.settings import (
    CACHE,
    OUT,
    PAUSE,
    PROOF,
    STATE,
    cache_key,
    read,
    settings,
    write,
)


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

    def cache_speech(self, name, text="Добрый день."):
        for folder, data in (
            ("words", {"words": [[0, 2, text]]}),
            ("turns", {"turns": [[0, 2, 1]]}),
        ):
            (CACHE / folder).mkdir(exist_ok=True)
            write(CACHE / folder / f"{name}.json", dict(duration=2, **data))

    def test_pause_cached_export_and_resume(self):
        self.feed([self.post()])
        self.cache_speech(cache_key("1", selected(self.cfg)[0][2]))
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

    def players(self, letters, version, date="2026-01-01"):
        post = self.post()
        post["date_modified"] = version
        post["date"] = date
        post["text"]["text"] = "".join(
            f'<iframe data-url="/watch?id={letter}&amp;token=private"></iframe>'
            for letter in letters
        )
        self.feed([post])
        return selected(self.cfg)

    def offline_queue(self):
        self.enterContext(patch.object(queue, "load", return_value=None))
        self.enterContext(patch.object(queue.time, "sleep"))
        self.enterContext(patch.object(queue.traceback, "print_tb"))
        self.enterContext(patch.object(pipeline, "available_mb", return_value=16000))
        return self.enterContext(
            patch.object(pipeline, "recording", side_effect=ValueError("offline"))
        )

    def test_player_deletion_insertion_and_reordering(self):
        record = self.offline_queue()
        for version, letters in enumerate(["AB", "B", "AB", "BA"], start=1):
            jobs = self.players(letters, version)
            if version > 1:
                self.assertEqual(verify(), 1)
            for (key, _, row), letter in zip(jobs, letters, strict=True):
                self.cache_speech(cache_key(key, row), letter)
            self.assertEqual(queue.run_queue(), 0)
            self.assertIsNone(verify())
            for (key, _, _), letter in zip(jobs, letters, strict=True):
                text = (OUT / f"2026-01-01_{key}.txt").read_text("utf8")
                self.assertEqual(text, f"Разговор\n\n{letter}\n")
            for path in OUT.iterdir():
                self.assertNotIn("token=private", path.read_text("utf8"))
        record.assert_not_called()

    def test_proof_cannot_authenticate_a_different_output_path(self):
        self.offline_queue()
        for version, letter in enumerate("AB", 1):
            job = self.players(letter, version, f"2026-01-0{version}")[0]
            self.cache_speech(cache_key("1", job[2]), letter)
            self.assertEqual(queue.run_queue(), 0)
        self.players("B", 3, "2026-01-01")
        self.assertEqual(queue.run_queue(), 1)
        self.assertEqual(read(STATE)["errors"], {"1": "offline"})

    def test_resume_rejects_unbound_or_other_player_data(self):
        record = self.offline_queue()
        a = self.players("A", 1)[0]
        self.cache_speech(cache_key("1", a[2]), "A")
        self.assertEqual(queue.run_queue(), 0)
        meta = read(PROOF / "1.json")
        del meta["player_id"]
        write(PROOF / "1.json", meta)
        self.cache_speech("1", "Legacy")
        self.assertEqual(queue.run_queue(), 1)
        self.assertEqual(read(STATE)["errors"], {"1": "offline"})
        self.cache_speech(cache_key("1", a[2]), "A")
        b = self.players("B", 2)[0]
        self.assertEqual(queue.run_queue(resume=True), 1)
        self.assertEqual(record.call_args.args[0], b)
        self.cache_speech(cache_key("1", b[2]), "B")
        self.assertEqual(queue.run_queue(resume=True), 0)
        self.assertIsNone(verify())
        self.assertIn("\nB\n", (OUT / "2026-01-01_1.txt").read_text("utf8"))

    def test_interrupted_proof_and_locked_status_when_player_returns(self):
        self.offline_queue()
        a = self.players("A", 1)[0]
        self.cache_speech(cache_key("1", a[2]), "A")
        self.assertEqual(queue.run_queue(), 0)
        status = OUT / "status.js"
        first = read(STATE)
        publish = queue.publish_status
        b = self.players("B", 2)[0]
        self.cache_speech(cache_key("1", b[2]), "B")
        with patch.object(queue, "publish_status", lambda p, s: p != status and publish(p, s)):
            with (
                patch.object(queue, "write", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                queue.run_queue()
            self.assertFalse((PROOF / "1.json").exists())
            self.players("A", 3)
            self.assertEqual(verify(), 1)
            self.assertEqual(queue.run_queue(resume=True), 1)
            catalog = json.loads((OUT / "catalog.js").read_text("utf8").split("=", 1)[1][:-1])
            self.assertNotEqual(catalog["id"], first["catalog_id"])
            self.assertEqual(json.loads(status.read_text("utf8").split("=", 1)[1][:-1]), first)
        self.cache_speech(cache_key("1", a[2]), "A")
        self.assertEqual(queue.run_queue(resume=True), 0)
        self.assertIsNone(verify())

    def test_local_mp4_requires_player_identity(self):
        a = self.players("A", 1)[0]
        b = self.players("B", 2)[0]
        b[2]["duration_video"] = 2
        for folder in (video.VIDEO, video.PART):
            folder.mkdir(parents=True)
            (folder / "1.mp4").touch()
            (folder / (cache_key("1", a[2]) + ".mp4")).touch()
        with patch.object(speech_source, "audio_tracks", side_effect=ValueError("offline")):
            with self.assertRaisesRegex(ValueError, "offline"), speech_source.recording(b):
                self.fail()
        local = video.VIDEO / (cache_key("1", b[2]) + ".mp4")
        local.touch()
        with patch.object(speech_source, "check"), speech_source.recording(b) as result:
            self.assertEqual(result, (local, 2, "local"))

    def test_missing_player_does_not_block_other_jobs(self):
        record = self.offline_queue()
        post = self.post()
        post["text"]["text"] = '<iframe></iframe><iframe src="/valid"></iframe>'
        self.feed([post])
        self.cache_speech(cache_key("1_2", selected(self.cfg)[1][2]))
        self.assertEqual(queue.run_queue(), 1)
        record.assert_not_called()
        self.assertEqual(read(STATE)["errors"], {"1": "missing-player"})
        self.assertEqual(set(read(STATE)["done"]), {"1_2"})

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
