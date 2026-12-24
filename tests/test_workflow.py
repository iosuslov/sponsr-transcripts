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

    def response(self, **props):
        data = {"props": {"pageProps": dict(isAuthorized=True, **props)}}
        return '<script id="__NEXT_DATA__">' + json.dumps(data) + "</script>"

    def page(self, posts, page=1, total=None, limit=10, project=5):
        return self.response(
            project={"id": project},
            posts=dict(
                page=page, total=len(posts) if total is None else total, limit=limit, list=posts
            ),
        )

    def refresh(self, *responses):
        with patch.object(scan, "get", side_effect=responses):
            scan.refresh(None, self.cfg)

    def feed(self, posts):
        self.refresh(self.page(posts))

    def test_scan_respects_access_and_scope(self):
        post = self.post()
        post["text"]["text"] += (
            '<iframe title="private title" data-url="/two">private fallback</iframe>'
        )
        self.feed([post, self.post(2, "ОТЕ № 1"), self.post(3, available=False)])
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["1", "1_2"])
        path = CACHE / "signed.json"
        self.assertNotIn("private", path.read_text("utf8"))
        self.assertNotIn("players", read(path)["items"][2])
        self.assertFalse((CACHE / "1.json").exists())
        with self.assertRaises(RuntimeError):
            scan.extract('<script id="__NEXT_DATA__">{"props":{"pageProps":{}}}</script>')

    def test_scan_failure_and_retry_publish_only_complete_snapshots(self):
        one = dict(self.post(), date_modified=1, text={"text": '<iframe src="/A"></iframe>'})
        two = dict(self.post(2), date_modified=1)
        self.feed([one, two])
        path = CACHE / "signed.json"
        old = path.read_bytes()
        one.update(date_modified=2, text={"text": '<iframe src="/B"></iframe>'})
        two.update(date_modified=2)
        page = self.page([one, dict(two, text_truncated=True)])

        def current():
            _, frame, row = selected(self.cfg)[0]
            return row["date_modified"], frame["src"]

        for detail in (
            RuntimeError("Sponsr HTTP 503"),
            self.response(available=True, post=dict(two, date_modified=3)),
            self.response(available=True, post=dict(two, project_id=8)),
        ):
            with self.assertRaises((RuntimeError, ValueError)):
                self.refresh(page, detail)
            self.assertEqual(path.read_bytes(), old)
            self.assertEqual(current(), (1, "/A"))
        detail = self.response(available=True, post=two)
        with (
            patch.object(Path, "replace", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.refresh(page, detail)
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(current(), (1, "/A"))
        self.refresh(page, detail)
        self.assertEqual(current(), (2, "/B"))

    def test_pagination_preserves_previous_snapshot_until_complete(self):
        self.feed([self.post()])
        path = CACHE / "signed.json"
        old = path.read_bytes()
        first = self.page([self.post(2), self.post(3, available=False)], total=3, limit=2)
        for last in (
            self.page([], 2, 3, 2),
            self.page([self.post(4)], 2, 4, 2),
            self.page([self.post(4)], 2, 3, 3),
            self.page([self.post(4)], 1, 3, 2),
            self.page([self.post(4)], 2, 3, 2, project=7),
            self.page([self.post(2)], 2, 3, 2),
        ):
            with self.assertRaises(ValueError):
                self.refresh(first, last)
            self.assertEqual(path.read_bytes(), old)
        self.refresh(first, self.page([self.post(4)], 2, 3, 2))
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["2", "4"])

    def test_missing_post_metadata_preserves_previous_snapshot(self):
        self.feed([self.post()])
        old = (CACHE / "signed.json").read_bytes()
        for key in ("available", "title", "date"):
            with self.subTest(key=key):
                post = self.post(2)
                del post[key]
                with self.assertRaises(ValueError):
                    self.feed([self.post(), post])
                self.assertEqual((CACHE / "signed.json").read_bytes(), old)
        with self.assertRaises(ValueError):
            self.feed([dict(self.post(), date="../bad")])
        self.assertEqual((CACHE / "signed.json").read_bytes(), old)
        self.feed([self.post(), dict(id=2, project_id=5, available=False)])
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["1"])

    def test_legacy_snapshot_remains_readable_until_migration(self):
        path = CACHE / "signed.json"
        legacy = CACHE / "1.json"
        post = dict(self.post(), date_modified=4)
        row = dict(post, url=self.cfg.url + "1/")
        row.pop("text")
        write(path, dict(expected=1, items=[row]))
        write(legacy, {"text": {"text": '<iframe src="/old"></iframe>'}})
        old = legacy.read_bytes()
        with self.assertRaises(RuntimeError):
            self.refresh(self.page([dict(post, text_truncated=True)]), RuntimeError("HTTP 503"))
        self.assertEqual(selected(self.cfg)[0][1]["src"], "/old")
        self.feed([post])
        self.assertEqual(legacy.read_bytes(), old)
        self.assertEqual(selected(self.cfg)[0][1]["src"], "/test")
        snapshot = read(path)
        del snapshot["items"][0]["players"]
        write(path, snapshot)
        with self.assertRaises(ValueError):
            selected(self.cfg)
        self.feed([post])
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["1"])
        self.assertEqual(selected(self.cfg)[0][1]["src"], "/test")

    def test_unversioned_addition_and_removal_reach_queue_and_verify(self):
        record = self.offline_queue()
        first = dict(self.post(), text={"text": ""})
        second = dict(self.post(2), text={"text": '<iframe src="/B"></iframe>'})
        self.feed([first, second])
        jobs = selected(self.cfg)
        self.assertEqual([k for k, _, _ in jobs], ["2"])
        self.cache_speech(cache_key("2", jobs[0][2]), "B")
        first["text"]["text"] = '<iframe src="/A"></iframe>'
        self.feed([first, second])
        jobs = selected(self.cfg)
        self.assertEqual([k for k, _, _ in jobs], ["1", "2"])
        self.cache_speech(cache_key("1", jobs[0][2]), "A")
        self.assertEqual(queue.run_queue(), 0)
        self.assertEqual(read(STATE)["completed"], 2)
        self.assertIsNone(verify())
        first["text"]["text"] = ""
        self.feed([first, second])
        self.assertEqual([k for k, _, _ in selected(self.cfg)], ["2"])
        self.assertEqual(queue.run_queue(), 0)
        self.assertIsNone(verify())
        record.assert_not_called()

    def test_unchanged_version_skips_details_but_uses_full_feed(self):
        for version in (2, "1746543210", "2026-01-02T04:05:06+03:00"):
            with self.subTest(version=version):
                one = dict(self.post(), date_modified=version)
                two = dict(self.post(2), date_modified=version, text={"text": ""})
                self.feed([one, two])
                # feed() supplies only one response. Any extra request would fail.
                self.feed([dict(one, text_truncated=True), dict(two, text=None)])
                self.assertEqual([k for k, _, _ in selected(self.cfg)], ["1"])
                one["text"]["text"] = '<iframe src="/changed"></iframe>'
                self.feed([one, two])
                self.assertEqual(selected(self.cfg)[0][1]["src"], "/changed")

    def test_unreliable_version_or_players_force_detail_request(self):
        path = CACHE / "signed.json"
        detail = dict(self.post(), text={"text": '<iframe src="/new"></iframe>'})
        del detail["text_truncated"]
        for invalid in (None, "", " ", "invalid", 0, -1, False, True, [], {}, float("inf")):
            with self.subTest(version=invalid):
                post = dict(self.post(), date_modified=invalid)
                self.feed([post])
                self.refresh(
                    self.page([dict(post, text_truncated=True)]),
                    self.response(available=True, post=dict(detail, date_modified=1)),
                )
                self.assertEqual(selected(self.cfg)[0][1]["src"], "/new")
                self.assertIsNone(read(path)["items"][0]["date_modified"])
        for bad in (
            {"date_modified": True},
            {"players": [{}]},
            {"players": [{"src": 1}]},
            {"players": {}},
        ):
            with self.subTest(bad=bad):
                post = dict(self.post(), date_modified=1)
                self.feed([post])
                snapshot = read(path)
                snapshot["items"][0].update(bad)
                write(path, snapshot)
                self.refresh(
                    self.page([dict(post, text={})]), self.response(available=True, post=detail)
                )
                self.assertEqual(selected(self.cfg)[0][1]["src"], "/new")

    def test_incomplete_text_never_erases_players(self):
        self.feed([self.post()])
        path = CACHE / "signed.json"
        before = path.read_bytes()
        page = self.page([dict(self.post(), text={"other": "preview"})])
        for bad in ({"text": None}, {"text": {"text": []}}, {"text_truncated": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.refresh(page, self.response(available=True, post=dict(self.post(), **bad)))
            self.assertEqual(path.read_bytes(), before)

    def test_numeric_truncation_flags(self):
        post = dict(self.post(), text_truncated=0)
        self.feed([post])
        detail = dict(post, text={"text": '<iframe src="/new"></iframe>'})
        self.refresh(
            self.page([dict(post, text_truncated=1)]), self.response(available=True, post=detail)
        )
        self.assertEqual(selected(self.cfg)[0][1]["src"], "/new")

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

    def test_broken_duration_does_not_block_resume(self):
        record = self.offline_queue()
        self.feed([self.post(), self.post(2)])
        first, second = selected(self.cfg)
        self.cache_speech(cache_key("1", first[2]), "A")
        name = cache_key("2", second[2])
        path = CACHE / "durations" / f"{name}.json"
        path.parent.mkdir()
        path.write_text("{")
        for _ in range(2):
            self.assertEqual(queue.run_queue(resume=True), 1)
            state = read(STATE)
            self.assertEqual(state["state"], "incomplete")
            self.assertEqual(set(state["done"]), {"1"})
            self.assertEqual(state["errors"], {"2": "offline"})
            self.assertIn("\nA\n", (OUT / "2026-01-01_1.txt").read_text("utf8"))
            self.assertEqual(path.read_text(), "{")

        # The missing speech becomes available. No manual repair of durations.
        self.cache_speech(name, "B")
        record.reset_mock()
        self.assertEqual(queue.run_queue(resume=True), 0)
        self.assertEqual(read(path), {"seconds": 2})
        self.assertIsNone(verify())
        self.assertEqual(queue.run_queue(resume=True), 0)
        record.assert_not_called()

    def test_oversized_recording_recovers_duration_once_across_resumes(self):
        record = self.offline_queue()
        record.side_effect = speech_source.LongerRecording(pipeline.MAX_SECONDS + 0.1)
        self.feed([self.post()])
        name = cache_key("1", selected(self.cfg)[0][2])
        path = CACHE / "durations" / f"{name}.json"
        path.parent.mkdir()
        path.write_text("{")
        for _ in range(2):
            self.assertEqual(queue.run_queue(resume=True), 1)
            self.assertEqual(read(STATE)["errors"], {"1": "duration-limit"})
            self.assertEqual(read(path), {"seconds": pipeline.MAX_SECONDS + 1})
        record.assert_called_once()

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
