import json
import tempfile
import threading
import time
import unittest
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from sponsr_transcripts import pipeline as p
from sponsr_transcripts import speech_source as src
from sponsr_transcripts.selection import in_scope


def job(i, duration=1800):
    return (str(i), None, {"duration_video": duration, "player_id": "demo"})


class Pipeline(unittest.TestCase):
    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        root = Path(context.enter_context(tempfile.TemporaryDirectory()))
        context.enter_context(
            patch.multiple(p, CACHE=root, PAUSE=root / "pause", available_mb=lambda: 16000)
        )
        self.closed = []
        self.done = []
        self.errors = []
        self.active = {}

    def simulate(self, count, prep, asr, diar, finish=None):
        def prepare(item):
            item.stack.callback(self.closed.append, item.key)
            prep(item)

        def saved(key, *args):
            self.done.append(key)
            if finish:
                finish(key)

        with patch.multiple(p, prepare=prepare, recognize=asr, separate=diar):
            result = p.run_pass(
                [job(i) for i in range(count)],
                self.active,
                None,
                0,
                saved,
                lambda key, exc: self.errors.append((key, exc)),
                lambda: None,
            )
        self.assertFalse(self.active)
        self.assertEqual(len(self.closed), len(self.done) + len(self.errors))
        return result

    def test_out_of_order_and_prefetch(self):
        ready = threading.Event()
        busy = threading.Event()
        resumed = threading.Event()
        overlap = []

        def prep(w):
            if w.key == "1":
                if not busy.wait(3):
                    raise RuntimeError("no overlap")
                overlap.append(w.key)
                ready.set()

        def asr(w, *_):
            if w.key == "0":
                busy.set()
                if not ready.wait(3):
                    raise RuntimeError("no prefetch")
            if w.key == "2" and not resumed.wait(3):
                raise RuntimeError("ASR blocked export")

        def voices(w):
            if w.key == "0" and not resumed.wait(3):
                raise RuntimeError("voice queue blocked export")

        def finish(key):
            if key == "1":
                resumed.set()

        self.simulate(6, prep, asr, voices, finish)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.done[0], "1")
        self.assertEqual(overlap, ["1"])
        self.assertEqual(len(self.done), 6)

    def test_failure_does_not_release_live_audio(self):
        checked = []

        def asr(w, *_):
            raise ValueError("failed")

        def voices(w):
            time.sleep(0.05)
            checked.append(w.key not in self.closed)

        self.simulate(1, lambda w: None, asr, voices)
        self.assertEqual(checked, [True])
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(self.done, [])

    def test_one_decode_both_consumers_and_cleanup(self):
        events = []
        descriptor = ("example", 320000)

        @contextmanager
        def source(job, *, limit):
            events.append("fetch")
            yield "example.m4a", 5.0, "audio"
            events.append("deleted")

        @contextmanager
        def decoder(src, sec):
            events.append("decode")
            yield descriptor
            events.append("released")

        def consume(w, *args):
            if w.pcm is not descriptor:
                raise AssertionError("unexpected buffer")
            events.append("read")

        def save(*args):
            events.append("saved")

        with patch.multiple(
            p, recording=source, decoded=decoder, recognize=consume, separate=consume
        ):
            p.run_pass(
                [job(5)], {}, None, 0, save, lambda key, exc: self.fail(str(exc)), lambda: None
            )
        self.assertEqual(
            events, ["fetch", "decode", "read", "read", "saved", "released", "deleted"]
        )

    def test_resume_reuses_completed_lane(self):
        path = p.CACHE / "turns" / "0-demo.json"
        path.parent.mkdir()
        path.write_text("{}")
        recognized = []
        self.simulate(
            1, lambda w: None, lambda w, *args: recognized.append(w.key), lambda *_: self.fail()
        )
        self.assertEqual(self.errors, [])
        self.assertEqual(recognized, ["0"])
        self.assertEqual(self.done, ["0"])

    def test_cached_and_pause(self):
        for folder in ("words", "turns"):
            path = p.CACHE / folder / "0-demo.json"
            path.parent.mkdir()
            path.write_text("{}")
        self.simulate(1, lambda w: None, lambda *_: self.fail(), lambda *_: self.fail())
        self.assertEqual(self.done, ["0"])
        p.PAUSE.touch()
        self.assertTrue(self.simulate(3, None, None, None))
        self.assertEqual(self.done, ["0"])

    def test_limits_and_filter(self):
        active = {}
        todo = deque((job(i), 1200) for i in range(7))
        while (w := p.admit(todo, active)) is not None:
            active[w.key] = w
        self.assertEqual(len(active), 6)
        active.pop("0")
        with patch.object(p, "available_mb", return_value=3000):
            self.assertIsNone(p.admit(todo, active))
        self.assertTrue(in_scope(("12345", None, {"title": "ОТЕ № 18"}), True, {"12345"}))
        self.assertFalse(in_scope(("12346", None, {"title": "ОТЕ № 17"}), True, {"12345"}))
        self.assertTrue(in_scope(("123", None, {"title": "Отец Моисей"}), True, {"12345"}))

    def test_seconds_bound_and_backfill(self):
        active = {str(i): p.Work(job(i), 5000) for i in range(5)}
        pending = deque([(job(5), 5001), (job(6), 5000)])
        work = p.admit(pending, active)
        self.assertEqual(work.key, "6")
        active["6"] = work
        self.assertEqual(sum(w.seconds for w in active.values()), 30000)
        self.assertIsNone(p.admit(pending, active))
        del active["6"]
        self.assertIsNone(p.admit(pending, active))

    def test_resize_before_download(self):
        seen = []

        def prepare(item):
            seen.append(item.seconds)
            src.check_duration(7000.2, item.seconds)

        with patch.multiple(
            p, prepare=prepare, recognize=lambda *_: None, separate=lambda *_: None
        ):
            p.run_pass(
                [job(1)],
                self.active,
                None,
                0,
                lambda k, *_: self.done.append(k),
                lambda k, e: self.fail(str(e)),
                lambda: None,
            )
        self.assertEqual(seen, [1801, 7001])
        self.assertEqual(p.estimate(job(1)), 7001)
        self.assertEqual(self.done, ["1"])
        with (
            patch.object(src, "part") as fetch,
            patch.object(src, "tracks", return_value=("player", 30001, [])),
        ):
            with self.assertRaises(src.LongerRecording):
                with src.recording(
                    ("test", None, {"url": "local", "player_id": "demo"}), limit=30000
                ):
                    self.fail()
            fetch.assert_not_called()

    def test_estimates_skip_damaged_or_invalid_hints(self):
        name = "1-demo.json"
        for folder in ("durations", "turns", "sizes"):
            (p.CACHE / folder).mkdir()
        path = p.CACHE / "durations" / name
        turns = p.CACHE / "turns" / name
        sizes = p.CACHE / "sizes" / name
        turns.write_text('{"duration": 4.2}')
        sizes.write_text('{"seconds": 13}')
        for broken in ("{", "[]", "null", "[" * 2000):
            path.write_text(broken)
            self.assertEqual(p.estimate(job(1)), 5)
        for value in (None, False, True, "5", {}, [], -5, 0, float("nan"), float("inf")):
            with self.subTest(value=value):
                path.write_text(json.dumps({"seconds": value}))
                self.assertEqual(p.estimate(job(1)), 5)
        turns.write_text("{")
        self.assertEqual(p.estimate(job(1)), 13)
        sizes.write_bytes(b"\xff")
        self.assertEqual(p.estimate(job(1, "10.2")), 12)
        for bad in (False, True, "NaN", "inf", "bad", {}, [], -10, 0, None):
            self.assertEqual(p.estimate(job(1, bad)), 7200)
        self.assertEqual(p.estimate(job(1, p.MAX_SECONDS)), p.MAX_SECONDS)
        self.assertGreater(p.estimate(job(1, p.MAX_SECONDS + 0.1)), p.MAX_SECONDS)
        path.write_text(json.dumps({"seconds": 10**400}))
        self.assertGreater(p.estimate(job(1)), p.MAX_SECONDS)

    def test_atomic_duration_write_failure_is_local(self):
        path = p.CACHE / "durations" / "0-demo.json"
        path.parent.mkdir()
        path.write_text('{"seconds": 1}')

        def prep(item):
            if item.key == "0":
                src.check_duration(10, item.seconds)

        with patch.object(Path, "replace", side_effect=PermissionError) as replace:
            self.simulate(2, prep, lambda *_: None, lambda *_: None)
        replace.assert_called_once_with(path)
        self.assertEqual(path.read_text(), '{"seconds": 1}')
        self.assertEqual(self.done, ["1"])
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(self.errors[0][0], "0")
        self.assertIsInstance(self.errors[0][1], PermissionError)

    def test_cached_turns_resize_or_fail_before_changing_reservation(self):
        for folder in ("durations", "words", "turns"):
            (p.CACHE / folder).mkdir()
        for i, seconds in enumerate((p.MAX_SECONDS, p.MAX_SECONDS + 1, float("nan"), True)):
            name = f"{i}-demo.json"
            (p.CACHE / "durations" / name).write_text('{"seconds": 1}')
            (p.CACHE / "words" / name).write_text("{}")
            (p.CACHE / "turns" / name).write_text(json.dumps({"duration": seconds}))
        with patch.object(p, "recording") as record:
            p.run_pass(
                [job(i) for i in range(4)],
                self.active,
                None,
                0,
                lambda k, _, seconds, mode: self.done.append((k, seconds)),
                lambda k, exc: self.errors.append((k, str(exc))),
                lambda: None,
            )
        record.assert_not_called()
        self.assertFalse(self.active)
        self.assertEqual(self.done, [("0", p.MAX_SECONDS)])
        self.assertEqual(p.estimate(job(0)), p.MAX_SECONDS)
        self.assertEqual(
            dict(self.errors), {"1": "duration-limit", "2": "bad-duration", "3": "bad-duration"}
        )

    def test_room_for_six(self):
        active = {}
        pending = deque(
            (job(i), n) for i, n in enumerate([5000, 6500, 7300, 11000, 3400, 4600, 1600])
        )
        while (w := p.admit(pending, active)) is not None:
            active[w.key] = w
        self.assertEqual(list(active), ["0", "1", "2", "4", "5", "6"])
        self.assertEqual(pending[0][0][0], "3")
        self.assertEqual(p.admit(pending, {}).key, "3")

    def test_transient_network_errors_only(self):
        def error(code):
            response = src.requests.Response()
            response.status_code = code
            return src.requests.HTTPError(response=response)

        with (
            patch.object(src.time, "sleep"),
            patch.object(
                src, "tracks", side_effect=[error(502), src.requests.Timeout(), "ok"]
            ) as fetch,
        ):
            self.assertEqual(src.audio_tracks(None, None), "ok")
            self.assertEqual(fetch.call_count, 3)
        with patch.object(src, "tracks", side_effect=error(403)) as fetch:
            with self.assertRaises(src.requests.HTTPError):
                src.audio_tracks(None, None)
            self.assertEqual(fetch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
