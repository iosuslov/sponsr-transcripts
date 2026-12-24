"""Synthetic, offline tests for loop repair and failure handling."""

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sponsr_transcripts import timed
from sponsr_transcripts.repeat_repair import RATE, regions, repair


def sequence(tokens):
    return [(i, i + 0.85, " " + w) for i, w in enumerate(tokens)]


def segment(words):
    return SimpleNamespace(
        text="".join(t for s, e, t in words),
        end=words[-1][1],
        words=[SimpleNamespace(start=s, end=e, word=t) for s, e, t in words],
    )


def ranges(words):
    return regions(words, segment(words).text)


class Repair(unittest.TestCase):
    def setUp(self):
        self.original = sequence(["слово" + str(i) for i in range(60)])
        self.bad = list(self.original)
        for i in range(20, 26):
            self.bad[i] = (i, i + 0.85, " ОшибочныйПовтор")
        self.audio = range(60 * RATE)
        self.calls = []

    def clip(self, audio):
        a = audio.start / RATE
        b = audio.stop / RATE
        self.calls.append((a, b))
        return [(s - a, e - a, t) for s, e, t in self.original if a <= s and e <= b]

    def test_local(self):
        self.assertEqual(ranges(self.bad), [(20, 26)])
        self.assertEqual(repair(self.bad, ranges(self.bad), self.audio, self.clip), self.original)
        self.assertEqual(len(self.calls), 1)
        a, b = self.calls[0]
        self.assertTrue(0 < a < 20 < 26 < b < 60)

    def test_multiple_regions_and_edges(self):
        for i in [*range(6), *range(54, 60)]:
            self.bad[i] = (i, i + 0.85, " ПовторяющийсяТекст")
        self.assertEqual(repair(self.bad, ranges(self.bad), self.audio, self.clip), self.original)
        self.assertEqual(len(self.calls), 3)

    def test_unreliable_context(self):
        def mismatch(audio):
            return [(s, e, " Неверно") for s, e, t in self.clip(audio)]

        self.assertIsNone(repair(self.bad, ranges(self.bad), self.audio, mismatch))
        self.assertEqual(len(self.calls), 2)
        self.assertIsNone(repair(self.bad, ranges(self.bad), self.audio, lambda _: []))

        def unchanged(audio):
            a = audio.start / RATE
            return [(s - a, e - a, t) for s, e, t in self.bad if a <= s and e <= audio.stop / RATE]

        self.assertIsNone(repair(self.bad, ranges(self.bad), self.audio, unchanged))

    def test_retry_without_redownload(self):
        for case in ("good", "local", "fallback", "failed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                passes = []

                def batch(model, audio, prevent_loop):
                    passes.append(prevent_loop)
                    words = (
                        self.original
                        if case == "good" or (case == "fallback" and prevent_loop)
                        else self.bad
                    )
                    return [segment(words)], SimpleNamespace(duration=60)

                def careful(model, audio):
                    return ([segment(self.clip(audio))] if case == "local" else []), None

                with (
                    patch.object(timed, "transcribe", batch),
                    patch.object(timed, "careful", careful) as _,
                    patch.object(timed, "decode", return_value=self.audio) as decoder,
                ):
                    path = Path(".cache/words/123.json")
                    if case == "failed":
                        with self.assertRaisesRegex(ValueError, "repetition"):
                            timed.words_for(None, "sample", "123", 60)
                        self.assertFalse(path.exists())
                        self.assertTrue(Path(".cache/repeat_check/123").exists())
                    else:
                        self.assertEqual(timed.words_for(None, "sample", "123", 60), self.original)
                        self.assertTrue(path.exists())
                        self.assertFalse(Path(".cache/repeat_check/123").exists())
                    decoder.assert_called_once()
                    self.assertEqual(
                        passes, [False, True] if case in ("failed", "fallback") else [False]
                    )
