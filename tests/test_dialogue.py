"""Offline regression checks. No network, model, or GPU required."""

import re
import tempfile
import unittest
from html import unescape
from pathlib import Path

from sponsr_transcripts.dialogue import format_dialogue
from sponsr_transcripts.transcript import write_text


class TestFormat(unittest.TestCase):
    def setUp(self):
        self.words = [
            (0, 0.6, " Привет!"),
            (0.7, 1.6, " Как"),
            (1.6, 2.4, " дела?"),
            (2.6, 3.8, " Прекрасно."),
            (3.9, 5.2, " А"),
            (5.25, 5.7, " твои?"),
            (6, 7, " Отлично!"),
        ]

    def test_dialogue(self):
        body, n = format_dialogue(self.words, [(0, 2.5, 9), (2.55, 5.85, 5), (6, 7.5, 9)])
        self.assertEqual(n, 2)
        self.assertEqual(
            body,
            ["Спикер 1: Привет! Как дела?", "Спикер 2: Прекрасно. А твои?", "Спикер 1: Отлично!"],
        )

    def test_short_noise(self):
        body, n = format_dialogue(self.words, [(0, 7, 9), (4.2, 4.6, 8)])
        self.assertEqual(n, 1)
        self.assertNotIn("Спикер", "".join(body))

    def test_crosstalk(self):
        body, n = format_dialogue(self.words, [(0, 2.8, 2), (2.5, 5.8, 7), (5.9, 7.5, 2)])
        self.assertEqual(n, 2)
        self.assertEqual(sum("Спикер 1:" in p for p in body), 2)
        self.assertEqual(sum("Прекрасно." in p for p in body), 1)

    def test_html(self):
        with tempfile.TemporaryDirectory() as d:
            prefix = Path(d) / "example"
            content = ["Спикер 1: Привет, <друг>!", "Спикер 2: А & Б."]
            write_text(content, "Тест", prefix)
            page = prefix.with_suffix(".html").read_text("utf8")
            plain = prefix.with_suffix(".txt").read_text("utf8")
            self.assertIn("<strong>Спикер 1:</strong>", page)
            self.assertNotIn("<друг>", page)
            self.assertEqual(plain.strip().split("\n\n")[1:], content)
            self.assertEqual(
                [unescape(re.sub("<[^>]*>", "", p)) for p in re.findall("<p>(.*?)</p>", page)],
                content,
            )

    def test_punctuation(self):
        words = [
            (0, 1, " Всё"),
            (1, 1.2, "-таки"),
            (1.3, 1.6, " да."),
            (4.1, 5, " Всё"),
            (5, 5.3, " же!"),
        ]
        self.assertEqual(format_dialogue(words, [(0, 6, 1)])[0], ["Всё-таки да.", "Всё же!"])


if __name__ == "__main__":
    unittest.main()
