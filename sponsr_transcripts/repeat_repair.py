"""Repair Whisper loops using time-aligned words without rewriting the rest."""

import re
from bisect import bisect_left, bisect_right
from itertools import accumulate

LOOP = re.compile(r"(.{15,90}?)\1{5,}")
RATE = 16000


def regions(words, text):
    ends = list(accumulate(len(w[2]) for w in words))
    spans = []
    for m in LOOP.finditer(text):
        lo = bisect_right(ends, m.start())
        hi = bisect_left(ends, m.end()) + 1
        if spans and lo <= spans[-1][1] + 8:
            spans[-1] = spans[-1][0], hi
        else:
            spans.append((lo, hi))
    return spans


def norm(token):
    return re.sub(r"\W+", "", token.casefold().replace("ё", "е"))


def anchor(old, new, edge, left):
    # Match two unchanged neighbor words by text and time. Refuse ambiguous cuts.
    for gap in range(7):
        i = edge - 2 - gap if left else edge + gap
        if i < 0 or i + 1 >= len(old):
            break
        pair = [norm(w[2]) for w in old[i : i + 2]]
        if not all(pair):
            continue
        matches = [
            j
            for j in range(len(new) - 1)
            if abs(new[j][0] - old[i][0]) <= 1.5
            and abs(new[j + 1][1] - old[i + 1][1]) <= 1.5
            and [norm(w[2]) for w in new[j : j + 2]] == pair
        ]
        if len(matches) == 1:
            shift = 2 if left else 0
            return i + shift, matches[0] + shift
    return None


def repair(words, spans, audio, recognize):
    # Work backwards so a changed word count cannot move an earlier suspect span.
    result = list(words)
    duration = len(audio) / RATE
    for lo, hi in reversed(spans):
        start = result[lo - 1][1] if lo else 0
        end = result[hi][0] if hi < len(result) else duration
        for padding in (5, 12):
            a = max(0, int((min(start, result[lo][0]) - padding) * RATE))
            b = min(len(audio), int((max(end, result[hi - 1][1]) + padding) * RATE))
            if b <= a or b - a > 180 * RATE:
                return None
            new = [(s + a / RATE, e + a / RATE, t) for s, e, t in recognize(audio[a:b])]
            if not new or any(not (a / RATE <= s <= e <= b / RATE + 0.15) for s, e, _ in new):
                continue
            left = (0, 0) if not a and lo < 2 else anchor(result, new, lo, True)
            right = (
                (len(result), len(new))
                if b == len(audio) and len(result) - hi < 2
                else anchor(result, new, hi, False)
            )
            if not left or not right:
                continue
            start_word, x = left
            stop_word, y = right
            part = new[x:y]
            if not part or LOOP.search("".join(w[2] for w in part)):
                continue
            if start_word and part[0][0] < result[start_word - 1][1] - 0.15:
                continue
            if stop_word < len(result) and part[-1][1] > result[stop_word][0] + 0.15:
                continue
            if part[0][0] > result[start_word][0] + 2 or part[-1][1] < result[stop_word - 1][1] - 2:
                continue
            if any(u[0] > v[0] for u, v in zip(part, part[1:])):
                continue
            if start_word and part[0][2][0].isalnum():
                s, e, t = part[0]
                part[0] = (s, e, " " + t)
            result[start_word:stop_word] = part
            break
        else:
            return None
    return result
