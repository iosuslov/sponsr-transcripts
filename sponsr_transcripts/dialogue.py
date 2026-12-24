"""Assign each recognized word once, then group consecutive turns without exposing times."""

import re
from collections import Counter
from itertools import groupby

from .transcript import paragraphs


def speakers(turns):
    totals = Counter()
    for a, b, k in turns:
        totals[k] += b - a
    if not totals:
        raise ValueError("no-voices")
    lead = totals.most_common(1)[0][0]
    return {k for k, t in totals.items() if k == lead or t >= 1.4}


def assign(words, turns):
    ids = speakers(turns)
    if len(ids) == 1:
        return [next(iter(ids))] * len(words)
    spans = sorted((a, b, k) for a, b, k in turns if k in ids)
    cursor = 0
    # A small cost for speaker changes suppresses jumps during crosstalk.
    score = {k: 0.0 for k in ids}
    paths = []
    for i, (a, b, text) in enumerate(words):
        b = max(b, a + 0.04)
        while cursor + 1 < len(spans) and spans[cursor][1] < a - 2:
            cursor += 1
        affinity = {}
        for j in range(cursor, len(spans)):
            x, y, k = spans[j]
            overlap = min(b, y) - max(a, x)
            affinity[k] = max(
                affinity.get(k, -100),
                overlap / (b - a) if overlap >= 0 else -0.5 + max(-1, overlap * 1.4),
            )
            if x > b + 2:
                break
        prior = words[i - 1][2].strip() if i else ""
        boundary = bool(re.search(r"[?!….:»]$", prior)) or (i and a - words[i - 1][1] > 0.34)
        cost = 0.27 if boundary else 0.87
        if not text.startswith(" ") and not boundary:
            cost = 1.45
        best = max(score, key=score.get)
        back = {k: k if score[k] >= score[best] - cost else best for k in ids}
        paths.append(back)
        score = {
            k: score[back[k]]
            - (0 if back[k] == k else cost)
            + affinity.get(k, -1.5) * min(1, (b - a) / 0.16)
            for k in ids
        }
    labels = []
    k = max(score, key=score.get)
    for prev in reversed(paths):
        labels.append(k)
        k = prev[k]
    labels.reverse()

    # Prefer a nearby sentence break to a cut in the middle of a phrase.
    def ends(j):
        return bool(re.search(r'[.?!…][»”")]*$', words[j][2].strip()))

    for i in range(1, len(labels) - 1):
        if labels[i] == labels[i - 1]:
            continue
        if (
            labels[i - 1] == labels[i + 1]
            and not ends(i)
            and not ends(i - 1)
            and words[i][2].strip().islower()
        ):
            labels[i] = labels[i - 1]
    edges = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]] + [len(labels)]
    for j in range(1, len(edges) - 1):
        i = edges[j]
        if ends(i - 1) or words[i][0] - words[i - 1][1] > 0.45:
            continue
        candidates = [
            q
            for q in range(max(edges[j - 1] + 1, i - 2), min(edges[j + 1], i + 3))
            if ends(q - 1) and abs(words[q][0] - words[i][0]) < 0.78
        ]
        if candidates:
            q = min(candidates, key=lambda q: abs(words[q][0] - words[i][0]))
            labels[min(i, q) : max(i, q)] = [labels[i - 1] if q > i else labels[i]] * abs(q - i)
            edges[j] = q
    return labels


def format_dialogue(words, turns):
    if not words:
        raise ValueError("no-words")
    labels = assign(words, turns)
    names = {k: i + 1 for i, k in enumerate(dict.fromkeys(labels))}
    parts = []
    for k, run in groupby(zip(labels, words), key=lambda x: x[0]):
        blocks = []
        for _, (a, b, token) in run:
            if blocks and not (
                token.startswith(" ")
                and (a - blocks[-1][1] > 0.84 or re.search(r"[.!?…»]$", blocks[-1][2]))
            ):
                blocks[-1][1] = b
                blocks[-1][2] += token
            else:
                blocks.append([a, b, token])
        group = list(paragraphs(blocks))
        if not group:
            continue
        if len(names) > 1:
            group[0] = f"Спикер {names[k]}: " + group[0]
        parts.extend(group)
    before = re.sub(r"\s+", "", "".join(w for _, _, w in words))
    after = re.sub(r"\s+", "", "".join(re.sub(r"^Спикер \d+: ", "", p) for p in parts))
    if before != after:
        raise ValueError("dropped-words")
    return parts, len(names)
