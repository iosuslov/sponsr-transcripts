from collections import defaultdict

import numpy as np
import sherpa_onnx as so


def profiles(samples, turns):
    by = defaultdict(list)
    for a, b, k in turns:
        by[k].append((b - a, a, b))
    extractor = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=".models/speakers/voice.onnx", num_threads=1)
    )
    vecs = {}
    for k, ranges in by.items():
        best = sorted(ranges, reverse=True)
        samples_k = []
        for duration, a, b in best[:6]:
            if duration < 1.0 and samples_k:
                continue
            trim = min(0.25, duration * 0.12)
            a += trim
            b -= trim
            if b - a > 7:
                a += (b - a - 7) / 2
                b = a + 7
            samples_k.append(samples[int(a * 16000) : int(b * 16000)])
            if sum(len(x) for x in samples_k) > 18 * 16000:
                break
        data = np.concatenate(samples_k)
        if len(data) < 0.8 * 16000:
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(16000, data)
        stream.input_finished()
        if not extractor.is_ready(stream):
            continue
        vector = np.array(extractor.compute(stream))
        vecs[k] = vector / max(1e-8, np.linalg.norm(vector))
    return vecs


def merge_voices(samples, turns):
    """Combine similar clusters within one recording. Discard embeddings on return."""
    durations = defaultdict(float)
    for x, y, k in turns:
        durations[k] += y - x
    if len(durations) < 2:
        return turns
    vectors = profiles(samples, turns)
    groups = [[k] for k in vectors]
    while len(groups) > 1:
        score, i, j = max(
            (float(np.mean([vectors[x] @ vectors[y] for x in a for y in b])), i, j)
            for i, a in enumerate(groups)
            for j, b in enumerate(groups)
            if j < i
        )
        if score < 0.555:
            break
        groups[j].extend(groups.pop(i))
    mapping = {k: max(group, key=durations.get) for group in groups for k in group}
    return [(x, y, mapping.get(k, k)) for x, y, k in turns]
