import json
import re
import time
from pathlib import Path

from .repeat_repair import LOOP, regions, repair
from .whisper_local import decode, transcribe


def wordlist(s):
    ws = [(float(w.start), float(w.end), w.word) for w in s.words or () if w.word]
    if ws and "".join(w[2] for w in ws).strip() == s.text.strip():
        return ws
    tokens = re.findall(r"\s*\S+", s.text)
    if not tokens:
        return []
    span = s.end - s.start
    n = sum(map(len, tokens))
    result = []
    i = 0
    for token in tokens:
        result.append((s.start + span * i / n, s.start + span * (i + len(token)) / n, token))
        i += len(token)
    return result


def careful(model, audio):
    return model.transcribe(
        audio,
        language="ru",
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        repetition_penalty=1.08,
        no_repeat_ngram_size=12,
    )


def collect_words(segments, key, seconds, progress=None):
    words = []
    last = time.monotonic()
    for s in segments:
        if s.text.strip():
            ws = wordlist(s)
            if words and ws and not ws[0][2][0].isspace() and ws[0][2][0].isalnum():
                ws[0] = (ws[0][0], ws[0][1], " " + ws[0][2])
            words.extend(ws)
        if time.monotonic() - last > 15:
            if progress:
                progress(min(99, round(100 * s.end / seconds)))
            print("WORDS", key, round(s.end), len(words), flush=True)
            last = time.monotonic()
    return words


def checked_pass(model, audio, key, seconds, attempt, progress, prevent):
    if attempt == 0:
        segments, info = transcribe(model, audio, prevent_loop=prevent)
    else:
        segments, info = careful(model, audio)
    if abs(info.duration - seconds) > max(3, seconds * 0.001):
        raise ValueError("duration-error")
    words = collect_words(segments, key, seconds, progress)
    text = "".join(x[2] for x in words)
    if LOOP.search(text):
        marker = Path(".cache") / "repeat_check" / key
        marker.parent.mkdir(exist_ok=True)
        marker.touch()
        spans = regions(words, text)
        print("REPAIR", key, "regions", len(spans), flush=True)

        def recognize(clip):
            print("RECHECK", key, round(len(clip) / 16000, 2), "sec", flush=True)
            segments, _ = careful(model, clip)
            return collect_words(segments, key, len(clip) / 16000)

        words = repair(words, spans, audio, recognize)
        if not words:
            raise ValueError("repetition")
        text = "".join(x[2] for x in words)
        if LOOP.search(text):
            raise ValueError("repetition")
        print("REPAIRED", key, len(spans), flush=True)
    if not words or len(text) < seconds or words[-1][1] < seconds * 0.90:
        raise ValueError("coverage-error")
    return words


def words_for(model, source, key, seconds, attempt=0, progress=None):
    path = Path(".cache/words") / (key + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        item = json.loads(path.read_text("utf8"))
        if abs(item["duration"] - seconds) < 3:
            return item["words"]
    if isinstance(source, tuple):
        from .shared_pcm import samples

        audio = samples(*source)
    else:
        audio = decode(source)
    print("ASR", key, seconds, "batch=12 beam=2" if not attempt else "quality retry", flush=True)
    marker = Path(".cache") / "repeat_check" / key
    prevent = marker.exists()
    try:
        words = checked_pass(model, audio, key, seconds, attempt, progress, prevent)
    except ValueError as exc:
        if attempt or prevent or str(exc) not in ("repetition", "coverage-error"):
            raise
        # Unsafe splice or incomplete output: retry once while PCM is still resident.
        print("BATCH RETRY", key, str(exc), flush=True)
        words = checked_pass(model, audio, key, seconds, 0, progress, True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(duration=seconds, words=words), ensure_ascii=False), "utf8")
    tmp.replace(path)
    marker.unlink(missing_ok=True)
    print("ALIGNED", key, len(words), flush=True)
    return words
