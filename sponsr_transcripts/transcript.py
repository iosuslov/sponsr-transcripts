"""Offline TXT and HTML export from local speech recognition, without time labels."""

import re
from html import escape
from pathlib import Path


def paragraphs(segments):
    """Preserve spoken words. Use silence and sentence boundaries for paragraphs."""
    block = ""
    end = None
    for start, stop, words in segments:
        words = " ".join(words.split())
        if not words:
            continue
        gap = start - end if end is not None else 0
        end = stop
        for n, piece in enumerate(re.split(r'(?<=[.?!…])\s+(?=[А-ЯЁA-Z«„"])', words)):
            sentence_end = re.search(r'[.!?…][»”")]*$', block)
            pause = gap if n == 0 else 0
            if block and (
                pause >= 2
                or (sentence_end and (len(block) >= 420 or pause >= 0.85))
                or (n == 0 and piece.startswith(("— ", "– ")))
            ):
                yield block
                block = ""
            space = (
                " "
                if block and not piece.startswith((".", ",", "!", "?", ":", "…", ")", "»"))
                else ""
            )
            block += space + piece
    if block:
        yield block


def export(segments, title, prefix):
    write_text(list(paragraphs(segments)), title, prefix)


def write_text(parts, title, prefix):
    if not parts:
        raise ValueError("Нет распознанной речи")
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plain = "\n\n".join([title, *parts]) + "\n"

    def render(p):
        label = re.match(r"^(Спикер [0-9]+: )", p)
        if not label:
            return escape(p)
        return "<strong>" + label[1].rstrip() + "</strong> " + escape(p[label.end() :])

    body = "\n".join("<p>" + render(p) + "</p>" for p in parts)
    doc = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
:root{{color-scheme:light dark}}
body{{margin:4vw auto;padding:1rem 5vw;max-width:65ch;font:clamp(18px,2vw,21px)/1.65 Georgia,serif;overflow-wrap:anywhere}}
h1{{font-size:1.75em;line-height:1.2;letter-spacing:-.02em}}
p{{margin:0 0 1em}}
strong{{font:600 .85em system-ui,sans-serif;color:#056556}}
@media(prefers-color-scheme:dark){{strong{{color:#79d7c3}}}}
</style></head><body><article><h1>{escape(title)}</h1>
{body}
</article></body></html>"""
    for ext, text in [(".txt", plain), (".html", doc)]:
        dest = Path(str(prefix) + ext)
        tmp = dest.with_suffix(ext + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)
