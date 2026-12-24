from pathlib import Path

from bs4 import BeautifulSoup


def validate(path, title):
    text = Path(str(path) + ".txt").read_text("utf8")
    page = BeautifulSoup(Path(str(path) + ".html").read_text("utf8"), "html.parser")
    if (
        not page.h1
        or page.h1.get_text() != title
        or "\n\n".join([title] + [p.get_text() for p in page.select("article p")]) + "\n" != text
    ):
        raise ValueError("text-mismatch")
    return len(text)
