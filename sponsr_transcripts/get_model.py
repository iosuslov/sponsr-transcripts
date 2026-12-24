import hashlib
import json
import time
import urllib.request


def install():
    from pathlib import Path

    repo = "Systran/faster-whisper-large-v3"
    folder = Path(".models/large-v3")
    folder.mkdir(exist_ok=True, parents=True)
    with urllib.request.urlopen(
        "https://huggingface.co/api/models/" + repo + "?blobs=true", timeout=45
    ) as r:
        meta = json.load(r)
    for name in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
        "model.bin",
    ):
        data = next((item for item in meta["siblings"] if item["rfilename"] == name), None)
        if data is None:
            continue
        print(name, data["size"], flush=True)
        dst = folder / name
        tmp = folder / (name + ".download")

        def valid(p):
            if not p.exists() or p.stat().st_size != data["size"]:
                return False
            with p.open("rb") as f:
                if "lfs" in data:
                    return hashlib.file_digest(f, "sha256").hexdigest() == data["lfs"]["sha256"]
                return (
                    hashlib.sha1(
                        b"blob " + str(data["size"]).encode() + b"\0" + f.read()
                    ).hexdigest()
                    == data["blobId"]
                )

        if valid(dst):
            continue
        for i in range(6):
            pos = tmp.stat().st_size if tmp.exists() else 0
            if pos == data["size"] and valid(tmp):
                break
            if pos >= data["size"]:
                pos = 0
            try:
                url = f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{name}?download=true"
                req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-"} if pos else {})
                with urllib.request.urlopen(req, timeout=90) as r:
                    if r.status == 200:
                        pos = 0
                    if r.status == 206 and not r.headers["Content-Range"].startswith(
                        f"bytes {pos}-"
                    ):
                        raise ValueError()
                    with tmp.open("ab" if pos else "wb") as f:
                        while chunk := r.read(1024 * 1024):
                            f.write(chunk)
                            if f.tell() % (256 * 1024 * 1024) == 0:
                                print(f.tell(), flush=True)
                if valid(tmp):
                    break
            except Exception as e:
                print(type(e).__name__, getattr(e, "code", None), flush=True)
            time.sleep(3 + i * 2)
        else:
            raise RuntimeError(name)
        tmp.replace(dst)
    print("verified", meta["sha"])
