import hashlib
import json
import tarfile
import time
import urllib.request


def install():
    from pathlib import Path

    root = Path(".models/speakers")
    root.mkdir(exist_ok=True, parents=True)
    expected = {
        "segment.onnx": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        "voice.onnx": "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    }
    for tag, name, dest in [
        (
            "speaker-segmentation-models",
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
            "segment.onnx",
        ),
        ("speaker-recongition-models", "wespeaker_en_voxceleb_resnet34_LM.onnx", "voice.onnx"),
    ]:
        if (root / dest).exists() and hashlib.sha256(
            (root / dest).read_bytes()
        ).hexdigest() == expected[dest]:
            continue
        for attempt in range(4):
            try:
                with urllib.request.urlopen(
                    "https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/" + tag,
                    timeout=20,
                ) as r:
                    a = next(x for x in json.load(r)["assets"] if x["name"] == name)
                with urllib.request.urlopen(a["browser_download_url"], timeout=90) as r:
                    b = r.read()
                if len(b) != a["size"] or (
                    a.get("digest") and "sha256:" + hashlib.sha256(b).hexdigest() != a["digest"]
                ):
                    raise ValueError("size or digest")
                break
            except Exception as e:
                print(type(e).__name__, getattr(e, "code", None))
                if attempt == 3:
                    raise
                time.sleep(3)
        if name.endswith(".bz2"):
            import io

            with tarfile.open(fileobj=io.BytesIO(b), mode="r:bz2") as t:
                print(t.getnames()[:12])
                entry = next(
                    m for m in t.getmembers() if m.isfile() and m.name.endswith("/model.onnx")
                )
                b = t.extractfile(entry).read()
        if hashlib.sha256(b).hexdigest() != expected[dest]:
            raise ValueError("model-digest")
        tmp = root / (dest + ".download")
        tmp.write_bytes(b)
        tmp.replace(root / dest)
        print(dest, len(b), hashlib.sha256(b).hexdigest())
