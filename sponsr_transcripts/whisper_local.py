import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
dlls = list((Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"))
os.environ["PATH"] = os.pathsep.join([str(d) for d in dlls] + [os.environ["PATH"]])
handles = [os.add_dll_directory(str(d)) for d in dlls]


def load():
    import ctranslate2
    from faster_whisper import WhisperModel

    print(
        "CUDA",
        ctranslate2.get_cuda_device_count(),
        ctranslate2.get_supported_compute_types("cuda"),
        flush=True,
    )
    return WhisperModel(
        str(Path(".models/large-v3").resolve()),
        device="cuda",
        compute_type="float16",
        local_files_only=True,
    )


def decode(source):
    import subprocess

    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    import numpy as np

    data = subprocess.check_output(
        [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    return np.frombuffer(data, dtype=np.float32)


def transcribe(model, audio, bs=12, beam=2, prevent_loop=False):
    from faster_whisper import BatchedInferencePipeline

    return BatchedInferencePipeline(model=model).transcribe(
        audio,
        language="ru",
        task="transcribe",
        beam_size=beam,
        batch_size=bs,
        temperature=0.0,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},
        without_timestamps=False,
        word_timestamps=True,
        repetition_penalty=1.06 if prevent_loop else 1.02,
        no_repeat_ngram_size=12 if prevent_loop else 0,
    )
