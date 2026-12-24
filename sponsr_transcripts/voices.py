import sherpa_onnx as so


def engine(threshold=0.52, shift=0.50):
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=".models/speakers/segment.onnx", window_shift_ratio=shift
            ),
            num_threads=1,
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(
            model=".models/speakers/voice.onnx", num_threads=1
        ),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=threshold),
        min_duration_on=0.25,
        min_duration_off=0.32,
    )
    if not cfg.validate():
        raise RuntimeError("invalid diarization models")
    return so.OfflineSpeakerDiarization(cfg)


def process(model, samples):
    result = model.process(samples).sort_by_start_time()
    return [(r.start, r.end, r.speaker) for r in result]
