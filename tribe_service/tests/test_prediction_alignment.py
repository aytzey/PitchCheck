from types import SimpleNamespace

import numpy as np
import pandas as pd

from tribe_service import engine
from tribe_service.research_synthesis import localize_pitch_segments


def test_model_intervals_align_punctuation_and_nonuniform_segments(monkeypatch):
    text = "First, second! Third fourth fifth; final?"
    words = list(engine._WORD_RE.finditer(text))
    events = pd.DataFrame([{"type": "Word", "start": i * .4, "duration": .32,
                            "sentence_char": match.start(), "text": match.group(), "timeline": "default"}
                           for i, match in enumerate(words)])
    segments = [SimpleNamespace(start=0., duration=.8, timeline="default"),
                SimpleNamespace(start=.8, duration=1.2, timeline="default"),
                SimpleNamespace(start=2., duration=.4, timeline="default")]
    metadata = engine._prediction_metadata(text, events, segments, (3, 20484))
    summary = {"temporal_trace": [.3, .1, .2], **metadata}
    localized = localize_pitch_segments(text, summary)
    assert localized["opener"]["text"] == "First, second"
    assert localized["weakest"]["text"] == "Third fourth fifth"
    assert localized["weakest"]["start_seconds"] == .8
    assert localized["weakest"]["stop_seconds"] == 2.
    assert localized["basis"] == "model_segment_event_overlap_v2"
    assert metadata["hemodynamic_lag_already_compensated"] is True


def test_cached_array_retains_owned_metadata_and_drops_it_on_reordering(monkeypatch):
    metadata = {"prediction_shape": [3, 2], "segment_alignment": [{"start_seconds": 0., "stop_seconds": 1.}],
                "alignment_status": "model_segments"}
    prediction = engine.PredictionArray(np.ones((3, 2)), metadata)
    engine._clear_prediction_cache()
    monkeypatch.setattr(engine, "TRIBE_PREDICTION_CACHE_SIZE", 2)
    monkeypatch.setattr(engine, "TRIBE_PREDICTION_CACHE_MAX_BYTES", 4096)
    engine._store_prediction("metadata cache pitch", prediction)
    hit = engine._cached_prediction("metadata cache pitch")
    metadata["segment_alignment"][0]["start_seconds"] = 99
    read = hit.prediction_metadata
    read["segment_alignment"][0]["start_seconds"] = 50
    assert engine._cached_prediction("metadata cache pitch").prediction_metadata["segment_alignment"][0]["start_seconds"] == 0.
    assert not getattr(hit[::-1], "prediction_metadata", {})
    assert not getattr(hit[:2], "prediction_metadata", {})
    assert not getattr(hit * 2, "prediction_metadata", {})
    assert engine.runtime_config()["prediction_cache_bytes"] > hit.nbytes
    engine._clear_prediction_cache()


def test_missing_model_segments_are_not_precise_localization():
    result = localize_pitch_segments("One two three four five six", {"temporal_trace": [.3, .1, .2]})
    assert result["alignment_status"] == "approximate_proportional_legacy"


def test_metadata_does_not_attach_intervals_to_malformed_prediction_shapes():
    segment = SimpleNamespace(start=0., duration=1., timeline="default")
    for shape in [(), (1,), (1, 2, 3)]:
        metadata = engine._prediction_metadata("A source text", None, [segment], shape)
        assert metadata["segment_alignment"] == []
        assert metadata["alignment_status"] == "model_segments_unavailable"


def test_all_nonfinite_has_no_regional_evidence():
    _, summary, _ = engine.analyze_predictions(np.full((3, 20484), np.nan))
    assert summary["empirical_evidence"]["available"] is False
    assert "nonfinite_prediction" in summary["empirical_evidence"]["limitations"]
