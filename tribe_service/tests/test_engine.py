import gc
import os
import sys
import weakref
from collections import OrderedDict
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

os.environ["TRIBE_ALLOW_MOCK"] = "1"

from tribe_service.engine import (
    _MockModel,
    analyze_predictions,
    band_score,
    clamp,
    derive_persuasion_signals,
    extract_features,
    last_score_metrics,
    runtime_config,
    score_text,
    safe_ratio,
    summarize_fmri_output,
    weighted_signal,
    FEATURE_KEYS,
    PERSUASION_SIGNAL_KEYS,
    _patch_exca_no_value_alias,
)
from tribe_service.gpu_arbiter import GpuOutOfMemoryError


@pytest.fixture
def cuda_scoring_runtime(monkeypatch):
    from tribe_service import engine
    state = SimpleNamespace(attempts=[], model_refs=[], batch_size=4, fail_batch_one=False)

    class CudaModel(_MockModel):
        def predict(self, events):
            runtime = engine._loaded_runtime_config
            state.attempts.append((runtime["text_device"], runtime["text_batch_size"]))
            if runtime["text_device"] == "cuda" and (runtime["text_batch_size"] > 1 or state.fail_batch_one):
                try:
                    raise RuntimeError("CUDA out of memory")
                except RuntimeError as cause:
                    raise RuntimeError("Model loading went wrong") from cause
            return np.ones((2, 3), dtype=np.float32)

    def load():
        if engine._model is None:
            engine._model = CudaModel()
            state.model_refs.append(weakref.ref(engine._model))
            engine._loaded_runtime_config = {
                "device": "cuda",
                "text_device": engine._runtime_text_device_override or "cuda",
                "text_batch_size": engine._runtime_text_batch_size_override or state.batch_size,
            }
        return engine._model

    def release():
        gc.collect()
        if engine._model is None:
            assert all(ref() is None for ref in state.model_refs), "OOM traceback retained the unloaded model"

    monkeypatch.setattr(engine, "_model", None)
    monkeypatch.setattr(engine, "_loaded_runtime_config", {})
    monkeypatch.setattr(engine, "_runtime_text_device_override", None)
    monkeypatch.setattr(engine, "_runtime_text_batch_size_override", None)
    monkeypatch.setattr(engine, "TRIBE_PREDICTION_CACHE_SIZE", 0)
    monkeypatch.setattr(engine, "get_model", load)
    monkeypatch.setattr(engine, "_release_cuda_cache", release)
    return state


class TestHelpers:
    def test_clamp_within_range(self):
        assert clamp(50.0) == 50.0

    def test_clamp_below(self):
        assert clamp(-10.0) == 0.0

    def test_clamp_above(self):
        assert clamp(150.0) == 100.0

    def test_band_score_boundaries(self):
        assert band_score(0.0, 0.0, 1.0) == 0.0
        assert band_score(0.5, 0.0, 1.0) == 50.0
        assert band_score(1.0, 0.0, 1.0) == 100.0

    def test_band_score_clamps(self):
        assert band_score(-1.0, 0.0, 1.0) == 0.0
        assert band_score(2.0, 0.0, 1.0) == 100.0

    def test_band_score_equal_range(self):
        assert band_score(5.0, 5.0, 5.0) == 50.0

    def test_safe_ratio_normal(self):
        assert safe_ratio(10.0, 5.0) == 2.0

    def test_safe_ratio_zero_denom(self):
        assert safe_ratio(10.0, 0.0, -1.0) == -1.0

    def test_weighted_signal(self):
        result = weighted_signal([(100.0, 1.0), (0.0, 1.0)])
        assert abs(result - 50.0) < 1e-6


class TestScoreText:
    @pytest.mark.parametrize("prediction_fails", [False, True])
    def test_feature_cleanup_reloads_recreated_memmap_files(self, monkeypatch, tmp_path, prediction_fails):
        cachedict = pytest.importorskip("exca.cachedict")
        from tribe_service import engine
        cache = cachedict.CacheDict(tmp_path, cache_type="MemmapArrayFile", permissions=0o700)
        with cache.write():
            cache["first"] = np.full((2, 3), 11, dtype=np.float32)
            cache["second"] = np.full((2, 3), 22, dtype=np.float32)
        for key, value in [("first", 11), ("second", 22)]:
            np.testing.assert_array_equal(cache[key], np.full((2, 3), value))
        model = engine._MockModel()
        model.data = SimpleNamespace(text_feature=SimpleNamespace(infra=SimpleNamespace(cache_dict=cache)))
        monkeypatch.setattr(engine, "get_model", lambda: model)
        if prediction_fails:
            def fail(_):
                raise RuntimeError("predict failed")
            monkeypatch.setattr(model, "predict", fail)
            with pytest.raises(RuntimeError, match="predict failed"):
                engine._score_text_once("A valid cleanup failure test", retry_index=0)
        else:
            engine._score_text_once("A valid cleanup success test", retry_index=0)
        assert not cache
        # exca reshuffles extraction: new offsets must never read the old, unlinked inode.
        # A new writer also requires fresh JSONL reader offsets, not just fresh array maps.
        writer = cachedict.CacheDict(tmp_path, cache_type="MemmapArrayFile", permissions=0o700)
        with writer.write():
            writer["second"] = np.full((2, 3), 22, dtype=np.float32)
            writer["first"] = np.full((2, 3), 11, dtype=np.float32)
        for key, value in [("first", 11), ("second", 22)]:
            np.testing.assert_array_equal(cache[key], np.full((2, 3), value))
        assert cache.permissions == 0o700 and cache.cache_type == "MemmapArrayFile"

    def test_feature_cache_is_cleared_on_success_and_failure(self, monkeypatch):
        from tribe_service import engine
        cache = {"customer-context": np.ones((2, 3))}
        model = engine._MockModel()
        model.data = SimpleNamespace(text_feature=SimpleNamespace(infra=SimpleNamespace(cache_dict=cache)))
        monkeypatch.setattr(engine, "get_model", lambda: model)
        engine._score_text_once("A valid feature-cache cleanup test", retry_index=0)
        assert not cache
        cache["customer-context"] = np.ones((2, 3))
        def fail(_):
            raise RuntimeError("predict failed")
        monkeypatch.setattr(model, "predict", fail)
        with pytest.raises(RuntimeError, match="predict failed"):
            engine._score_text_once("A valid feature-cache failure test", retry_index=0)
        assert not cache

    @pytest.fixture
    def patched_text_feature(self, monkeypatch):
        torch = pytest.importorskip("torch")
        text = pytest.importorskip("neuralset.extractors.text")
        from exca import MapInfra
        from tribe_service import engine

        feature_class = text.HuggingFaceText
        original = feature_class._get_data.fget.method
        for obj, attr in [
            (feature_class._get_data.fget, "method"),
            (feature_class, "_load_model"),
            (MapInfra, "_method_override_futures"),
            (MapInfra, "_call_and_store"),
        ]:
            monkeypatch.setattr(obj, attr, getattr(obj, attr))
        monkeypatch.setattr(feature_class, "_pitchscore_accelerate_patched", False, raising=False)
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        engine._patch_neuralset_hf_text_runtime()
        return torch, feature_class, original

    @pytest.mark.parametrize("padding_side", ["left", "right"])
    def test_target_token_copy_uses_mask_with_distinct_pad_eos_ids(self, patched_text_feature, padding_side):
        torch, feature_class, original = patched_text_feature
        optimized = feature_class._get_data.fget.method

        class Inputs(dict):
            def to(self, _):
                return self

        class Tokenizer:
            def encode(self, value, **_):
                return [128039 if word == "<eos>" else i + 1 for i, word in enumerate(value.split())]
            def __call__(self, values, **_):
                tokens = [self.encode(value) for value in values]
                width = max(map(len, tokens))
                padded, masks = [], []
                for row in tokens:
                    pads = [0] * (width - len(row))
                    padded.append(pads + row if padding_side == "left" else row + pads)
                    masks.append([int(token != 0) for token in padded[-1]])
                return Inputs(input_ids=torch.tensor(padded), attention_mask=torch.tensor(masks))

        class Model:
            def __call__(self, input_ids, **_):
                states = tuple(input_ids[..., None].float().repeat(1, 1, 3) + layer for layer in range(4))
                return type("Outputs", (dict,), {"hidden_states": states})(hidden_states=states)

        feature = SimpleNamespace(batch_size=2, device="cpu", contextualized=True, tokenizer=Tokenizer(),
                                  model=Model(), _pad_id=128039, cache_all_layers=True, cache_n_layers=None,
                                  _aggregate_tokens=lambda value: value.float().mean(dim=1),
                                  _aggregate_layers=lambda value: value.mean(axis=0))
        events = [SimpleNamespace(text="two words", context="a prefix two words"),
                  SimpleNamespace(text="short", context="short")]
        for contextualized in [True, False]:
            feature.contextualized = contextualized
            feature.batch_size = 1  # No padding: upstream gives the target-token reference.
            expected = list(original(feature, events))
            feature.batch_size = 2
            actual = list(optimized(feature, events))
            for before, after in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(before, after)
        eos_events = [SimpleNamespace(text="<eos>", context=""), SimpleNamespace(text="three real tokens", context="")]
        eos_state = list(optimized(feature, eos_events))[0]
        np.testing.assert_array_equal(eos_state, np.array([[128039 + layer] * 3 for layer in range(4)]))

    @pytest.fixture
    def causal_text_feature(self, patched_text_feature):
        torch, feature_class, _ = patched_text_feature

        class Inputs(dict):
            def to(self, _):
                return self

        class Tokenizer:
            model_max_length = 8192

            def encode(self, value, *, add_special_tokens):
                assert not add_special_tokens
                # Standalone "blue!" merges, but the merge disappears before a space.
                return [500] if value == "red blue!" else [ord(char) for char in value]

            def __call__(self, texts, *, add_special_tokens, return_tensors, padding, truncation):
                assert return_tensors == "pt"
                rows = [self.encode(value, add_special_tokens=add_special_tokens) for value in texts]
                if truncation:
                    rows = [row[-self.model_max_length:] for row in rows]
                width = max(map(len, rows))
                masks = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
                rows = [row + [0] * (width - len(row)) if padding else row for row in rows]
                return Inputs(input_ids=torch.tensor(rows), attention_mask=torch.tensor(masks))

        class Model:
            def __init__(self):
                self.calls = []

            def __call__(self, input_ids, attention_mask, *, output_hidden_states):
                assert output_hidden_states
                self.calls.append(tuple(attention_mask.sum(dim=1).tolist()))
                cumulative = (input_ids * attention_mask).cumsum(dim=1).float()
                states = tuple(torch.stack((cumulative + layer, cumulative * (layer + 1)), dim=-1)
                               for layer in range(3))
                return type("Outputs", (dict,), {"hidden_states": states})(hidden_states=states)

        feature = SimpleNamespace(batch_size=1, device="cpu", contextualized=True, tokenizer=Tokenizer(),
                                  model=Model(), cache_all_layers=True, cache_n_layers=None,
                                  _aggregate_tokens=lambda value: value.mean(dim=1),
                                  _aggregate_layers=lambda value: value.mean(axis=0))
        return feature_class, feature

    @pytest.mark.parametrize(("texts", "model_max_length", "expected_calls"), [
        (["red blue green"], 8192, [(14,)]),
        (["red blue green", "orange purple white"], 8192, [(14,), (19,)]),
        (["red blue! green"], 8192, [(15,), (1,)]),
        (["red " + "a" * 4093 + " end"], 8192, [(3,), (4097,), (4101,)]),
        (["red blue green"], 10, [(3,), (8,), (10,)]),
    ])
    def test_text_single_pass_matches_legacy(self, monkeypatch, causal_text_feature,
                                             texts, model_max_length, expected_calls):
        from tribe_service import engine

        text_feature_class, feature = causal_text_feature
        feature.tokenizer.model_max_length = model_max_length
        events = []
        for text in texts:
            context = ""
            for word in text.split():
                context = f"{context} {word}" if context else word
                events.append(SimpleNamespace(text=word, context=context))

        get_data = text_feature_class._get_data.fget.method
        monkeypatch.setattr(engine, "TRIBE_TEXT_SINGLE_PASS", False)
        legacy = list(get_data(feature, events))
        assert len(feature.model.calls) == len(events)
        feature.model.calls.clear()
        monkeypatch.setattr(engine, "TRIBE_TEXT_SINGLE_PASS", True)
        single_pass = list(get_data(feature, events))
        assert feature.model.calls == expected_calls
        for expected, actual in zip(legacy, single_pass, strict=True):
            assert expected.dtype == actual.dtype
            np.testing.assert_array_equal(expected, actual)

    def test_text_single_pass_uses_caller_order_through_exca(self, monkeypatch, tmp_path, causal_text_feature):
        from tribe_service import engine

        text_feature_class, fake = causal_text_feature
        monkeypatch.setattr(text_feature_class, "_REPOS", ["openai-community/gpt2"])
        feature = text_feature_class(device="cpu", batch_size=1, infra={"folder": tmp_path})
        feature._model = fake.model
        feature._tokenizer = fake.tokenizer
        events = [SimpleNamespace(text=word, context=context) for word, context in
                  [("red", "red"), ("blue", "red blue"), ("green", "red blue green")]]
        monkeypatch.setattr(engine, "TRIBE_TEXT_SINGLE_PASS", True)
        monkeypatch.setattr(np.random, "shuffle", lambda items: items.reverse())
        expected = list(text_feature_class._get_data.fget.method(feature, events))
        fake.model.calls.clear()
        actual = list(feature._get_data(events))
        assert fake.model.calls == [(14,)]
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_offline_text_model_check_uses_only_existing_cached_config(self, monkeypatch):
        from tribe_service import engine
        text, hub = ModuleType("neuralset.extractors.text"), ModuleType("huggingface_hub")

        class TextFeature:
            _REPOS = []
            _get_data = SimpleNamespace(fget=SimpleNamespace(method=None))

        text.HuggingFaceText, text.part_reversal = TextFeature, lambda _: None
        hub.try_to_load_from_cache = lambda *args: "/cached/config.json"
        monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
        monkeypatch.setitem(sys.modules, "neuralset.extractors.text", text)
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        engine._patch_neuralset_hf_text_runtime()
        assert TextFeature._REPOS == [engine.TRIBE_TEXT_MODEL]
        del TextFeature._pitchscore_accelerate_patched
        TextFeature._REPOS = []
        hub.try_to_load_from_cache = lambda *args: None
        engine._patch_neuralset_hf_text_runtime()
        assert TextFeature._REPOS == []

    @pytest.mark.parametrize("fallback_devices", ["none", "cpu", "accelerate,cpu"])
    def test_cuda_oom_retries_batch_one_before_offload(self, monkeypatch, cuda_scoring_runtime, fallback_devices):
        from tribe_service import engine
        monkeypatch.setattr(engine, "TRIBE_OOM_FALLBACK_TEXT_DEVICE", fallback_devices)
        result = engine.score_text("word " * 621)
        np.testing.assert_array_equal(result, np.ones((2, 3), dtype=np.float32))
        assert cuda_scoring_runtime.attempts == [("cuda", 4), ("cuda", 1)]
        assert engine.last_score_metrics()["word_count"] == 621
        assert len(engine.last_score_metrics()["failed_attempts"]) == 1
        # Keep the recovered batch for later requests instead of repeating the same OOM.
        engine.score_text("A subsequent short pitch")
        assert cuda_scoring_runtime.attempts[-1] == ("cuda", 1)

    @pytest.mark.parametrize("initial_batch", [1, 4])
    def test_cuda_oom_without_offload_fails_boundedly_and_next_score_works(self, monkeypatch, cuda_scoring_runtime, initial_batch):
        from tribe_service import engine
        cuda_scoring_runtime.batch_size = initial_batch
        cuda_scoring_runtime.fail_batch_one = True
        monkeypatch.setattr(engine, "TRIBE_OOM_FALLBACK_TEXT_DEVICE", "none")
        with pytest.raises(GpuOutOfMemoryError) as caught:
            engine.score_text("word " * 621)
        assert caught.value.reason == "gpu_oom"
        expected = [("cuda", initial_batch)] + ([("cuda", 1)] if initial_batch > 1 else [])
        assert cuda_scoring_runtime.attempts == expected
        assert engine._model is None
        metrics = engine.last_score_metrics()
        assert metrics["ok"] is False
        assert [failure["runtime"]["text_batch_size"] for failure in metrics["failed_attempts"]] == [batch for _, batch in expected]
        assert all(failure["error_code"] == "cuda_oom" for failure in metrics["failed_attempts"])
        cuda_scoring_runtime.fail_batch_one = False
        assert engine.score_text("The next short request succeeds").shape == (2, 3)
        assert cuda_scoring_runtime.attempts[-1] == ("cuda", 1)

    def test_wrapped_cuda_oom_is_recovered_by_cpu_fallback(self, monkeypatch, cuda_scoring_runtime):
        from tribe_service import engine
        cuda_scoring_runtime.fail_batch_one = True
        monkeypatch.setattr(engine, "TRIBE_OOM_FALLBACK_TEXT_DEVICE", "cpu")
        result = engine.score_text("Wrapped OOM recovery regression check")
        assert result.shape == (2, 3)
        assert cuda_scoring_runtime.attempts == [("cuda", 4), ("cuda", 1), ("cpu", 1)]

    def test_runtime_warmup_oom_releases_model(self, monkeypatch):
        from tribe_service import engine

        class TextFeature:
            @property
            def model(self):
                raise RuntimeError("CUDA out of memory")

        model = SimpleNamespace(data=SimpleNamespace(text_feature=TextFeature()))
        monkeypatch.setattr(engine, "_model", model)
        monkeypatch.setattr(engine, "TRIBE_ALLOW_MOCK", False)
        monkeypatch.setattr(engine, "get_model", lambda: engine._model)
        cleaned = []
        monkeypatch.setattr(engine, "_release_cuda_cache", lambda: cleaned.append(True))
        with pytest.raises(GpuOutOfMemoryError):
            engine.load_runtime_models()
        assert not engine.is_model_loaded()
        assert cleaned == [True]

    def test_prediction_cache_survives_unload_and_reload(self, monkeypatch):
        from tribe_service import engine

        monkeypatch.setattr(engine, "_prediction_cache", OrderedDict())
        monkeypatch.setattr(engine, "_prediction_cache_bytes", 0)
        monkeypatch.setattr(engine, "_model", None)
        monkeypatch.setattr(engine, "TRIBE_ALLOW_MOCK", True)
        monkeypatch.setattr(engine, "_runtime_text_device_override", None)
        monkeypatch.setattr(engine, "_runtime_text_batch_size_override", None)
        monkeypatch.setattr(engine, "_release_cuda_cache", lambda: None)
        monkeypatch.setattr(engine, "_reset_cuda_peak_memory", lambda: None)
        monkeypatch.setattr(engine, "_cuda_memory_metrics_gb", lambda: None)
        message = "A cached prediction persists across model reloads"
        first = engine.score_text(message)
        engine.unload_model()
        assert not engine.is_model_loaded()

        def unexpected_gpu_call(*args, **kwargs):
            pytest.fail("A cached prediction accessed the GPU")

        with monkeypatch.context() as cached:
            cached.setattr(engine, "_score_text_once", unexpected_gpu_call)
            cached.setattr(engine, "_cuda_memory_metrics_gb", unexpected_gpu_call)
            np.testing.assert_array_equal(engine.score_text(message), first)
            assert not engine.is_model_loaded()
            engine.load_runtime_models()
            np.testing.assert_array_equal(engine.score_text(message), first)
        assert engine.last_score_metrics()["cache_hit"] is True
        monkeypatch.setattr(engine, "TRIBE_TEXT_MODEL", "a-different-text-model")
        assert engine._cached_prediction(message) is None

    def test_text_model_survives_between_pitches_but_unload_option_is_respected(self, monkeypatch):
        from tribe_service import engine

        class TextFeature:
            _model = object()

        main = ModuleType("tribev2.main")
        text = ModuleType("neuralset.extractors.text")
        text.HuggingFaceText = TextFeature
        main._free_extractor_model = lambda extractor: delattr(extractor, "_model")
        monkeypatch.setitem(sys.modules, "tribev2.main", main)
        monkeypatch.setitem(sys.modules, "neuralset.extractors.text", text)
        monkeypatch.setattr(engine, "TRIBE_UNLOAD_TEXT_MODEL_AFTER_SCORE", False)
        engine._patch_tribe_text_model_lifetime()
        feature = TextFeature()
        feature._model = object()
        main._free_extractor_model(feature)
        assert hasattr(feature, "_model")
        monkeypatch.setattr(engine, "TRIBE_UNLOAD_TEXT_MODEL_AFTER_SCORE", True)
        main._free_extractor_model(feature)
        assert "_model" not in vars(feature)

    def test_patch_exca_no_value_alias_restores_legacy_path(self, monkeypatch):
        class SentinelNoValue:
            pass

        exca = ModuleType("exca")
        steps = ModuleType("exca.steps")
        base = ModuleType("exca.steps.base")
        identity = ModuleType("exca.steps.identity")
        identity.NoValue = SentinelNoValue
        exca.steps = steps
        steps.base = base
        steps.identity = identity

        monkeypatch.setitem(sys.modules, "exca", exca)
        monkeypatch.setitem(sys.modules, "exca.steps", steps)
        monkeypatch.setitem(sys.modules, "exca.steps.base", base)
        monkeypatch.setitem(sys.modules, "exca.steps.identity", identity)

        _patch_exca_no_value_alias()

        assert base.NoValue is SentinelNoValue

    def test_returns_ndarray(self):
        result = score_text("This is a test pitch for a product launch")
        assert isinstance(result, np.ndarray)
        assert result.ndim == 2

    def test_returns_float32(self):
        result = score_text("Another test pitch message here")
        assert result.dtype == np.float32

    def test_repeated_message_uses_prediction_cache(self):
        message = "Unique cache test pitch with concrete proof and Tuesday CTA"

        first = score_text(message)
        first_metrics = last_score_metrics()
        second = score_text(message)
        second_metrics = last_score_metrics()

        assert np.array_equal(first, second)
        assert first_metrics["cache_hit"] is False
        assert second_metrics["cache_hit"] is True
        assert runtime_config()["prediction_cache_entries"] >= 1

    def test_failed_score_metrics_do_not_expose_exception_text(self, monkeypatch):
        class FailingModel(_MockModel):
            def predict(self, events):
                raise RuntimeError("secret customer pitch phrase")

        monkeypatch.setattr("tribe_service.engine.get_model", lambda: FailingModel())

        with pytest.raises(RuntimeError):
            score_text("This customer pitch contains sensitive launch copy")

        metrics = last_score_metrics()
        assert metrics["ok"] is False
        assert "secret customer pitch phrase" not in repr(metrics)
        assert "sensitive launch copy" not in repr(metrics)
        assert metrics["failed_attempts"][0]["error_type"] == "RuntimeError"
        assert metrics["failed_attempts"][0]["error_code"] == "runtime_error"
        assert "error" not in metrics["failed_attempts"][0]


class TestExtractFeatures:
    def test_returns_all_keys(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        features = extract_features(preds)
        assert set(features.keys()) == set(FEATURE_KEYS)
        assert len(features) == 10

    def test_all_values_are_floats(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        features = extract_features(preds)
        for key, val in features.items():
            assert isinstance(val, float), f"{key} is not float: {type(val)}"

    def test_single_segment(self):
        preds = np.random.RandomState(42).rand(1, 20).astype(np.float32)
        features = extract_features(preds)
        assert len(features) == 10
        assert features["temporal_std"] == 0.0

    def test_summarize_fmri_output_labels_direct_trace_as_synthetic(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        summary = summarize_fmri_output(preds, text_input_mode="direct")

        assert summary["temporal_trace_basis"] == "synthetic_word_order"
        assert summary["temporal_segment_label"] == "synthetic word-order segment"
        assert "not real elapsed seconds" in summary["temporal_trace_note"]
        assert summary["response_kind"] == "tribe_predicted_fmri_analogue"
        assert summary["prediction_subject_basis"] == "average_subject"
        assert summary["cortical_mesh"] == "fsaverage5"
        assert summary["hemodynamic_lag_seconds"] == 5.0

    def test_summarize_fmri_output_labels_tts_trace_as_real_time(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        summary = summarize_fmri_output(preds, text_input_mode="tts")

        assert summary["temporal_trace_basis"] == "real_time_seconds"
        assert summary["temporal_segment_label"] == "second"


class TestDerivePersuasionSignals:
    def test_returns_all_keys(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        raw = extract_features(preds)
        signals = derive_persuasion_signals(raw)
        assert set(signals.keys()) == set(PERSUASION_SIGNAL_KEYS)
        assert len(signals) == 6

    def test_all_values_in_range(self):
        preds = np.random.RandomState(42).rand(5, 20).astype(np.float32)
        raw = extract_features(preds)
        signals = derive_persuasion_signals(raw)
        for key, val in signals.items():
            assert isinstance(val, float), f"{key} is not float"
            assert 0.0 <= val <= 100.0, f"{key}={val} out of [0,100]"

    def test_empty_features_doesnt_crash(self):
        signals = derive_persuasion_signals({})
        assert len(signals) == 6
        for val in signals.values():
            assert 0.0 <= val <= 100.0

    def test_malformed_raw_features_do_not_create_nan_signals(self):
        signals = derive_persuasion_signals({
            "global_mean_abs": float("nan"),
            "global_peak_abs": float("inf"),
            "temporal_std": -1.0,
            "early_mean": None,
            "late_mean": "bad",
            "max_temporal_delta": float("-inf"),
            "spatial_spread": 4.0,
            "focus_ratio": float("nan"),
            "sustain_ratio": -3.0,
            "arc_ratio": float("inf"),
        })

        assert set(signals.keys()) == set(PERSUASION_SIGNAL_KEYS)
        for val in signals.values():
            assert np.isfinite(val)
            assert 0.0 <= val <= 100.0

    def test_extract_features_sanitizes_nan_and_1d_predictions(self):
        features = extract_features(np.array([1.0, np.nan, np.inf], dtype=np.float32))

        assert set(features.keys()) == set(FEATURE_KEYS)
        assert features["global_mean_abs"] >= 0.0
        assert features["temporal_std"] == 0.0

    def test_analyze_predictions_matches_separate_post_processing(self):
        preds = np.random.RandomState(7).rand(6, 30).astype(np.float32)

        raw_features, fmri_summary, neural_signals = analyze_predictions(
            preds,
            text_input_mode="direct",
        )

        assert raw_features == extract_features(preds)
        assert fmri_summary == summarize_fmri_output(preds, text_input_mode="direct")
        assert neural_signals == derive_persuasion_signals(raw_features)
