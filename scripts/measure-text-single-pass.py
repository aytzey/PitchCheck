"""Compare cold-feature-cache predictions in the GPU image with cached weights.

From /app, run `python - --texts /audit/texts.json --out /audit/results.json < script`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def compare(legacy, single_pass):
    assert legacy.shape == single_pass.shape, (legacy.shape, single_pass.shape)
    assert np.isfinite(legacy).all() and np.isfinite(single_pass).all()
    reference = np.asarray(legacy, dtype=np.float64).ravel()
    candidate = np.asarray(single_pass, dtype=np.float64).ravel()
    delta = np.linalg.norm(candidate - reference)
    norm = np.linalg.norm(reference)
    centered_reference = reference - reference.mean()
    centered_candidate = candidate - candidate.mean()
    scale = np.linalg.norm(centered_reference) * np.linalg.norm(centered_candidate)
    return {
        "relative_l2": float(delta / norm) if norm else (None if delta else 0.0),
        "pearson": float(np.dot(centered_reference, centered_candidate) / scale) if scale else None,
        "allclose": bool(np.allclose(single_pass, legacy, rtol=1e-4, atol=1e-5)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=float, default=20)
    parser.add_argument("--max-legacy-words", type=int, default=450)
    args = parser.parse_args()
    if not 0 <= args.pause < float("inf") or args.max_legacy_words < 0:
        parser.error("--pause and --max-legacy-words must be finite and non-negative")
    texts = json.loads(args.texts.read_text(encoding="utf-8"))

    os.environ["HF_HUB_OFFLINE"] = "1"
    mounted_hf_cache = Path(os.getenv("TRIBE_CACHE_DIR", "/models")) / "huggingface"
    if (mounted_hf_cache / "hub").is_dir():
        os.environ.setdefault("HF_HOME", str(mounted_hf_cache))
    from tribe_service import engine

    assert torch.cuda.is_available(), "A CUDA GPU is required"
    engine.TRIBE_ALLOW_MOCK = False
    engine.TRIBE_UNLOAD_TEXT_MODEL_AFTER_SCORE = False

    with TemporaryDirectory(prefix="pitchcheck-text-parity-") as cache_dir:
        # TRIBE's feature cache uses this directory. HF weights still use their mounted cache.
        engine.TRIBE_CACHE_DIR = Path(cache_dir)
        model = engine.get_model()
        feature = model.data.text_feature
        encoder = feature.model
        cache = feature.infra.cache_dict
        calls = 0

        def count_forward(_module, _args):
            nonlocal calls
            calls += 1

        def run(events, *, single_pass):
            nonlocal calls
            engine.TRIBE_TEXT_SINGLE_PASS = single_pass
            cache.clear()
            # Reset exca's reader offsets and memmaps after removing feature files.
            if cache.folder is not None:
                cache.__init__(cache.folder, keep_in_ram=cache._keep_in_ram,
                               cache_type=cache.cache_type, permissions=cache.permissions)
            assert not cache
            calls = 0
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            predictions, _ = model.predict(events, verbose=False)
            torch.cuda.synchronize()
            wall_seconds = time.perf_counter() - start
            assert calls > 0, "Prediction did not run the text encoder"
            metrics = {"wall_seconds": wall_seconds, "forward_calls": calls,
                       "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
            return np.asarray(predictions, dtype=np.float32), metrics

        def cached_features(events):
            words = feature._event_types_helper.extract(events)
            keys = [feature.infra.item_uid(word) for word in words]
            if keys and all(key in cache for key in keys):
                return np.stack([cache[key] for key in keys])
            return None

        rows = []
        with encoder.register_forward_pre_hook(count_forward):
            for item in texts:
                text = item["text"]
                events = engine.build_direct_text_events(text)
                row = {"id": item["id"], "word_count": engine.count_words(text),
                       "token_count": len(feature.tokenizer.encode(text, add_special_tokens=False)),
                       "legacy": None}
                if row["word_count"] <= args.max_legacy_words:
                    legacy, row["legacy"] = run(events.copy(), single_pass=False)
                    legacy_features = cached_features(events)
                    time.sleep(args.pause)
                single_pass, row["single_pass"] = run(events.copy(), single_pass=True)
                if row["legacy"] is not None:
                    row["predictions"] = compare(legacy, single_pass)
                    single_pass_features = cached_features(events)
                    if legacy_features is not None and single_pass_features is not None:
                        row["text_features"] = compare(legacy_features, single_pass_features)
                    del legacy, legacy_features, single_pass_features
                rows.append(row)
                pending = args.out.with_name(args.out.name + ".tmp")
                pending.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                pending.replace(args.out)
                print(json.dumps(row, allow_nan=False), flush=True)
                time.sleep(args.pause)


if __name__ == "__main__":
    main()
