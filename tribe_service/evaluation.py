"""Signed cortical evidence and one score/refine objective, with an offline readout.

Default weights are research hypotheses. Independent preference pairs can fit
this small readout; its 0–100 utility is never a recipient success probability.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_VERSION = "signed_cortical_patterns_v1"
OBJECTIVE_VERSION = "context_cortical_utility_v1"
FEATURE_NAMES = ("default_contrast", "limbic_contrast", "control_contrast", "attention_contrast",
                 "opening", "closing", "continuity", "temporal_variation")
# Coarse cortical networks do not identify reward/mentalizing ROIs. The regional
# directions and structural preferences below are hypotheses to test externally.
HYPOTHESIS_WEIGHTS = np.array([.30, .20, .05, .05, .15, .15, .10, 0.0])
ATLAS_DIR = Path(__file__).parent / "assets"
NEURAL_WEIGHT = .60
READOUT_PATH = os.getenv("TRIBE_READOUT_PATH", "").strip()
HYPOTHESIS_OPERATIONS = {
    "default_contrast": "Connect the stated recipient need to the existing proposal; test a clearer recipient-facing frame without changing the claim.",
    "limbic_contrast": "Make the already-supported value concrete in the wording; test a vivid value frame without adding a benefit, reward or promise.",
    "opening": "Move the existing recipient-facing reason into the opening; preserve every supported point.",
    "closing": "Place the existing proposal in one clear closing request; add no new offer.",
    "continuity": "Connect the existing claim, support and request with smoother transitions; add no argument or fact.",
}


@lru_cache(maxsize=1)
def load_atlas() -> tuple[np.ndarray, dict]:
    provenance = json.loads((ATLAS_DIR / "cortical_atlas.json").read_text())
    path = ATLAS_DIR / "schaefer100_yeo7_fsaverage5.npy"
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["asset_sha256"]:
        raise ValueError("atlas_hash_mismatch")
    labels = np.load(path, allow_pickle=False)
    if (labels.shape != (20484,) or labels.dtype != np.uint8
            or not set(np.unique(labels)).issubset(set(range(8)))
            or provenance["vertex_order"] != "left_then_right_fsaverage5"):
        raise ValueError("atlas_mapping_incompatible")
    labels.flags.writeable = False
    return labels, provenance


def compatibility_signature(runtime: dict) -> dict:
    try:
        _, atlas = load_atlas()
        atlas_hash = atlas["asset_sha256"]
    except (OSError, ValueError, KeyError):
        atlas_hash = "unavailable"
    return {"model_id": runtime.get("model_id", "facebook/tribev2"),
            "text_model": runtime.get("text_model", runtime.get("text_feature_model")),
            "input_mode": runtime.get("text_input_mode", runtime.get("temporal_trace_basis", "unknown")),
            "model_device": str(runtime.get("device", "unknown")),
            "text_device": str(runtime.get("text_device", "unknown")),
            "text_batch_size": str(runtime.get("text_batch_size", "unknown")),
            "cortical_mesh": "fsaverage5", "vertex_order": "left_then_right_fsaverage5",
            "atlas_sha256": atlas_hash, "feature_version": FEATURE_VERSION}


def regional_evidence(matrix: np.ndarray, runtime: dict, *, prediction_finite: bool = True) -> dict:
    signature = compatibility_signature(runtime)
    result = {"feature_version": FEATURE_VERSION, "available": False, "regions": [], "features": {},
              "quality_weight": 0.0, "compatibility": signature, "limitations": [],
              "basis": "predicted_average_subject_cortical_networks",
              "interpretation": "Signed model responses; cortical-network directions are research hypotheses, not measured reward, attention or recipient persuasion."}
    if not prediction_finite:
        result["limitations"].append("nonfinite_prediction")
        return result
    if matrix.ndim != 2 or matrix.shape[1] != 20484:
        result["limitations"].append("incompatible_vertex_count")
        return result
    if runtime.get("model_id", "facebook/tribev2") != "facebook/tribev2":
        result["limitations"].append("unverified_model_vertex_order")
        return result
    try:
        labels, atlas = load_atlas()
    except (OSError, ValueError, KeyError):
        result["limitations"].append("atlas_unavailable_or_incompatible")
        return result
    result["atlas"] = {key: atlas[key] for key in ("atlas_id", "asset_sha256", "vertex_order", "source_commit")}
    if not np.isfinite(matrix).all():
        result["limitations"].append("nonfinite_prediction")
        return result
    cortex = matrix[:, labels != 0]
    reference = np.median(cortex, axis=1)
    centered_magnitude = np.abs(cortex - reference[:, None])
    scale = max(float(np.percentile(centered_magnitude, 75)), float(centered_magnitude.mean()))
    denominator = max(scale, 1e-7)
    network_traces = {}
    for hemisphere, start in (("left", 0), ("right", 10242)):
        hemi_labels = labels[start:start + 10242]
        for network_id, name in enumerate(atlas["networks"][1:], 1):
            values = matrix[:, start:start + 10242][:, hemi_labels == network_id]
            trace = np.median(values, axis=1)
            contrast = np.tanh((trace - reference) / denominator)
            network_traces.setdefault(name, []).append(contrast)
            bins = np.array_split(np.arange(len(trace)), min(64, len(trace)))
            result["regions"].append({"hemisphere": hemisphere, "network": name,
                                      "vertex_count": int(values.shape[1]), "signed_mean": round(float(values.mean()), 6),
                                      "signed_median": round(float(np.median(values)), 6),
                                      "temporal_trace": [round(float(trace[indices].mean()), 6) for indices in bins],
                                      "trace_bin_ranges": [[int(indices[0]), int(indices[-1]) + 1] for indices in bins],
                                      "relative_contrast": round(float(contrast.mean()), 6)})
    traces = {key: np.mean(value, axis=0) for key, value in network_traces.items()}
    focus = .6 * traces["default"] + .4 * traces["limbic"]
    quartile = max(1, len(focus) // 4)
    variation = float(np.abs(np.diff(focus)).mean()) if len(focus) > 1 else 0.0
    features = {"default_contrast": float(traces["default"].mean()),
                "limbic_contrast": float(traces["limbic"].mean()),
                "control_contrast": float(traces["control"].mean()),
                "attention_contrast": float((traces["dorsal_attention"].mean() + traces["salience_ventral_attention"].mean()) / 2),
                "opening": float(focus[:quartile].mean()), "closing": float(focus[-quartile:].mean()),
                "continuity": -variation, "temporal_variation": variation}
    quality = min(1.0, len(focus) / 3)
    if scale <= 1e-7:
        quality = 0.0
        result["limitations"].append("near_zero_prediction")
    if runtime.get("mode") == "mock":
        quality = 0.0
        result["limitations"].append("mock_prediction")
    result.update(available=True, features={key: round(value, 6) for key, value in features.items()},
                  quality_weight=round(quality, 6), signed_global_mean=round(float(cortex.mean()), 6),
                  global_reference_trace=np.round(reference, 6).tolist(), robust_scale=round(scale, 6))
    return result


def _vector(features: dict) -> np.ndarray:
    if not isinstance(features, dict) or set(features) != set(FEATURE_NAMES):
        raise ValueError("Feature schema mismatch")
    vector = np.array([features[key] for key in FEATURE_NAMES], dtype=float)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all() or np.max(np.abs(vector)) > 2:
        raise ValueError("Features must be finite bounded cortical patterns")
    return vector


def cortical_diagnostic_score(feature: str, evidence: dict | None) -> float:
    """Display a known feature domain; this never changes the frozen readout.

    Continuity is in [-2, 0], unlike the signed contrasts in [-1, 1]. Missing
    or numerically unusable evidence remains neutral, even if continuity is 0.
    """
    evidence = evidence or {}
    value = evidence.get("features", {}).get(feature)
    if (not evidence.get("available") or not evidence.get("quality_weight", 0)
            or not isinstance(value, (int, float)) or not math.isfinite(value)):
        return 50.0
    score = 50 * (value + 2) if feature == "continuity" else 50 + 40 * value
    return max(0.0, min(100.0, score))


def load_readout(path: Path, signature: dict) -> dict:
    if path.stat().st_size > 100_000:
        raise ValueError("Readout artifact too large")
    artifact = json.loads(path.read_text())
    if not isinstance(artifact, dict):
        raise ValueError("Readout artifact must be a JSON object")
    weights = np.asarray(artifact.get("weights"), dtype=float)
    if (artifact.get("artifact_version") != 1 or artifact.get("status") != "trained"
            or artifact.get("feature_version") != FEATURE_VERSION
            or artifact.get("feature_names") != list(FEATURE_NAMES)
            or artifact.get("compatibility") != signature
            or weights.shape != (len(FEATURE_NAMES),) or not np.isfinite(weights).all() or np.max(np.abs(weights)) > 100
            or artifact.get("label_sources") not in [["human_preference"], ["observed_outcome"], ["human_preference", "observed_outcome"]]
            or len(artifact.get("train_groups", [])) < 8 or len(artifact.get("holdout_groups", [])) < 2
            or len(set(artifact["train_groups"])) != len(artifact["train_groups"])
            or len(set(artifact["holdout_groups"])) != len(artifact["holdout_groups"])
            or any(not isinstance(group, str) or not group.strip() for group in artifact["train_groups"] + artifact["holdout_groups"])
            or not isinstance(artifact.get("dataset_sha256"), str) or len(artifact["dataset_sha256"]) != 64
            or set(artifact["train_groups"]) & set(artifact["holdout_groups"])):
        raise ValueError("Incompatible or malformed readout artifact")
    metrics = artifact.get("evaluation", {})
    if not isinstance(metrics, dict):
        raise ValueError("Readout evaluation must be a JSON object")
    numeric = [metrics.get(key) for key in ("pairwise_accuracy", "prior_pairwise_accuracy", "pairwise_log_loss", "prior_pairwise_log_loss")]
    if (any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 for value in numeric)
            or numeric[0] > 1 or numeric[1] > 1 or numeric[0] < numeric[1] or numeric[2] >= numeric[3]):
        raise ValueError("Invalid readout evaluation")
    return artifact


def shared_objective(evidence: dict | None, context_score: float | None = None,
                     *, readout_path: str | Path | None = None) -> dict:
    evidence = evidence or {}
    quality = float(evidence.get("quality_weight", 0)) if evidence.get("available") else 0.0
    weights = HYPOTHESIS_WEIGHTS
    readout = {"status": "untrained_research_hypothesis", "label_sources": [], "evaluation": None}
    path = readout_path if readout_path is not None else READOUT_PATH
    if path:
        try:
            artifact = load_readout(Path(path), evidence.get("compatibility", {}))
            weights = np.asarray(artifact["weights"], dtype=float)
            readout = {key: artifact[key] for key in ("status", "label_sources", "evaluation", "dataset_sha256")}
        except (OSError, ValueError, TypeError, KeyError):
            readout["artifact_rejected"] = True
    vector = _vector(evidence["features"]) if quality > 0 else np.zeros(len(FEATURE_NAMES))
    components = dict(zip(FEATURE_NAMES, np.round(vector * weights * quality, 6).tolist()))
    neural = 50 + 40 * math.tanh(float(sum(components.values())))
    if context_score is not None and not math.isfinite(float(context_score)):
        raise ValueError("Context score must be finite")
    context = max(0.0, min(100.0, float(context_score))) if context_score is not None else None
    context_weight = 1 - NEURAL_WEIGHT * quality if context is not None else 0.0
    final = neural if context is None else (1 - context_weight) * neural + context_weight * context
    return {"version": OBJECTIVE_VERSION, "final_score": round(final, 6), "neural_score": round(neural, 6),
            "context_score": context, "context_weight": round(context_weight, 6),
            "context_contribution": round(context_weight * (context - neural), 6) if context is not None else 0.0,
            "neural_components": components, "prediction_quality_weight": quality,
            "feature_weights": dict(zip(FEATURE_NAMES, np.round(weights, 12).tolist())),
            "evidence_available": bool(evidence.get("available") and quality > 0),
            "readout": readout, "compatibility": evidence.get("compatibility"),
            "atlas": evidence.get("atlas"), "limitations": evidence.get("limitations", ["regional_evidence_missing"]),
            "basis": "Comparative utility under a frozen policy; not human-success probability."}


def compare_objectives(candidate: dict, baseline: dict) -> dict:
    compatible = (candidate.get("evidence_available") and baseline.get("evidence_available")
                  and candidate.get("compatibility") is not None
                  and candidate.get("compatibility") == baseline.get("compatibility")
                  and candidate.get("version") == baseline.get("version")
                  and candidate.get("readout") == baseline.get("readout"))
    return {"available": bool(compatible), "reason": "same_runtime_atlas_feature_policy" if compatible else "incompatible_evidence",
            "final_delta": round(candidate["final_score"] - baseline["final_score"], 6) if compatible else None,
            "neural_delta": round(candidate["neural_score"] - baseline["neural_score"], 6) if compatible else None,
            "component_deltas": {key: round(candidate["neural_components"][key] - baseline["neural_components"][key], 6)
                                 for key in FEATURE_NAMES} if compatible else {}}


def feature_opportunities(evidence: dict | None) -> list[dict]:
    """Rank interventions using the same signed weights/directions as the scorer."""
    evidence = evidence or {}
    objective = shared_objective(evidence)
    features, weights = evidence.get("features", {}), objective["feature_weights"]
    opportunities = []
    for feature, operation in HYPOTHESIS_OPERATIONS.items():
        weight = weights[feature]
        lo, hi = (-2., 0.) if feature == "continuity" else (-1., 1.)
        target = hi if weight >= 0 else lo
        opportunities.append({"target_feature": feature, "baseline_value": features.get(feature),
                              "operation": operation if weight >= 0 else "Test the opposite placement/emphasis while preserving clarity and all facts: " + operation,
                              "expected_direction": "increase" if weight >= 0 else "decrease", "readout_weight": weight,
                              "objective_opportunity": round(abs(weight) * abs(target - features.get(feature, 0)), 6),
                              "evidence_basis": objective["readout"]["status"]})
    return sorted(opportunities, key=lambda item: item["objective_opportunity"], reverse=True)


def fit_readout(rows: list[dict], signature: dict, *, allow_synthetic: bool = False, regularization: float = 1.0) -> dict:
    """Fit regularized pairwise logistic weights with a stable group holdout.

    Each row is an independently labelled preferred/other pair. All variants
    of one recipient/campaign belong to a single group supplied by the owner.
    """
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("Regularization must be positive")
    permitted = {"human_preference", "observed_outcome"} | ({"synthetic_test"} if allow_synthetic else set())
    if any(row.get("label_source") not in permitted for row in rows):
        raise ValueError("Labels must be independent human preferences or observed outcomes")
    groups = sorted({row.get("group_id") for row in rows}, key=lambda value: hashlib.sha256(str(value).encode()).hexdigest())
    if any(not isinstance(value, str) or not value.strip() for value in groups):
        raise ValueError("Every pair requires a stable group_id")
    artifact = {"artifact_version": 1, "status": "untrained", "feature_version": FEATURE_VERSION,
                "feature_names": list(FEATURE_NAMES), "compatibility": signature,
                "label_sources": sorted({row["label_source"] for row in rows}),
                "dataset_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                "regularization": regularization, "weights": HYPOTHESIS_WEIGHTS.tolist(), "evaluation": None,
                "train_groups": [], "holdout_groups": [], "pair_count": len(rows)}
    differences = [_vector(row["preferred"]) - _vector(row["other"]) for row in rows]
    if len(groups) < 10:
        artifact["reason"] = "at_least_eight_training_and_two_holdout_groups_required"
        return artifact
    holdout = set(groups[:max(2, len(groups) // 5)])
    train = np.array([delta for row, delta in zip(rows, differences) if row["group_id"] not in holdout])
    test = np.array([delta for row, delta in zip(rows, differences) if row["group_id"] in holdout])
    weights = np.zeros(len(FEATURE_NAMES))
    for _ in range(80):
        probabilities = 1 / (1 + np.exp(-np.clip(train @ weights, -30, 30)))
        gradient = train.T @ (probabilities - 1) + regularization * weights
        hessian = train.T @ (train * (probabilities * (1 - probabilities))[:, None]) + regularization * np.eye(len(weights))
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    accuracy = float(np.mean(test @ weights > 0))
    prior_accuracy = float(np.mean(test @ HYPOTHESIS_WEIGHTS > 0))
    loss = float(np.logaddexp(0, -(test @ weights)).mean())
    prior_loss = float(np.logaddexp(0, -(test @ HYPOTHESIS_WEIGHTS)).mean())
    status = "synthetic_test_only" if "synthetic_test" in artifact["label_sources"] else "trained"
    if accuracy < prior_accuracy or loss >= prior_loss:
        status = "untrained"
        artifact["reason"] = "fitted_readout_not_better_on_group_holdout"
    artifact.update(status=status,
                    weights=np.round(weights, 12).tolist(), train_groups=sorted(set(groups) - holdout), holdout_groups=sorted(holdout),
                    evaluation={"pairwise_accuracy": accuracy, "prior_pairwise_accuracy": prior_accuracy,
                                "pairwise_log_loss": loss, "prior_pairwise_log_loss": prior_loss, "holdout_pairs": len(test),
                                "basis": "grouped independent pair preference; no probability calibration"})
    return artifact
