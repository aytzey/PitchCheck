"""Offline behavior checks; synthetic predictions and labels are not validation data."""
import json

import numpy as np
import pytest

from tribe_service import evaluation


def test_atlas_vertex_order_and_real_hemisphere_networks():
    labels, provenance = evaluation.load_atlas()
    assert labels.shape == (20484,)
    assert labels.dtype == np.uint8
    assert set(np.unique(labels[:10242])) == set(range(8))
    assert set(np.unique(labels[10242:])) == set(range(8))
    assert not np.array_equal(labels[:10242], labels[10242:])
    assert provenance["vertex_order"] == "left_then_right_fsaverage5"
    assert len(provenance["asset_sha256"]) == 64


def pattern():
    labels, _ = evaluation.load_atlas()
    values = np.full((5, 20484), -0.25, dtype=np.float32)
    values[:, labels == 7] = np.array([0.3, 0.6, 0.8, 0.7, 0.9])[:, None]
    values[:, labels == 5] = 0.6
    return values


def test_opposite_signed_patterns_do_not_collapse_to_absolute_summary():
    positive = evaluation.regional_evidence(pattern(), {"model_id": "facebook/tribev2"})
    negative = evaluation.regional_evidence(-pattern(), {"model_id": "facebook/tribev2"})
    assert positive["features"]["default_contrast"] > 0 > negative["features"]["default_contrast"]
    assert evaluation.shared_objective(positive, 75)["final_score"] > evaluation.shared_objective(negative, 75)["final_score"]
    scaled = evaluation.regional_evidence(pattern() * 20, {"model_id": "facebook/tribev2"})
    assert scaled["features"] == pytest.approx(positive["features"], abs=1e-5)
    shifted = evaluation.regional_evidence(pattern() + 4, {"model_id": "facebook/tribev2"})
    assert shifted["features"] == pytest.approx(positive["features"], abs=1e-5)
    assert all(row["hemisphere"] in {"left", "right"} for row in positive["regions"])
    assert "striatum" not in json.dumps(positive).lower()


def test_missing_mapping_is_explicit_and_does_not_invent_regions():
    evidence = evaluation.regional_evidence(np.ones((4, 20)), {})
    assert evidence["available"] is False
    assert evidence["regions"] == []
    assert "incompatible_vertex_count" in evidence["limitations"]
    assert evaluation.shared_objective(evidence, 80)["neural_score"] == 50


def test_a_single_small_network_keeps_signed_localized_evidence():
    labels, _ = evaluation.load_atlas()
    matrix = np.zeros((3, 20484), dtype=np.float32)
    matrix[:, labels == 5] = .4
    positive = evaluation.regional_evidence(matrix, {})
    negative = evaluation.regional_evidence(-matrix, {})
    assert positive["quality_weight"] == 1
    assert positive["features"]["limbic_contrast"] > .9
    assert negative["features"]["limbic_contrast"] < -.9


def test_absent_evidence_is_not_an_observed_neural_comparison():
    missing = evaluation.shared_objective(evaluation.regional_evidence(np.ones((3, 20)), {}), 75)
    assert evaluation.compare_objectives(missing, missing)["available"] is False


def preference_rows():
    rows = []
    for group in range(20):
        for variant in range(2):
            other = {key: 0.0 for key in evaluation.FEATURE_NAMES}
            preferred = {**other, "default_contrast": 0.5 + group / 100, "closing": 0.2}
            rows.append({"group_id": f"recipient-{group}", "label_source": "synthetic_test",
                         "preferred": preferred, "other": other})
    return rows


def test_grouped_fitting_learns_without_variant_leakage():
    artifact = evaluation.fit_readout(preference_rows(), evaluation.compatibility_signature({}), allow_synthetic=True)
    assert not set(artifact["train_groups"]) & set(artifact["holdout_groups"])
    assert artifact["evaluation"]["pairwise_accuracy"] == 1
    assert artifact["weights"][0] > 0
    assert artifact["status"] == "synthetic_test_only"
    with pytest.raises(ValueError, match="independent"):
        evaluation.fit_readout(preference_rows(), evaluation.compatibility_signature({}))


def test_artifact_rejects_nonfinite_shape_and_runtime_mismatch(tmp_path):
    artifact = evaluation.fit_readout([{**row, "label_source": "human_preference"} for row in preference_rows()],
                                     evaluation.compatibility_signature({}))
    path = tmp_path / "readout.json"
    path.write_text(json.dumps(artifact))
    assert evaluation.load_readout(path, artifact["compatibility"])["status"] == "trained"
    for change in [{"weights": [0]}, {"weights": [float("nan")] * len(evaluation.FEATURE_NAMES)},
                   {"feature_version": "wrong"}, {"compatibility": {"text_model": "wrong"}}]:
        path.write_text(json.dumps({**artifact, **change}))
        with pytest.raises(ValueError):
            evaluation.load_readout(path, artifact["compatibility"])
    assert evaluation.fit_readout([{**row, "label_source": "human_preference"} for row in preference_rows()[:2]],
                                 evaluation.compatibility_signature({}))["status"] == "untrained"


@pytest.mark.parametrize("malformed", [None, [], "wrong", 10, {"weights": None}])
def test_malformed_top_level_artifact_falls_back_truthfully(tmp_path, malformed):
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps(malformed))
    result = evaluation.shared_objective(evaluation.regional_evidence(pattern(), {}), 75, readout_path=path)
    assert result["readout"]["status"] == "untrained_research_hypothesis"
    assert result["readout"]["artifact_rejected"] is True


@pytest.mark.parametrize("malformed", [None, [], "invalid", 1])
def test_malformed_nested_evaluation_falls_back_truthfully(tmp_path, malformed):
    evidence = evaluation.regional_evidence(pattern(), {})
    artifact = evaluation.fit_readout([{**row, "label_source": "human_preference"} for row in preference_rows()],
                                     evidence["compatibility"])
    artifact["evaluation"] = malformed
    path = tmp_path / "malformed-evaluation.json"
    path.write_text(json.dumps(artifact))
    result = evaluation.shared_objective(evidence, 75, readout_path=path)
    assert result["readout"]["status"] == "untrained_research_hypothesis"
    assert result["readout"]["artifact_rejected"] is True
