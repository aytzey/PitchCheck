"""Contracts across score/refine; no LLM or model network calls."""
import numpy as np
import pytest

from tribe_service import llm_layer, engine, evaluation


def empirical(direction=1):
    labels, _ = evaluation.load_atlas()
    matrix = np.full((4, 20484), -.25, dtype=np.float32)
    matrix[:, labels == 7] = .8
    matrix[:, labels == 5] = .5
    return evaluation.regional_evidence(matrix * direction, {"model_id": "facebook/tribev2", "text_model": "meta-llama/Llama-3.2-3B", "mode": "model"})


def test_score_and_refine_share_objective_and_signed_selection(monkeypatch):
    message = "Our product covers your three stated requirements. Can we review the provided comparison together?"
    texts = [message, "Can we review the provided comparison together? Our product covers your three stated requirements.",
             "Your three stated requirements are covered by our product. Can we review the provided comparison together?",
             "Our product addresses your three stated requirements. Can we review the provided comparison together?"]
    rows = [{"id": name, "message": text, "empirical_evidence": empirical(direction), "model_id": "facebook/tribev2",
             "mode": "model", "neural_score": 99 if direction < 0 else 1, "quality_weight": 1,
             "voxel_count": 20484, "segments": 4, "temporal_trace": [.5, .5, .5, .5]}
            for name, text, direction in zip(("original", "c1", "c2", "c3"), texts, (-1, 1, -1, -1))]
    reviews = [{"id": row["id"], "supported": True, "intent_preserved": True, "recipient_respected": True,
                "voice_preserved": True, "issues": [], "context_fit": {key: 75 for key in llm_layer.CONTEXT_FIT_KEYS}}
               for row in rows]
    monkeypatch.setattr(llm_layer, "_jev_refinement_reviews", lambda *args: (reviews, {"choice": "c2"}, {"served_model": "offline"}))
    selected = llm_layer.select_tribe_refinement(message, "A buyer comparing the requirements", "email", [],
                                               {"model": "offline", "decision_strategy": {"creative_brief": {}}}, rows)
    assert selected["tribe_guidance"]["selected_id"] == "c1"
    assert selected["tribe_guidance"]["selection_policy"]["trace_preference_applied"]
    for row in selected["tribe_guidance"]["evaluations"]:
        evidence = {"empirical_evidence": row["empirical_evidence"], "warnings": []}
        report = llm_layer._calibrate_result({"persuasion_score": 100,
                                              "context_fit": {key: {"score": 75} for key in llm_layer.CONTEXT_FIT_KEYS}},
                                             neural_signals={}, persuasion_evidence=evidence, llm_used=True)
        assert report["robustness"]["empirical_objective"] == row["empirical_objective"]
        assert report["robustness"]["final_score"] == pytest.approx(row["selection_score"], abs=.051)
    assert selected["tribe_guidance"]["evaluations"][1]["comparison"]["neural_delta"] > 0


def test_interventions_change_with_signed_baseline_and_keep_scope():
    first = llm_layer._controlled_interventions({"empirical_evidence": empirical(1)})
    second = llm_layer._controlled_interventions({"empirical_evidence": empirical(-1)})
    assert first[0]["target_feature"] != second[0]["target_feature"]
    assert [row["id"] for row in first] == ["c1", "c2", "c3"]
    assert first[2]["target_feature"] is None
    assert all("product_and_numeric_scope" in row["held_constant"] for row in first)


def test_extreme_temporal_alternation_keeps_all_public_scores_bounded():
    labels, _ = evaluation.load_atlas()
    matrix = np.zeros((4, 20484), dtype=np.float32)
    matrix[:, (labels == 5) | (labels == 7)] = np.array([1, -1, 1, -1])[:, None]
    evidence = evaluation.regional_evidence(matrix, {"mode": "model"})
    report = llm_layer._generate_neural_report("Kaynak metindeki mevcut teklifi birlikte değerlendirelim mi?", "Bir alıcı", "email", {},
                                              {"empirical_evidence": evidence})
    axes = llm_layer.neuro_axes_from_analysis({}, {"empirical_evidence": evidence})
    assert all(0 <= row["score"] <= 100 for row in report["breakdown"])
    assert all(0 <= row["score"] <= 100 for row in axes.values())
    assert all("imzalı" not in row["label"] for row in report["breakdown"])


def test_report_and_controlled_interventions_follow_fitted_direction(monkeypatch):
    signed = empirical(1)
    original_objective = evaluation.shared_objective
    def negative_readout(evidence):
        objective = original_objective(evidence)
        objective["feature_weights"] = {key: -1.0 if key == "default_contrast" else 0.0 for key in evaluation.FEATURE_NAMES}
        objective["readout"]["status"] = "trained"
        return objective
    monkeypatch.setattr(evaluation, "shared_objective", negative_readout)
    interventions = llm_layer._controlled_interventions({"empirical_evidence": signed})
    axes = llm_layer.neuro_axes_from_analysis({}, {"empirical_evidence": signed})
    synthesis = llm_layer.build_tribe_synthesis("A supported offer for this buyer", axes, {"empirical_evidence": signed})
    assert interventions[0]["target_feature"] == synthesis["items"][0]["key"] == "default_contrast"
    assert interventions[0]["expected_direction"] == synthesis["items"][0]["expected_direction"] == "decrease"
    assert synthesis["items"][0]["kind"] == "model_pattern_hypothesis"


@pytest.mark.parametrize("summarizer", [engine.analyze_predictions, engine.summarize_fmri_output])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_partial_nonfinite_before_native_sanitizer_has_no_evidence(summarizer, value):
    matrix = np.ones((3, 20484), dtype=np.float32)
    matrix[1, 10243] = value
    output = summarizer(matrix)
    summary = output[1] if isinstance(output, tuple) else output
    assert not summary["empirical_evidence"]["available"]
    assert "nonfinite_prediction" in summary["empirical_evidence"]["limitations"]
