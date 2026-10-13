"""Offline regressions for diagnostic scaling and coherent refinement evidence."""
import json
import math

import numpy as np
import pytest

from tribe_service import evaluation, llm_layer, research_synthesis
from tribe_service.tests.test_shared_objective import empirical


def continuity_evidence(oscillating=False):
    labels, _ = evaluation.load_atlas()
    matrix = np.zeros((4, 20484), dtype=np.float32)
    values = np.array([1, -1, 1, -1]) if oscillating else np.ones(4)
    matrix[:, (labels == 5) | (labels == 7)] = values[:, None]
    return evaluation.regional_evidence(matrix, {"mode": "model"})


def test_continuity_display_is_high_for_stable_low_for_oscillating():
    scores = []
    for signed in (continuity_evidence(), continuity_evidence(True)):
        evidence = {"empirical_evidence": signed}
        report = llm_layer._generate_neural_report("A supported proposal with the same stated facts.", "A buyer", "email", {}, evidence)
        clarity = next(row for row in report["breakdown"] if row["key"] == "clarity")
        axis = llm_layer.neuro_axes_from_analysis({}, evidence)["processing_fluency"]
        assert clarity["score"] == round(axis["score"])
        assert "continuity" in clarity["label"].lower()
        assert "recipient" in axis["caveat"]
        scores.append(clarity["score"])
    assert scores[0] >= 90
    assert 0 <= scores[1] < 40


@pytest.mark.parametrize("signed", [{"available": False, "quality_weight": 0, "features": {}},
                                   {"available": True, "quality_weight": 0, "features": {"continuity": 0}}])
def test_unavailable_continuity_is_neutral(signed):
    evidence = {"empirical_evidence": signed}
    report = llm_layer._generate_neural_report("A supported proposal with the same stated facts.", "A buyer", "email", {}, evidence)
    assert next(row for row in report["breakdown"] if row["key"] == "clarity")["score"] == 50
    assert llm_layer.neuro_axes_from_analysis({}, evidence)["processing_fluency"]["score"] == 50


def test_actual_zero_predictions_and_missing_regional_metadata_do_not_activate_absolute_guidance():
    zero = evaluation.regional_evidence(np.zeros((4, 20484), dtype=np.float32), {"mode": "model"})
    evidence = {"empirical_evidence": zero}
    assert llm_layer.neuro_axes_from_analysis({}, evidence)["processing_fluency"]["score"] == 50
    interventions = llm_layer._controlled_interventions({"empirical_evidence": zero})
    assert all(row["target_feature"] is None for row in interventions)
    assert all(row["evidence_basis"] == "unavailable" for row in interventions[:2])
    message = "An original request supported by the stated facts."
    summary = {"temporal_trace": [.01, 100, .01], "segments": 3, "voxel_count": 20484}
    augmented = llm_layer._augment_persuasion_evidence(message, "A buyer", "email", {}, summary)
    prompt = llm_layer._build_user_prompt(message, "A buyer", "email", {}, fmri_summary=summary, persuasion_evidence=augmented)
    assert "100.000" not in prompt
    assert "Prime rewrite target" not in prompt
    assert "Regional evidence is unavailable" in llm_layer._generate_neural_report(
        message, "A buyer", "email", {}, augmented, summary)["narrative"]
    assert "ordinary context-based commentary" in prompt


@pytest.mark.parametrize("jev", [False, True])
@pytest.mark.parametrize("candidate_context,original_eligible,expected", [(72, True, "original"), (77, True, "c1"), (72, False, "c1")])
def test_refine_context_floor_cannot_be_bought_with_neural_utility(monkeypatch, jev, candidate_context, original_eligible, expected):
    message = "Our product covers your stated requirements. Can we review the provided comparison together?"
    texts = [message, "Can we review the provided comparison together? Our product covers your stated requirements.",
             "Your stated requirements are covered by our product. Can we review the provided comparison together?",
             "Our product addresses your stated requirements. Can we review the provided comparison together?"]
    rows, reviews = [], []
    for name, text in zip(("original", "c1", "c2", "c3"), texts):
        signed = empirical()
        signed["features"] = {key: 0.0 for key in evaluation.FEATURE_NAMES}
        if name == "c1":
            signed["features"]["default_contrast"] = math.atanh(.15) / .3  # frozen readout neural utility 56
        rows.append({"id": name, "message": text, "empirical_evidence": signed, "model_id": "facebook/tribev2",
                     "mode": "model", "neural_score": evaluation.shared_objective(signed)["neural_score"], "quality_weight": 1,
                     "voxel_count": 20484, "segments": 4, "temporal_trace": [.5] * 4})
        context = (80 if original_eligible else 95) if name == "original" else candidate_context if name == "c1" else 70
        reviews.append({"id": name, "supported": original_eligible if name == "original" else True,
                        "intent_preserved": True, "recipient_respected": True, "voice_preserved": True, "issues": [],
                        "context_fit": {key: context for key in llm_layer.CONTEXT_FIT_KEYS}})
    monkeypatch.setattr(llm_layer, "_jev_refinement_reviews", lambda *args: (reviews, "offline", {"choice": "c1"}))
    monkeypatch.setattr(llm_layer, "_post_refine_chat", lambda *args, **kwargs: json.dumps({"evaluations": reviews}))
    result = {"model": "offline", **({"decision_strategy": {"creative_brief": {}}} if jev else {})}
    selected = llm_layer.select_tribe_refinement(message, "A buyer reviewing the comparison", "email", [], result, rows)
    guidance = selected["tribe_guidance"]
    assert guidance["selected_id"] == expected
    if candidate_context == 72 and original_eligible:
        assert guidance["evaluations"][1]["selection_score"] > guidance["evaluations"][0]["selection_score"]
        assert guidance["evaluations"][1]["eligible"] is False
        assert guidance["evaluations"][1]["context_rejection"]["reason"] == "context_below_original_tolerance"
    else:
        assert guidance["evaluations"][1]["eligible"] is True


def test_signed_evidence_has_no_legacy_absolute_localization_or_directives(monkeypatch):
    message = "Opening reason. Existing supplied benefit. The original request."
    baseline = {"id": "original", "message": message, "empirical_evidence": empirical(),
                "model_id": "facebook/tribev2", "mode": "model", "voxel_count": 20484, "segments": 3,
                "quality_weight": 1, "temporal_trace": [.01, 100, .01], "temporal_trace_basis": "synthetic_word_order"}
    assert research_synthesis.localize_pitch_segments(message, baseline) is None
    axes = llm_layer.neuro_axes_from_analysis({}, {"empirical_evidence": baseline["empirical_evidence"]})
    synthesis = research_synthesis.build_tribe_synthesis(message, axes, baseline)
    assert synthesis["localization"] is None
    prompt = llm_layer._build_user_prompt(message, "A buyer", "email", {}, fmri_summary=baseline,
                                         persuasion_evidence={"empirical_evidence": baseline["empirical_evidence"]})
    assert "Prime rewrite target" not in prompt
    assert "100.000" not in prompt
    assert "Localize every strength" not in prompt
    assert "repair the weakest temporal segments" not in prompt
    direct_prompt = llm_layer._build_user_prompt(message, "A buyer", "email", {}, fmri_summary=baseline)
    assert "100.000" not in direct_prompt
    assert "signed_cortical_patterns_v1" in direct_prompt
    captured = []
    def decisions(state, questions):
        captured.append(state)
        choices = {"relationship": "business", "objection": "relevance", "angle": "evidence", "tone": "professional",
                   "repair": "proof", "move": "concrete_value", "repair_target": "whole"}
        return {"model": "offline", "answers": {name: {"choice": choices[name], "confidence": .9} for name in questions}}
    monkeypatch.setattr(llm_layer, "_post_jev_decisions", decisions)
    plan = llm_layer.plan_tribe_refinement(message, "A buyer", "email", baseline)
    assert plan["localized_trace"] is None
    assert "baseline_windows" not in plan["structural_hypothesis"]
    assert "temporal_trace" not in captured[0]["baseline"]
    assert plan["structural_hypothesis"]["objective"] == plan["creative_brief"]["candidate_interventions"][0]["target_feature"]
    monkeypatch.setattr(llm_layer, "OPENROUTER_API_KEY", "offline-test-key")
    calls = []
    def writer(system, prompt, model, temperature, **kwargs):
        calls.append(kwargs)
        assert "baseline_windows" not in prompt
        assert "temporal_trace" not in prompt
        assert "100.000" not in prompt
        assert '"objective": "' + plan["structural_hypothesis"]["objective"] + '"' in prompt
        assert "80–120%" in prompt
        assert "controlled_interventions" in prompt
        return json.dumps({"drafts": [
            {"anchor": "Opening reason", "idea": "Keep the supplied reason first", "message": "Opening reason. The existing supplied benefit supports the original request."},
            {"anchor": "Existing supplied benefit", "idea": "Connect the supplied benefit to the request", "message": "The existing supplied benefit supports the original request. Opening reason."},
            {"anchor": "The original request", "idea": "Keep the original scope", "message": "The original request. Opening reason and the existing supplied benefit."}]})
    monkeypatch.setattr(llm_layer, "_post_refine_chat", writer)
    drafts = llm_layer.refine_pitch_message(message, "A buyer", "email", decision_strategy=plan, force_rewrite=True)
    assert len(calls) == 1 and calls[0]["single_pass"] is True
    assert len(drafts["candidates"]) == 3
    assert drafts["writer_call"]["draft_plans"][0]["intervention"]["target_feature"] == plan["structural_hypothesis"]["objective"]


def test_partial_alignment_does_not_reactivate_legacy_weak_span():
    baseline = {"empirical_evidence": empirical(), "temporal_trace": [.1, .9, .2],
                "segment_alignment": [{"start_seconds": 0, "stop_seconds": .4, "start_char": 0, "stop_char": 5},
                                      {"start_seconds": .4, "stop_seconds": .8},
                                      {"start_seconds": .8, "stop_seconds": 1.2, "start_char": 12, "stop_char": 17}]}
    assert research_synthesis.localize_pitch_segments("First middle final", baseline) is None
