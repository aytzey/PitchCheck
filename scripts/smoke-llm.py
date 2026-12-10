#!/usr/bin/env python3
"""Exercise the four OpenRouter steps with synthetic text and TRIBE measurements."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tribe_service import evaluation, llm_layer
from tribe_service.errors import PitchError


CASES = {
    "tr": (
        "Çilekeş'i canlı dinlemeyi çok istiyorum. Benimle konsere gelir misin?",
        "Çilekeş dinlemeyi pek sevmeyen, samimi konuştuğum flörtüm.",
        "general",
    ),
    "en": (
        "Hi Morgan,\n\n"
        "I'm reaching out because your operations team needs a clearer view of incoming support requests "
        "without asking agents to change where they work. Our shared queue brings email and web requests "
        "into one view and lets a team lead assign each request to an owner. Agents can still reply by email.\n\n"
        "The queue can show which requests are still unassigned. It does not replace your reporting system, "
        "so you would keep your current reports. I can show you how the queue handles a sample request and "
        "how an agent's reply appears in the same view.\n\n"
        "Would you be open to a walkthrough to see if it fits your team's workflow?",
        "Morgan leads support operations and wants clear ownership without changing the team's email workflow or reports.",
        "email",
    ),
}

NEURAL_SIGNALS = {
    "emotional_engagement": 72.0, "personal_relevance": 65.0, "social_proof_potential": 58.0,
    "memorability": 60.0, "attention_capture": 70.0, "cognitive_friction": 30.0,
}


def measurement(candidate_id, message):
    model_id = "facebook/tribev2"
    text_model = "meta-llama/Llama-3.2-3B"
    labels, _ = evaluation.load_atlas()
    matrix = np.full((4, labels.size), -.25, dtype=np.float32)
    matrix[:, labels == 7] = .6
    matrix[:, labels == 5] = .5
    return {
        "id": candidate_id, "message": message, "model_id": model_id, "mode": "model",
        "text_feature_model": text_model, "expected_text_feature_model": text_model, "text_feature_compatible": True,
        "neural_signals": NEURAL_SIGNALS, "neural_score": 60.0, "quality_weight": 1.0,
        "segments": 4, "voxel_count": labels.size, "temporal_trace": [.3, .5, .4, .35],
        "temporal_trace_basis": "synthetic_word_order", "alignment_status": "model_segments_unavailable",
        "empirical_evidence": evaluation.regional_evidence(
            matrix, {"model_id": model_id, "text_model": text_model, "mode": "model"},
        ),
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def print_call(case, step, audit):
    usage = audit["usage"]
    print(f"| {case} | {step} | {audit['served_model']} | {audit['provider']} | {audit.get('is_byok')} "
          f"| {audit['seconds']:.3f} | {usage.get('prompt_tokens')} | {usage.get('completion_tokens')} "
          f"| {usage.get('total_tokens')} | {usage.get('completion_tokens_details', {}).get('reasoning_tokens', '–')} "
          f"| {audit.get('cost', '–')} |", flush=True)
    require(audit["provider"] == "Anthropic" and audit.get("is_byok") is True,
            "OpenRouter did not confirm Anthropic BYOK.")
    require(all(isinstance(usage.get(key), int) for key in ("prompt_tokens", "completion_tokens", "total_tokens")),
            "OpenRouter did not return token usage.")


def run_case(case, show_drafts):
    message, persona, platform = CASES[case]
    baseline = measurement("original", message)
    report = llm_layer.interpret_persuasion(message, persona, platform, NEURAL_SIGNALS, fmri_summary=baseline)
    robustness = report["robustness"]
    if "llm_failure_reason" in robustness:
        raise PitchError(robustness["llm_failure_reason"], "Report fell back to neural-only scoring.")
    print_call(case, "report", robustness["report_call"])
    require(bool(report["verdict"] and report["context_fit"]), "Report lacked a verdict or context fit.")

    plan = llm_layer.plan_tribe_refinement(message, persona, platform, baseline)
    print_call(case, "plan", plan["plan_call"])
    require(set(plan["creative_brief"]["candidate_moves"]) == {"c1", "c2", "c3"}, "Plan lacked candidate moves.")

    written = llm_layer.refine_pitch_message(message, persona, platform, decision_strategy=plan, force_rewrite=True)
    print_call(case, "writer", written["writer_call"])
    candidates = written["candidates"]
    if show_drafts:
        for index, candidate in enumerate(candidates, 1):
            print(f"\n{case} c{index} ({len(candidate.split())} words)\n{candidate}\n", flush=True)
    distinct = {tuple(re.findall(r"\w+", value.casefold())) for value in [message, *candidates]}
    require(len(candidates) == 3 and len(distinct) == 4,
            "Writer did not return three distinct alternatives to the source.")
    supported_details = llm_layer._refine_concrete_details(message + "\n" + persona)
    minimum, maximum = llm_layer._refine_length_bounds(message)
    for candidate in candidates:
        require(minimum <= len(candidate.split()) <= maximum, "Draft exceeded the source length band.")
        require(not llm_layer._refine_concrete_details(candidate) - supported_details, "Draft added concrete details.")
        require(not re.search(r"\[[^\[\]\n]+\]", candidate), "Draft contains a placeholder.")

    rows = [baseline, *(measurement(f"c{i}", text) for i, text in enumerate(candidates, 1))]
    selected = llm_layer.select_tribe_refinement(message, persona, platform, [], written, rows)
    proof = selected["tribe_guidance"]
    print_call(case, "editor", proof["review_call"])
    require(len(proof["evaluations"]) == len(rows) and selected["refined_message"] in [message, *candidates],
            "Editor did not review every measured text or returned an unmeasured rewrite.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="Run only one fixture.")
    parser.add_argument("--show-drafts", action="store_true", help="Print the synthetic drafts for manual review.")
    args = parser.parse_args()
    print("| Case | Step | Served model | Provider | BYOK | Seconds | Input | Output | Total | Thinking | Cost |")
    print("| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for case in (args.case,) if args.case else CASES:
        try:
            run_case(case, args.show_drafts)
        except PitchError as exc:
            print(f"{case}: {exc.reason} ({exc})", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"{case}: smoke validation failed ({exc})", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
