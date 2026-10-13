import { describe, it, expect } from "vitest";
import { isPitchScoreReport, normalizePitchScoreReport, platformValues } from "@/shared/types";
import { BREAKDOWN_KEYS, NEURAL_SIGNAL_KEYS, PLATFORMS } from "@/shared/constants";

describe("shared/types", () => {
  it("preserves signed cortical evidence, precise objective and model intervals", () => {
    const report = normalizePitchScoreReport({
      persuasion_score: 63, breakdown: [], neural_signals: [], strengths: [], risks: [],
      fmri_output: { segments: 3, voxel_count: 20484, global_mean_abs: .2, global_peak_abs: .7,
        temporal_trace: [.1, .2, .3], temporal_peaks: [.2, .3, .4], top_voxel_indices: [], top_voxel_values: [],
        alignment_status: "model_segment_event_overlap", hemodynamic_lag_already_compensated: true,
        segment_alignment: [{ start_seconds: .8, stop_seconds: 2, timeline: "default", start_char: 12, stop_char: 30 }],
        empirical_evidence: { available: true, feature_version: "signed_cortical_patterns_v1", quality_weight: 1,
          features: { default_contrast: -.372123 }, compatibility: { model_id: "facebook/tribev2", text_model: "canonical", text_batch_size: "1" },
          atlas: { asset_sha256: "pinned", vertex_order: "left_then_right_fsaverage5" }, limitations: [],
          regions: [{ hemisphere: "left", network: "default", vertex_count: 2000, signed_mean: -.15, signed_median: -.1,
            relative_contrast: -.37, temporal_trace: [-.1, .2], trace_bin_ranges: [[0, 2], [2, 3]] }] } },
      robustness: { final_score: 63, neural_score: 65, empirical_objective: { version: "context_cortical_utility_v1",
        final_score: 63.372123, neural_score: 65.372123, context_score: 60.372123, context_weight: .4, context_contribution: -2,
        evidence_available: true, prediction_quality_weight: 1, neural_components: { default_contrast: -.1116369 },
        feature_weights: { default_contrast: .3 }, readout: { status: "untrained_research_hypothesis", label_sources: [] } } },
    });
    expect(report?.fmri_output?.empirical_evidence?.features.default_contrast).toBe(-.372123);
    expect(report?.fmri_output?.empirical_evidence?.regions[0].signed_mean).toBe(-.15);
    expect(report?.fmri_output?.empirical_evidence?.regions[0].trace_bin_ranges).toEqual([[0, 2], [2, 3]]);
    expect(report?.fmri_output?.segment_alignment?.[0]).toEqual({ start_seconds: .8, stop_seconds: 2, timeline: "default", start_char: 12, stop_char: 30 });
    expect(report?.robustness?.empirical_objective?.final_score).toBe(63.372123);
    expect(report?.robustness?.empirical_objective?.context_score).toBe(60.372123);
    expect(report?.robustness?.empirical_objective?.readout.status).toBe("untrained_research_hypothesis");
  });

  it("drops malformed signed region values and model intervals", () => {
    const report = normalizePitchScoreReport({ persuasion_score: 50, breakdown: [], neural_signals: [], strengths: [], risks: [],
      fmri_output: { segments: 2, voxel_count: 20484, global_mean_abs: .2, global_peak_abs: .7,
        empirical_evidence: { available: false, regions: [{ hemisphere: "left", signed_mean: Infinity }] },
        segment_alignment: [{ start_seconds: 2, stop_seconds: 1 }, { start_seconds: NaN, stop_seconds: 3 }] } });
    expect(report?.fmri_output?.empirical_evidence?.regions).toEqual([]);
    expect(report?.fmri_output?.segment_alignment).toEqual([]);
  });
  it("platformValues has 6 entries", () => {
    expect(platformValues).toHaveLength(6);
    expect(platformValues).toContain("email");
    expect(platformValues).toContain("general");
  });

  it("isPitchScoreReport validates correct shape", () => {
    const valid = {
      persuasion_score: 75,
      verdict: "Good pitch",
      narrative: "Analysis here",
      breakdown: [{ key: "clarity", label: "Clarity", score: 80, explanation: "Clear" }],
      neural_signals: [{ key: "attention", label: "Attention", score: 70, direction: "up" }],
      strengths: ["Good opener"],
      risks: ["Weak CTA"],
      rewrite_suggestions: [],
      persona_summary: "CTO",
      platform: "email",
      scored_at: new Date().toISOString(),
    };
    expect(isPitchScoreReport(valid)).toBe(true);
  });

  it("isPitchScoreReport rejects invalid shapes", () => {
    expect(isPitchScoreReport(null)).toBe(false);
    expect(isPitchScoreReport({})).toBe(false);
    expect(isPitchScoreReport({ persuasion_score: 150, verdict: "x", breakdown: [], neural_signals: [], strengths: [], risks: [] })).toBe(false);
    expect(isPitchScoreReport({ persuasion_score: "not a number" })).toBe(false);
    expect(isPitchScoreReport({
      persuasion_score: 75,
      verdict: "Good pitch",
      narrative: "Analysis here",
      breakdown: [{ key: "clarity", label: "Clarity", score: "80", explanation: "Clear" }],
      neural_signals: [],
      strengths: [],
      risks: [],
      rewrite_suggestions: [],
      persona_summary: "CTO",
      platform: "email",
      scored_at: new Date().toISOString(),
    })).toBe(false);
  });

  it("normalizePitchScoreReport repairs benign runtime drift", () => {
    const report = normalizePitchScoreReport({
      persuasion_score: "87.4",
      verdict: "  Strong fit  ",
      narrative: "",
      breakdown: [
        { key: "clarity", label: "Clarity", score: "105", explanation: "  Direct and readable.  " },
        { key: "broken", label: "Broken", score: "not-a-score", explanation: "drop me" },
      ],
      neural_signals: [
        { key: "attention_capture", label: "Attention Capture", score: "71", direction: "UP" },
      ],
      strengths: ["  Clear trigger  ", "", 42, "Specific CTA"],
      risks: ["  Could add proof  "],
      rewrite_suggestions: [
        { title: "", before: "old", after: "new", why: "clearer" },
        { title: "empty" },
      ],
      persona_summary: "",
      top_moves: [{ priority: "1", title: "Open stronger", do: "Lead with the migration.", because: "Attention is weak." }],
      platform: "LinkedIn",
      scored_at: "not-a-date",
      fmri_output: { segments: "bad" },
    });

    expect(report).not.toBeNull();
    expect(report?.persuasion_score).toBe(87);
    expect(report?.verdict).toBe("Strong fit");
    expect(report?.narrative).toBe("No narrative provided.");
    expect(report?.breakdown).toEqual([
      { key: "clarity", label: "Clarity", score: 100, explanation: "Direct and readable." },
    ]);
    expect(report?.neural_signals[0]).toEqual({
      key: "attention_capture",
      label: "Attention Capture",
      score: 71,
      direction: "up",
    });
    expect(report?.strengths).toEqual(["Clear trigger", "Specific CTA"]);
    expect(report?.rewrite_suggestions[0].title).toBe("Suggestion 1");
    expect(report?.persona_summary).toBe("Persona not summarized.");
    expect(report?.top_moves?.[0].title).toBe("Open stronger");
    expect(report?.platform).toBe("linkedin");
    expect(report?.fmri_output).toBeNull();
  });

  it("BREAKDOWN_KEYS has 5 entries", () => {
    expect(BREAKDOWN_KEYS).toHaveLength(5);
  });

  it("NEURAL_SIGNAL_KEYS has 6 entries", () => {
    expect(NEURAL_SIGNAL_KEYS).toHaveLength(6);
  });

  it("PLATFORMS covers all platformValues", () => {
    for (const p of platformValues) {
      expect(PLATFORMS[p]).toBeDefined();
      expect(PLATFORMS[p].label).toBeTruthy();
    }
  });
});
