import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import DesktopWorkbench from "@/components/DesktopWorkbench";
import type { PitchScoreReport } from "@/shared/types";

const mockFetch = vi.fn();
const tauriMocks = vi.hoisted(() => ({
  invoke: vi.fn(),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: tauriMocks.invoke,
}));

const mockReport: PitchScoreReport = {
  persuasion_score: 76,
  verdict: "Strong pitch for technical audience",
  narrative: "The pitch addresses deployment pain and offers a specific next step.",
  breakdown: [
    { key: "emotional_resonance", label: "Emotional Resonance", score: 72, explanation: "Clear pain framing" },
    { key: "clarity", label: "Clarity", score: 84, explanation: "Specific and concise" },
    { key: "urgency", label: "Urgency", score: 68, explanation: "Timely migration context" },
    { key: "credibility", label: "Credibility", score: 80, explanation: "Concrete outcome" },
    { key: "personalization_fit", label: "Personalization Fit", score: 75, explanation: "Matches the recipient" },
  ],
  neural_signals: [
    { key: "emotional_engagement", label: "Emotional Engagement", score: 74, direction: "up" },
    { key: "personal_relevance", label: "Personal Relevance", score: 79, direction: "up" },
    { key: "social_proof_potential", label: "Social Proof Potential", score: 63, direction: "neutral" },
    { key: "memorability", label: "Memorability", score: 70, direction: "up" },
    { key: "attention_capture", label: "Attention Capture", score: 78, direction: "up" },
    { key: "cognitive_friction", label: "Cognitive Friction", score: 28, direction: "down" },
  ],
  strengths: ["Specific trigger", "Clear operational pain", "Concrete promise"],
  risks: ["Could add proof", "Could tighten CTA", "Could quantify cost"],
  rewrite_suggestions: [
    {
      title: "Add sharper proof",
      before: "cuts setup time",
      after: "cuts dashboard setup from roughly 3 days to 10 minutes",
      why: "Proof makes the claim easier to trust.",
    },
  ],
  persona_summary: "Engineering leader handling a migration",
  top_moves: [
    {
      priority: 1,
      title: "Open inside her migration problem",
      do: "Start with the observability gap her team hit after Athena, then offer the dashboard.",
      because: "Attention is weakest in the opener and she ignores product-first outreach.",
    },
  ],
  fmri_output: null,
  platform: "email",
  scored_at: new Date().toISOString(),
};

describe("DesktopWorkbench", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
    mockFetch.mockReset();
    tauriMocks.invoke.mockReset();
    delete window.__TAURI_INTERNALS__;
    vi.stubGlobal("fetch", mockFetch);
  });

  it("opens the settings panel from the URL hash with OpenRouter defaults", () => {
    window.history.replaceState(null, "", "/#settings");

    render(<DesktopWorkbench />);

    expect(screen.getByText("Machine env")).toBeDefined();
    expect(screen.getByLabelText(/OpenRouter API key/)).toBeDefined();
    expect(screen.getByLabelText<HTMLInputElement>(/Evaluator model/).value).toBe(
      "google/gemini-3.8-flash",
    );
    expect(screen.getByLabelText<HTMLInputElement>(/Refiner model/).value).toBe(
      "google/gemini-3.8-flash",
    );
  });

  it("updates the URL hash when changing tabs", () => {
    render(<DesktopWorkbench />);

    fireEvent.click(screen.getByRole("button", { name: "Runtime" }));

    expect(window.location.hash).toBe("#runtime");
    expect(screen.getByText("03 / Runtime selection")).toBeDefined();
  });

  it("shows PitchServer on Modal with its password outside machine settings", () => {
    window.history.replaceState(null, "", "/#runtime");

    const { unmount } = render(<DesktopWorkbench />);

    expect(screen.getByText("PitchServer")).toBeDefined();
    expect(screen.getByText("Scores through the hosted PitchServer on Modal.")).toBeDefined();

    unmount();
    window.history.replaceState(null, "", "/#settings");
    render(<DesktopWorkbench />);
    expect(screen.queryByLabelText(/PitchServer username/)).toBeNull();
    expect(screen.queryByLabelText(/PitchServer password/)).toBeNull();
  });

  it("exposes refine and variant re-rank controls in the workspace", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ report: mockReport }),
    });
    render(<DesktopWorkbench />);

    fireEvent.click(screen.getByRole("button", { name: /Score message/ }));

    expect(await screen.findByText("Variant re-rank")).toBeDefined();
    expect(screen.getByText("Top moves")).toBeDefined();
    expect(screen.getByText(/Open inside her migration problem/)).toBeDefined();
    expect(screen.getByRole("button", { name: /Refine draft/ })).toBeDefined();

    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        refined_message: "Hey Jordan - tighter rewrite with one clear ask.",
        model: "deepseek/deepseek-v4-pro",
        needs_clarification: false,
        questions: [],
      }),
    });
    fireEvent.click(screen.getByRole("button", { name: /Refine draft/ }));

    await waitFor(() => expect(screen.getByText("After . refined")).toBeDefined());
    const refineCall = mockFetch.mock.calls[1];
    expect(refineCall[0]).toBe("/api/refine");
    const refineBody = JSON.parse(refineCall[1].body as string) as { suggestions: string[] };
    expect(refineBody.suggestions[0]).toContain("Baseline persuasion score 76/100");
    expect(screen.getByText("Hey Jordan - tighter rewrite with one clear ask.")).toBeDefined();
    expect(screen.getByRole("button", { name: "Accept & continue editing" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Accept & re-evaluate" })).toBeDefined();
  });

  it("shows desktop refiner clarification questions in the main editor", async () => {
    window.__TAURI_INTERNALS__ = {};
    let refineCalls = 0;
    tauriMocks.invoke.mockImplementation(async (command: string, args?: unknown) => {
      if (command === "get_app_config") {
        return {
          openRouterApiKey: "sk-test",
          openRouterModel: "deepseek/deepseek-v4-pro",
          openRouterRefinerModel: "deepseek/deepseek-v4-pro",
        };
      }
      if (command === "get_runtime_status") {
        return {
          mode: "pitchserver",
          connected: true,
          service_url: "https://aytzey--pitchserver-web.us-east.modal.run",
          local_gpu: { available: true },
          image: "ghcr.io/aytzey/pitchcheck-tribe:latest",
        };
      }
      if (command === "get_setup_status") {
        return {
          platform: "linux",
          ready_for_local: true,
          ready_for_cloud: true,
          steps: [],
        };
      }
      if (command === "score_pitch") {
        return { report: mockReport };
      }
      if (command === "refine_pitch") {
        refineCalls += 1;
        if (refineCalls === 1) {
          return {
            needsClarification: true,
            model: "deepseek/deepseek-v4-pro",
            questions: [
              "Does Jordan's team currently use OpenTelemetry, or would adoption be a prerequisite?",
            ],
            safetyNotes: ["No invented metrics, timelines, or credentials will be added."],
          };
        }
        const request = (args as {
          request?: {
            persona?: string;
            clarificationAnswers?: Array<{ answer: string }>;
            clarificationRound?: number;
            forceRewrite?: boolean;
          };
        } | undefined)?.request;
        expect(request?.persona).toContain("Yes, they already use OpenTelemetry.");
        expect(request?.clarificationAnswers?.[0]?.answer).toBe("Yes, they already use OpenTelemetry.");
        expect(request?.clarificationRound).toBe(1);
        expect(request?.forceRewrite).toBe(false);
        return {
          refinedMessage: "Hey Jordan - since your team already has OpenTelemetry in place, I can show a dashboard from one service without new instrumentation.",
          model: "deepseek/deepseek-v4-pro",
        };
      }
      throw new Error(`unexpected command ${command}`);
    });

    render(<DesktopWorkbench />);

    fireEvent.click(await screen.findByRole("button", { name: /Score message/ }));
    expect(await screen.findByText("Variant re-rank")).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: /Refine draft/ }));

    expect(await screen.findByText("Refiner needs context")).toBeDefined();
    expect(screen.getAllByText(/Does Jordan's team currently use OpenTelemetry/).length).toBeGreaterThan(0);
    expect(screen.queryByText("After . refined")).toBeNull();
    expect((screen.getAllByRole("button", { name: /Skip & refine/ })[0] as HTMLButtonElement).disabled).toBe(false);

    fireEvent.change(screen.getByLabelText("Answer"), {
      target: { value: "Yes, they already use OpenTelemetry." },
    });
    fireEvent.click(screen.getAllByRole("button", { name: /Use answers & refine/ })[0]);

    expect(await screen.findByText("After . refined")).toBeDefined();
    expect(refineCalls).toBe(2);
  });
});
