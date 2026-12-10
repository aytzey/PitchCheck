import { afterEach, expect, it, vi } from "vitest";
import { defaultSettings, probeRuntime, restoreSettings, scorePitch } from "@/mobile/src/runtime";

afterEach(() => vi.unstubAllGlobals());

it("migrates a saved former default and preserves explicit replacement URLs", () => {
  const formerDefault = "http://127.0.0.1:8090";
  expect(restoreSettings(JSON.stringify({ pitchserverUrl: formerDefault })).pitchserverUrl)
    .toBe("https://aytzey--pitchserver-web.us-east.modal.run");
  expect(restoreSettings(JSON.stringify({ pitchserverUrl: "https://example.com" })).pitchserverUrl)
    .toBe("https://example.com");
  expect(restoreSettings(JSON.stringify({ ...defaultSettings, pitchserverUrl: formerDefault })).pitchserverUrl)
    .toBe(formerDefault);
});

it("probes and scores on Modal using direct REST and a PitchServer session", async () => {
  const url = "https://aytzey--pitchserver-web.us-east.modal.run";
  const settings = { ...defaultSettings, pitchserverPassword: "fixture-password", transportMode: "next-api" } as const;
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(Response.json({ ok: true }))
    .mockResolvedValueOnce(Response.json({ token: "session-token" }))
    .mockResolvedValueOnce(Response.json({ report: { persuasion_score: 75 } }));
  vi.stubGlobal("fetch", fetchMock);

  expect(await probeRuntime(settings)).toMatchObject({ ok: true, endpointTried: `${url}/health` });
  expect(await scorePitch(settings, "A sample pitch", "A technical buyer", "email"))
    .toMatchObject({ persuasion_score: 75 });
  expect(fetchMock).toHaveBeenNthCalledWith(2, `${url}/auth/login`, expect.objectContaining({
    method: "POST",
    body: JSON.stringify({ username: "pitchserver", password: "fixture-password" }),
  }));
  expect(fetchMock).toHaveBeenNthCalledWith(3, `${url}/score`, expect.objectContaining({
    headers: expect.objectContaining({ Authorization: "Bearer session-token" }),
  }));
});
