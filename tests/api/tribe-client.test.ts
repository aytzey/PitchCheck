import { afterEach, beforeEach, expect, it, vi } from "vitest";

const url = "https://aytzey--pitchserver-web.us-east.modal.run";
const pitch = { message: "A sample pitch", persona: "A technical buyer", platform: "email" };
const fetchMock = vi.fn();

beforeEach(() => {
  vi.resetModules();
  vi.stubEnv("TRIBE_SERVICE_URL", undefined);
  vi.stubEnv("TRIBE_SERVICE_USERNAME", "operator");
  vi.stubEnv("TRIBE_SERVICE_PASSWORD", "fixture-password");
  vi.stubGlobal("fetch", fetchMock.mockReset());
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

it.each([["scorePitch", "/score"], ["refinePitch", "/refine"]] as const)(
  "signs in to the default hosted backend before %s",
  async (operation, path) => {
    const client = await import("@/lib/tribe-client");
    fetchMock.mockResolvedValueOnce(Response.json({ token: "session-token" }));
    fetchMock.mockResolvedValueOnce(Response.json({ report: { persuasion_score: 75 } }));

    expect(await client[operation](pitch)).toMatchObject({ ok: true, status: 200 });
    expect(fetchMock).toHaveBeenNthCalledWith(1, `${url}/auth/login`, expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ username: "operator", password: "fixture-password" }),
    }));
    expect(fetchMock).toHaveBeenNthCalledWith(2, `${url}${path}`, expect.objectContaining({
      headers: expect.objectContaining({ Authorization: "Bearer session-token" }),
      body: JSON.stringify(pitch),
    }));
  },
);

it("stops before forwarding a pitch when login does not return a token", async () => {
  const { scorePitch } = await import("@/lib/tribe-client");
  fetchMock.mockResolvedValueOnce(Response.json({}));

  expect(await scorePitch(pitch)).toMatchObject({ ok: false, status: 502 });
  expect(fetchMock).toHaveBeenCalledTimes(1);
});
