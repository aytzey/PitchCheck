const HOSTED_PITCHSERVER_URL = "https://aytzey--pitchserver-web.us-east.modal.run";
const TRIBE_SERVICE_URL = (process.env.TRIBE_SERVICE_URL ?? HOSTED_PITCHSERVER_URL).replace(/\/$/, "");
const TRIBE_SCORE_TIMEOUT_MS = envInt("TRIBE_SERVICE_SCORE_TIMEOUT_MS", 920_000, 1_000);
const TRIBE_REFINE_TIMEOUT_MS = envInt("TRIBE_SERVICE_REFINE_TIMEOUT_MS", 180_000, 1_000);
const TRIBE_HEALTH_TIMEOUT_MS = envInt(
  "TRIBE_SERVICE_HEALTH_TIMEOUT_MS", TRIBE_SERVICE_URL === HOSTED_PITCHSERVER_URL ? 60_000 : 5_000, 500,
);

function envInt(name: string, fallback: number, minimum: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) ? Math.max(minimum, parsed) : fallback;
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
): Promise<{ response: Response; data: unknown }> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    const data = await response
      .json()
      .catch(() => ({ error: "Invalid response from scoring service" }));
    return { response, data };
  } finally {
    clearTimeout(timeout);
  }
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export interface TribeScoreResponse {
  ok: boolean;
  data?: unknown;
  error?: string;
  status: number;
}

async function postToTribe(path: string, payload: object, timeoutMs: number): Promise<TribeScoreResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const username = process.env.TRIBE_SERVICE_USERNAME?.trim();
  const password = process.env.TRIBE_SERVICE_PASSWORD;
  if ((TRIBE_SERVICE_URL === HOSTED_PITCHSERVER_URL || username || password) && (!username || !password)) {
    return { ok: false, status: 503, error: "Configure the PitchServer username and password on the web server." };
  }
  if (username && password) {
    const { response, data } = await fetchJsonWithTimeout(
      `${TRIBE_SERVICE_URL}/auth/login`,
      { method: "POST", headers: { ...headers }, body: JSON.stringify({ username, password }), redirect: "error" },
      60_000,
    );
    const token = (data as { token?: unknown } | null)?.token;
    if (!response.ok || typeof token !== "string" || !token) {
      return { ok: false, status: 502, error: "PitchServer login failed." };
    }
    headers.Authorization = `Bearer ${token}`;
  }
  const { response, data } = await fetchJsonWithTimeout(
    `${TRIBE_SERVICE_URL}${path}`,
    {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      cache: "no-store",
      redirect: headers.Authorization ? "error" : "follow",
    },
    timeoutMs,
  );
  return { ok: response.ok, data, status: response.status };
}

export async function scorePitch(request: {
  message: string;
  persona: string;
  platform: string;
  openRouterModel?: string;
}): Promise<TribeScoreResponse> {
  try {
    return await postToTribe("/score", request, TRIBE_SCORE_TIMEOUT_MS);
  } catch (error) {
    return {
      ok: false,
      error: isAbortError(error)
        ? "Scoring service timed out."
        : "Scoring service is unreachable.",
      status: 503,
    };
  }
}

export async function refinePitch(request: {
  message: string;
  persona: string;
  platform: string;
  suggestions?: string[];
  clarificationAnswers?: Array<{ id: string; question: string; answer: string }>;
  clarificationRound?: number;
  forceRewrite?: boolean;
  openRouterModel?: string;
}): Promise<TribeScoreResponse> {
  try {
    return await postToTribe("/refine", request, TRIBE_REFINE_TIMEOUT_MS);
  } catch (error) {
    return {
      ok: false,
      error: isAbortError(error)
        ? "Refine service timed out."
        : "Refine service is unreachable.",
      status: 503,
    };
  }
}

export async function checkTribeHealth(): Promise<{
  ok: boolean;
  detail?: unknown;
}> {
  try {
    const { response, data } = await fetchJsonWithTimeout(
      `${TRIBE_SERVICE_URL}/health`,
      { cache: "no-store" },
      TRIBE_HEALTH_TIMEOUT_MS,
    );
    return { ok: response.ok, detail: data };
  } catch (error) {
    return {
      ok: false,
      detail: isAbortError(error)
        ? "Scoring service health check timed out"
        : "Scoring service unreachable",
    };
  }
}
