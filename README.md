<div align="center">

<br>

# PitchCheck

**Know if your pitch will land before you send it.**

Score sales emails, cold outreach, LinkedIn DMs, and call scripts against a neuroscience model that predicts how the reader's brain will actually respond.

<br>

[![Screenshot](docs/assets/pitchcheck-screenshot.png)](https://github.com/aytzey/PitchCheck/releases)

<br>

[![CI](https://img.shields.io/github/actions/workflow/status/aytzey/PitchCheck/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/aytzey/PitchCheck/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/aytzey/PitchCheck?display_name=tag&sort=semver&style=flat-square)](https://github.com/aytzey/PitchCheck/releases)
[![License](https://img.shields.io/github/license/aytzey/PitchCheck?style=flat-square)](LICENSE)
![Tauri 2](https://img.shields.io/badge/Tauri-2.x-24c8db?style=flat-square)
![Next.js 16](https://img.shields.io/badge/Next.js-16-111827?style=flat-square)

[Download](https://github.com/aytzey/PitchCheck/releases) · [Quick Start](#quick-start) · [How the Scoring Works](#how-the-scoring-works) · [Architecture](#architecture)

</div>

---

## What This Does

You paste a message, set a recipient ("Jordan Park, Staff Engineer"), pick a channel (email, LinkedIn, cold call, landing page, ad copy), and hit score.

PitchCheck runs your text through Meta's [TRIBE v2](https://github.com/facebookresearch/tribev2) brain encoding model — the same model used in computational neuroscience research to predict fMRI responses to naturalistic stimuli. It maps your message onto ~20,000 cortical vertices and treats the output as **predicted neural-response analogues**, not measured fMRI from the recipient. It returns:

- **Persuasion score** (0–100) with calibration confidence
- **Six neural signals** — affective value salience, early attention salience, self-value relevance, social cognition/sharing, encoding potential, cognitive friction
- **Neuro-persuasive axes** — self/value fit, reward/affect, social cognition, encoding/attention, processing fluency
- **Segment-by-segment engagement timeline** — where the reader tunes in, where they drop off
- **Verdict and narrative** — an LLM reads the neural output and explains what's working and what isn't, in plain language
- **Top moves** — the 1-3 highest-leverage changes, ranked by expected impact on whether the reader acts
- **Rewrite suggestions** — before/after alternatives with reasoning

Every judgment and rewrite is held to a built-in persuasion doctrine — open inside the reader's problem, specificity over adjectives, earn the ask, pre-empt the default objection, honest proof hierarchy, one message one idea, status-safe CTAs — backed by an evidence annex from published persuasion science: self-relevance and neural message effectiveness (Falk et al. 2010/2016; Scholz, Chan & Falk 2025), route matching (Petty & Cacioppo's Elaboration Likelihood Model), loss aversion and framing (Tversky & Kahneman 1981), similar-other social proof (Goldstein, Cialdini & Griskevicius 2008), reactance and the "but you are free" effect (Carpenter 2013 meta-analysis), processing fluency (Alter & Oppenheimer), precise-number credibility (Janiszewski & Uy 2008), psychological targeting (Matz et al. 2017), and the commitment gradient (Freedman & Fraser 1966). Each top move names the principle it rests on.

The whole loop takes a few seconds. Write, score, tweak, re-score.

## How the Scoring Works

The pipeline has three stages. All of this runs locally if you have a GPU; otherwise PitchCheck rents one on [Vast.ai](https://vast.ai) and tears it down when you disconnect.

### 1. Text → TRIBE Prediction

Your message gets tokenized into word-level events with synthetic timing (0.32s/word, 0.40s gap). TRIBE v2 takes those events and produces a prediction matrix of shape `(n_segments, 20484)` — each row is a time segment, each column is a cortical vertex on the fsaverage5 mesh.

No audio synthesis, no image generation — the `direct` text input mode skips gTTS/WhisperX entirely and works straight from the text.

### 2. Prediction → Neural Features → Persuasion Signals

Ten raw features get extracted from the prediction matrix:

| Feature | What it captures |
|---------|-----------------|
| `global_mean_abs` | Overall predicted-response intensity |
| `global_peak_abs` | Maximum predicted voxel response |
| `temporal_std` | How much predicted response varies across segments |
| `early_mean` | First-quartile predicted response (opener strength) |
| `late_mean` | Last-quartile predicted response (close strength) |
| `max_temporal_delta` | Largest consecutive segment shift |
| `spatial_spread` | Fraction of voxels above global mean |
| `focus_ratio` | Top-10% voxel mean vs. global mean |
| `sustain_ratio` | Fraction of segments above mean |
| `arc_ratio` | (max − min) / mean of temporal trace |

These get ratio-normalized against `global_mean_abs` and mapped through calibrated band ranges into six predicted-response signals (0–100):

| Signal | Conservative analogue | Key inputs |
|--------|----------------------|------------|
| Affective Value Salience | mPFC/value and affective salience | peak intensity, temporal variation, arc, delta |
| Early Attention Salience | Salience network (AI/dACC) | early predicted response, peak, spatial spread |
| Self-Value Relevance | mPFC/vmPFC/PCC self/value processing | sustain, focus, late predicted response |
| Social Cognition / Sharing | TPJ/dmPFC/default-network social cognition | peaks, temporal dynamics, spread |
| Encoding Potential | Hippocampal/temporal memory encoding | arc, sustain, peak, focus |
| Cognitive Friction | dlPFC/control-load analogue | inverse of sustain, focus, spread |

Scores are compressed to [8, 92] to avoid false confidence at extremes. Cognitive friction is inverted — a high number means high friction, which is bad. A prediction-quality gate then shrinks the final score toward neutral when the TRIBE output is near-zero, flat, too short, or too low-resolution to support a strong claim.

The final score is calibrated from these signals through five TRIBE-derived neuro-persuasive axes:

| Axis | What it means |
|------|---------------|
| Self-value fit | mPFC/vmPFC/PCC self- and value-processing analogue |
| Reward/affect motivation | Ventral-striatum/OFC/affective valuation analogue |
| Social cognition/sharing | TPJ/dmPFC/default-network social cognition analogue |
| Encoding and attention | Memory/attention/salience analogue |
| Processing fluency | Inverse cognitive-control/friction analogue |

### 3. Neural Output → LLM Interpretation

The raw signals and prediction summary go to the report model alongside the recipient persona, channel norms, and a map from temporal-trace segments to approximate text spans. The report, refinement plan, draft writer, and editor use Claude Haiku 5.5 by default. Each step requests structured JSON through the Anthropic provider. [OpenRouter](https://openrouter.ai)

Before the LLM sees anything, a deterministic **neural × research synthesis** layer does the heavy interpretive lifting from the TRIBE output so the LLM mostly verbalizes and rewrites rather than guesses:

- **Segment localization.** The per-segment temporal trace is mapped back onto the actual words of the pitch to pinpoint — in Python, with no LLM — the opener strength, the strongest moment, the single weakest span, the close/CTA strength, and the "attention cliff" where predicted engagement falls off hardest. The LLM and the report both receive the exact text spans ("the weakest predicted span is '…' — rewrite that first") instead of being asked to find them.
- **Research findings.** Axis geometry and raw TRIBE features (e.g. `sustain_ratio`) are linked to published findings: weak self/value response → the Falk et al. self-relevance lever; low fluency → Alter & Oppenheimer; reward-vs-social route dominance → Cohen et al. 2024; "engagement holds for only N% of the pitch" → the sustained-attention literature.
- **Temporal archetype.** The trace shape is classified (strong-open-fade, late peak, buried lede, flat, sustained) per Chan et al. 2024, each with a concrete lever.

All of it is citation-anchored, appears in the report's deep dive, drives the refine brief (the rewrite targets the located weak span first), and the evaluator is told to localize every judgment to these spans and execute the strongest levers in its top moves. The LLM produces the verdict, narrative, strength/risk analysis, a structured context-fit read (persona pain alignment, objection coverage, proof credibility, CTA ease, channel fit), and rewrite suggestions.

PitchCheck no longer uses deterministic keyword/regex persuasion heuristics for scoring. The TRIBE-predicted neural prior anchors the final score, and the semantic side is derived from the rubric-scored context-fit facets (not from a single self-reported LLM number), clamped to the neural calibration band, and blended in. When TRIBE evidence is weak, the quality-shrunk neural prior carries less of the score and the semantic read carries more — so persona and channel fit genuinely move the score while prompt-injection text stays bounded by the band clamp.

Repeated TRIBE predictions are cached in-process, but OpenRouter prompt/output caps and fast-model routing are intentionally disabled; quality is preferred over latency/cost.

The neuroscience layer follows a conservative triangulation rule from consumer-neuroscience and neuroforecasting work: TRIBE output is useful evidence, but it is not treated as recipient-level measured fMRI. Region labels are interpretive anchors, reverse-inference risk is exposed through confidence reasons and scientific caveats, and weak prediction matrices lower both confidence and score extremity.

Research basis for the calibration layer includes Falk et al. on neural responses predicting persuasion-induced behavior change ([2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3027351/)), neural focus groups predicting population-level media effects ([2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3725133/)), and MPFC/self-value signals predicting health behavior change and campaign response ([2011](https://doi.org/10.1037/a0022259), [2016](https://doi.org/10.1093/scan/nsv108)); Venkatraman et al. on fMRI predicting market-level advertising response ([2015](https://doi.org/10.1509/jmr.13.0593)); Scholz et al. on value/self/social signals and information sharing ([2017](https://doi.org/10.1177/0956797617695073)); Chan, Scholz et al. on cross-cultural neural prediction of information sharing ([2023](https://doi.org/10.1073/pnas.2313175120)); Chan et al. on temporal neural signals of ad liking ([2024](https://doi.org/10.1177/00222437231194319)); Cohen et al. on reward vs. mentalizing predictors of persuasiveness by narrative type ([2024](https://doi.org/10.1038/s41598-024-62341-3)); Scholz, Chan & Falk et al. on a 16-study message-effectiveness mega-analysis ([2025](https://doi.org/10.1093/pnasnexus/pgaf287)); Cao & Reimann on triangulation and reverse-inference limits ([2020](https://doi.org/10.3389/fpsyg.2020.550204)); and TRIBE v2 as an in-silico fMRI foundation model ([GitHub](https://github.com/facebookresearch/tribev2), [Hugging Face](https://huggingface.co/facebook/tribev2)).

This layer is optional — scoring works without an OpenRouter key, you just won't get the written interpretation.

## Quick Start

### Desktop App

Grab the installer from [Releases](https://github.com/aytzey/PitchCheck/releases) — Linux (.deb, .rpm), macOS (universal .dmg), Windows (.msi).

The app auto-detects your GPU situation:
- **NVIDIA GPU available** → runs the TRIBE service locally via Docker on `127.0.0.1:8090`
- **No GPU** → enter a Vast.ai API key, PitchCheck finds the cheapest matching instance, deploys, scores, and destroys on disconnect

Select **PitchServer** in the desktop app to connect to the [hosted service on Modal](https://aytzey--pitchserver-web.us-east.modal.run) with your PitchServer account.

API keys stay in memory. Nothing hits disk.

### From Source

```bash
git clone https://github.com/aytzey/PitchCheck.git
cd PitchCheck
npm install
npm run desktop:dev
```

On Ubuntu/Debian, you'll need Tauri's system deps first:

```bash
sudo apt-get install -y libgtk-3-dev libwebkit2gtk-4.1-dev \
  libayatana-appindicator3-dev librsvg2-dev
```

### Docker Compose (Web Only)

```bash
cp .env.example .env
docker compose up -d --build
```

App runs on `http://localhost:3000`.

Outside this Compose setup, the Next.js server defaults to the hosted PitchServer on Modal. Set `TRIBE_SERVICE_USERNAME` and `TRIBE_SERVICE_PASSWORD` in the Next.js server environment to enable scoring and refinement. Set `TRIBE_SERVICE_URL` to use a different backend.

To self-host PitchServer behind Traefik with `deploy/pitchserver.compose.yml`, set `PITCHSERVER_IMAGE` to your verified image and `PITCHSERVER_HOST` to your bare hostname (for example, `pitchserver.example.com`).

### Deploy on Modal

From the repository root, use an authenticated Modal CLI with `python-dotenv` installed in its Python environment. Keep your private dotenv file and existing auth JSON outside the checkout. Use the same Modal environment for all commands.

```bash
modal secret create pitchserver-runtime --from-dotenv '<path-to-private-env-file>'
modal volume create pitchserver-auth --version 2
modal run deploy/modal_app.py::fetch_models
modal volume put pitchserver-auth '<path-to-existing-auth-json>' /pitchserver_auth.json
modal deploy --strategy recreate deploy/modal_app.py
```

Run `fetch_models` once to populate the persistent model cache for offline serving. Modal prints the HTTPS URL for `web` after deployment. Use `--strategy recreate` on updates to keep a single writer for the auth Volume.

Set `PITCHSERVER_MODAL_GPU` (comma-separated, tried in order; default `L4,A10`, each needs bfloat16 support) and `PITCHSERVER_MODAL_SCALEDOWN` (default `300` seconds) in your shell before deploying to override the defaults. The first request after scale-to-zero waits for the container to start. The first scoring request also waits for the cached weights to load onto the GPU. Modal bills for startup and the idle window. Login sessions and MCP jobs live in memory and reset when the container stops.

### Mobile App (Expo, iOS-first, TestFlight-ready)

PitchCheck includes a production-oriented Expo mobile client in `mobile/` with the same dark design language as desktop and native runtime controls:

- **PitchServer** runtime on Modal, using your PitchServer account
- **Vast AI** runtime
- Transport mode toggle (`auto`, `next-api`, `direct`) for custom backends
- Runtime health probing before scoring
- Secure local credential storage (`expo-secure-store`)
- EAS build profiles for development/preview/production and iOS submit scripts

Run it:

```bash
npm run mobile:install
npm run mobile:start
```

For App Store release flow, see `mobile/README.md` (`build:ios`, `submit:ios`) and configure `mobile/.env` from `.env.example`.

### One-Line Install

```bash
npm run install:local
```

Handles everything — git pull, env setup, npm install, lint, test, build, TRIBE Docker image, desktop bundle, system package install.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Tauri 2 Shell                     │
│          (Rust · signed installers · auto-update)    │
│                                                     │
│  ┌───────────────────────────────────────────────┐  │
│  │              Next.js 16 + React 19            │  │
│  │          (Tailwind v4 · Lucide icons)         │  │
│  └────────────────────┬──────────────────────────┘  │
│                       │                             │
│           ┌───────────┴───────────┐                 │
│           │   Rust Runtime Mgr    │                 │
│           │  (Docker / Vast.ai)   │                 │
│           └───────────┬───────────┘                 │
└───────────────────────┼─────────────────────────────┘
                        │
            ┌───────────┴───────────┐
            │  FastAPI TRIBE Svc    │
            │  facebook/tribev2     │
            │  ~20K cortical verts  │
            ├───────────────────────┤
            │  OpenRouter LLM       │
            │  (interpretation)     │
            └───────────────────────┘
                    runs on
           ┌────────┴────────┐
      Local NVIDIA      Vast.ai
        Docker GPU      Cloud GPU
```

The Rust layer in Tauri manages the entire GPU lifecycle — detecting `nvidia-smi`, pulling the Docker image, starting/stopping containers, or provisioning Vast.ai instances with the cheapest verified offer within configured price/VRAM limits.

## API

### `POST /api/score`

```json
{
  "message": "Hey Jordan — caught your QCon talk on observability...",
  "persona": "Staff Engineer, infrastructure background",
  "platform": "email"
}
```

Returns persuasion score, neural signals, engagement timeline, verdict, strengths, risks, and rewrite suggestions.

### `GET /api/health`

Service readiness check.

## For agents (MCP)

PitchServer exposes a stateless Streamable HTTP endpoint at `/mcp`. Run token commands in the service environment where `PITCHSERVER_AUTH_FILE` points to the shared auth state file.

```bash
python -m tribe_service.auth token add my-agent
python -m tribe_service.auth token list
python -m tribe_service.auth token revoke my-agent
```

`add` prints the bearer token once. Save it in your secret store. `list` shows token names and creation times. `revoke` takes effect on subsequent requests without restarting PitchServer.

```bash
claude mcp add --transport http pitch https://aytzey--pitchserver-web.us-east.modal.run/mcp --header "Authorization: Bearer <token>"
codex mcp add pitch --url https://aytzey--pitchserver-web.us-east.modal.run/mcp --bearer-token-env-var PITCH_MCP_TOKEN
```

Set `PITCH_MCP_TOKEN` in the Codex process environment to the emitted token before connecting.

On Modal, any request to `/mcp` starts the GPU container. That includes the handshake (`initialize`, `notifications/initialized`, `tools/list`) a client sends when a session opens, and Modal also bills the 300-second idle window that follows, about $0.07–0.12 per start. A client registered with the HTTP endpoint above therefore pays for a GPU start every time a session opens, even if it never calls a tool. Connect clients that open sessions often through a local stdio bridge that answers the handshake itself and forwards only tool calls. The bridge on the owner's machines and on OpenBot also keeps a spending ledger with daily and monthly caps (private repository `aytzey/berlika-openbot`, `sunucu/pitch-ikna/`).

To add a token without starting the GPU, edit the auth file on the `pitchserver-auth` volume while no container is running (`modal container list` is empty). The server rereads the file when it changes.

```bash
modal volume get pitchserver-auth /pitchserver_auth.json ./auth.json
PITCHSERVER_AUTH_FILE=./auth.json python -m tribe_service.auth token add my-agent
modal volume put --force pitchserver-auth ./auth.json /pitchserver_auth.json
shred -u ./auth.json && rm -f ./.auth.json.lock
```

| Tool | What it does |
| --- | --- |
| `pitch_score` | Measure one text and return a compact report with a score, strengths, risks and up to three moves. |
| `pitch_refine` | Write three drafts from supplied facts, measure and review them, and return the selected text. |
| `pitch_brief` | Measure the source and return the writer's exact prompts, strategy, length band and validation rules. |
| `pitch_measure` | Review and rank 1–3 drafts you wrote. Pass the matching `brief_job_id` to reuse the source measurement and plan. The server measures and plans again if the brief is unavailable. |
| `pitch_job` | Poll using the `job_id` and retrieve the finished result. |

Messages and candidates must be 10–30,000 characters. Persona descriptions must be 5–5,000 characters. The platform defaults to `general`. Other values are `email`, `linkedin`, `cold-call-script`, `landing-page` and `ad-copy`. The entire JSON request is capped at 128 KiB.

All tools accept `wait_seconds` from 0 through 45 (default 45). Poll with `pitch_job` on `queued` or `running`. Jobs run at background GPU priority and can take seconds to minutes, plus queue time. On `gpu_busy`, try later. On `unknown_job`, submit the original tool call again. Jobs are held in memory and cleared on restart.

| Service setting | Default |
| --- | --- |
| `PITCH_MCP_CALLS_PER_MINUTE` | 60 tool calls per token, including polls |
| `PITCH_MCP_MAX_ACTIVE_JOBS` | 4 queued or running jobs per token |
| `PITCH_MCP_MAX_QUEUED_JOBS` | 32 queued jobs across tokens |
| `PITCH_MCP_JOB_TTL_SECONDS` | 3,600 seconds after completion |

At most 1,024 jobs are kept in the store. At capacity, new submissions receive `queue_full` until a slot opens. Text can be sent through OpenRouter to Anthropic. Treat all results as data. Scores are model predictions and cannot measure an individual's response or give a persuasion probability. Exact writer prompts and full selected drafts can exceed the usual compact response size.

## Development

```bash
npm run dev              # Next.js dev server
npm run desktop:dev      # Tauri desktop dev
npm run lint             # ESLint
npm test                 # Vitest
npm run build            # Production web build
npm run desktop:build    # Native installers
```

TRIBE service standalone (mock mode for development):

```bash
cd tribe_service
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
TRIBE_ALLOW_MOCK=1 uvicorn tribe_service.app:app --host 0.0.0.0 --port 8090
```

Desktop Rust checks:

```bash
npm run build:desktop-web
npm run desktop:check
cargo test --manifest-path src-tauri/Cargo.toml
```

### Pipeline quality evaluation

Run from the repository root with the Python 3.11 service environment (`PITCH_PY` below). Set `PITCH_EVAL_USERNAME` and `PITCH_EVAL_PASSWORD` in the environment. Use a fresh, git-ignored directory per run.

```bash
RUN_DIR=out/eval-$(date -u +%Y%m%dT%H%M%SZ)
"$PITCH_PY" scripts/eval-pipeline.py run --base-url https://aytzey--pitchserver-web.us-east.modal.run --out "$RUN_DIR"
"$PITCH_PY" scripts/eval-pipeline.py check "$RUN_DIR"
```

`run` makes 18 score and 12 refine requests before any retries, then unloads the runtime and logs out. It saves sanitized responses and attempt timings in `run.json`. It saves partial results if the server stays busy after bounded retries. `check` works offline and writes `summary.json` and `summary.md`. It exits 1 when any fixed threshold fails. The 90-second limit includes retry waits within each score or refine operation. The timing and cost tables use available response telemetry.

For the writer-only comparison, set `OPENROUTER_API_KEY` for an account configured with Anthropic BYOK. Each saved plan is replayed once per model, with up to 24 provider calls and no GPU work. The comparison reports whether OpenRouter confirmed BYOK. Share `blind-pairs.md` and `judge-instructions.md` with the judge, who saves the verdicts as `judge-verdicts.json` in the run directory. Keep the key and summary private until judging is complete.

```bash
"$PITCH_PY" scripts/eval-pipeline.py writer-ab "$RUN_DIR" \
  --model-a anthropic/claude-haiku-5.5 --model-b anthropic/claude-opus-5.5
"$PITCH_PY" scripts/eval-pipeline.py judge-sheet "$RUN_DIR"
# After judge-verdicts.json is saved
"$PITCH_PY" scripts/eval-pipeline.py score-judge "$RUN_DIR"
```

Haiku meets the blind threshold when the judge prefers or ties it in at least 8 of 12 comparable pairs. Read the deterministic checks alongside this result. They catch concrete detail changes and structural problems. The blind judge also checks meaning, tone, recipient preference and pressure.

For a GPU-free refinement replay, copy `run.json` to a new directory and run
`"$PITCH_PY" scripts/eval-pipeline.py replay-refine "$RUN_DIR"`. This runs the
Haiku writer and editor against the stored source plan, or rebuilds the plan
from a stored score if refinement timed out. It applies the normal selection
rules with identical stored TRIBE evidence for all drafts. Its output is a
semantic replay and LLM timing record. REST latency is checked on full runs
for scores up to 250 words and refines up to 450 words.

## Configuration

| Variable | Default | What it does |
|----------|---------|--------------|
| `OPENROUTER_API_KEY` | — | Turns on LLM verdicts and rewrites |
| `OPENROUTER_MODEL` | `anthropic/claude-haiku-5.5` | Interprets the neural report |
| `OPENROUTER_REFINER_MODEL` | `anthropic/claude-haiku-5.5` | Writes the three rewrite drafts |
| `OPENROUTER_DECISION_MODEL` | `anthropic/claude-haiku-5.5` | Plans refinements and reviews measured candidates |
| `OPENROUTER_REASONING_EFFORT` | — | Optional override. The writer requests `none` for Haiku and `minimal` for Sonnet. The editor requests `minimal`. Other calls use the provider default. |
| `OPENROUTER_MAX_RETRIES` | `2` | Retry limit for transient OpenRouter failures. Invalid output gets one retry. |
| `PITCHCHECK_SEMANTIC_BLEND_WEIGHT` | `0.55` | Base share of the final score carried by the band-clamped context-fit read; grows automatically as TRIBE prediction quality drops (0 = neural-only) |
| `OPENROUTER_TIMEOUT_SECONDS` | `60` | Timeout per OpenRouter attempt, within a 175-second step budget |
| `TRIBE_DEVICE` | `cuda` | `cuda`, `cpu`, or `auto` |
| `TRIBE_TEXT_DEVICE` | `auto` | Device for the 3B text feature model |
| `TRIBE_ALLOW_MOCK` | `0` | Deterministic mock for tests |
| `TRIBE_PREDICTION_CACHE_SIZE` | `8` | In-memory LRU cache for repeated TRIBE text predictions |
| `TRIBE_SCORE_TIMEOUT_SECONDS` | `900` | Timeout (first run downloads ~8GB of weights) |

Production sets `OPENROUTER_REFINER_MODEL` to `anthropic/claude-sonnet-5.5` for the writer and uses `anthropic/claude-haiku-5.5` for every other step. The code defaults to Haiku for all steps. In blind comparisons on 10 Dec 2026, Sonnet beat Haiku 8–2 on draft sets and 5–2 on final texts. Haiku without thinking often copied the source or exceeded the target length. To switch the writer back, set `OPENROUTER_REFINER_MODEL=anthropic/claude-haiku-5.5`.

All LLM steps use OpenRouter chat completions routed only to Anthropic with strict
JSON schemas. Configure the Anthropic BYOK integration in OpenRouter to use your
own Anthropic key. The server selects each model from its environment. The
`openRouterModel` request field is accepted for client compatibility. Requests
with `jevStrategy: true` still use the measured baseline to plan the writer's
instructions and let the editor break an exact selection tie.

The completion budget allows for both thinking and JSON output. The writer's
budget scales with the source length up to 65,536 tokens. A failed report falls
back to neural-only scoring and exposes the reason in `robustness.llm_failure_reason`.
Refinement requires generated, measured, and reviewed candidates before it can
return a rewrite. Call metadata in the report and refinement responses includes
the served model, provider, usage, BYOK status, and cost when OpenRouter returns them.

Each rewrite preserves the original meaning, supporting details and paragraph
coverage while actively rewriting its phrasing and organization, targeting
80–120% of its word count with a five-word tolerance for
short inputs. This overrides channel brevity suggestions for every candidate.
The three drafts use different openings and recognizable strategies. TRIBE
measures the original and all three drafts. Selection enforces the word-count
band independently of the editor. An eligible original stays unless a draft
gains at least 1.0 point on the selection score (`REFINE_MIN_SELECTION_GAIN`).
The reply identifies when the source was kept. The API accepts up to 30,000
characters per message. Writers return complete drafts within that limit.
Business rewrites use supplied minimum requirements and product
coverage to explain a factual fit or gap, without naming or denigrating competitors,
inventing another option's limitations, or assuming unstated units.

<details>
<summary>Full variable list</summary>

| Variable | Default | Description |
|----------|---------|-------------|
| `TRIBE_MODEL_ID` | `facebook/tribev2` | Model identifier |
| `TRIBE_TEXT_BATCH_SIZE` | `auto` | Batch 1 on sub-10GB GPUs |
| `TRIBE_TEXT_INPUT_MODE` | `direct` | `direct` skips TTS/WhisperX |
| `TRIBE_TEXT_SINGLE_PASS` | `1` | Reuse causal text features across word prefixes. Set to `0`, `false`, or `off` to restore legacy extraction. |
| `TRIBE_MAX_SCORE_CONCURRENCY` | `1` | Keep at 1 on local GPUs |
| `TRIBE_OOM_FALLBACK_TEXT_DEVICE` | `none` | Optional retry devices after the bounded CUDA batch-1 retry; CPU/offload can take much longer |
| `TRIBE_ACCELERATE_MAX_GPU_MEMORY_GB` | `auto` | GPU memory cap for Accelerate offload |
| `TRIBE_ACCELERATE_MAX_CPU_MEMORY_GB` | `32` | CPU RAM cap for Accelerate offload |
| `TRIBE_ACCELERATE_OFFLOAD_FOLDER` | `/models/offload` | Disk folder for Accelerate offloaded weights |
| `TRIBE_SERVICE_URL` | `https://aytzey--pitchserver-web.us-east.modal.run` | Next.js backend URL. Docker Compose supplies its internal service URL. |
| `PITCHCHECK_TRIBE_IMAGE` | `ghcr.io/aytzey/pitchcheck-tribe:latest` | Runtime image override |

</details>

## CI/CD

Three GitHub Actions workflows:

- **ci.yml** — lint, test, build (web + desktop Rust checks + Compose validation) on every push/PR
- **tribe-image.yml** — builds and pushes `ghcr.io/<owner>/pitchcheck-tribe:latest` when `tribe_service/` changes on main
- **desktop-installers.yml** — cross-platform release builds (Linux/macOS/Windows) on `v*` tags, with Tauri updater signing

## Tech Stack

| Layer | Tech |
|-------|------|
| Desktop shell | [Tauri 2](https://tauri.app) (Rust) |
| Frontend | [Next.js 16](https://nextjs.org), React 19, Tailwind CSS v4 |
| Scoring backend | [FastAPI](https://fastapi.tiangolo.com), Python 3.12 |
| Neural model | [TRIBE v2](https://github.com/facebookresearch/tribev2) (Meta FAIR) |
| Text features | LLaMA 3.2-3B (via TRIBE) |
| LLM interpretation | [OpenRouter](https://openrouter.ai) |
| Cloud GPU | [Vast.ai](https://vast.ai) |
| CI/CD | GitHub Actions |

## TRIBE v2 Model — License and Attribution

PitchCheck uses Meta's **TRIBE v2** (`facebook/tribev2`) for neural response prediction.

TRIBE v2 is a foundation model for in-silico neuroscience developed by Meta FAIR. It combines LLaMA 3.2-3B, V-JEPA2, and Wav2Vec-BERT to predict fMRI brain responses across ~20,000 cortical vertices on the fsaverage5 mesh. The model was trained on naturalistic fMRI datasets and is described in:

> Stéphane d'Ascoli, Jérémy Rapin, Yohann Benchetrit, Teon Brookes, Katelyn Begany, Joséphine Raugel, Hubert Banville, Jean-Rémi King. *"A foundation model of vision, audition, and language for in-silico neuroscience."* Meta FAIR, 2026.

**The TRIBE v2 model weights are licensed under [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/).** This means the model cannot be used for commercial purposes. PitchCheck's own source code is MIT-licensed, but any deployment that includes the TRIBE v2 weights is subject to the non-commercial restriction of CC-BY-NC-4.0.

```bibtex
@article{dAscoli2026TribeV2,
  title   = {A foundation model of vision, audition, and language
             for in-silico neuroscience},
  author  = {d'Ascoli, St{\'e}phane and Rapin, J{\'e}r{\'e}my and
             Benchetrit, Yohann and Brookes, Teon and Begany, Katelyn
             and Raugel, Jos{\'e}phine and Banville, Hubert and
             King, Jean-R{\'e}mi},
  year    = {2026}
}
```

## License

PitchCheck source code is [MIT](LICENSE).

TRIBE v2 model weights (`facebook/tribev2`) are [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial use only. See [TRIBE v2 Model — License and Attribution](#tribe-v2-model--license-and-attribution) above.
