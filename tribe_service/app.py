"""PitchScore FastAPI application."""
from __future__ import annotations

import logging
import os
import asyncio
import contextlib
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from tribe_service.schemas import (
    AuthChangePasswordRequest,
    AuthLoginRequest,
    PitchRefineRequest,
    PitchRefineResponse,
    PitchScoreRequest,
    PitchScoreReport,
    BreakdownSection,
    FmriOutput,
    NeuralSignal,
    RewriteSuggestion,
    TopMove,
)
from tribe_service.engine import (
    score_text,
    analyze_predictions,
    count_words,
    cuda_reserved_gb,
    is_model_loaded,
    is_text_model_loaded,
    load_runtime_models,
    runtime_config,
    unload_model,
    PERSUASION_SIGNAL_LABELS,
    TRIBE_DEVICE,
    TRIBE_MODEL_ID,
    TRIBE_TEXT_INPUT_MODE,
    TRIBE_ALLOW_MOCK,
    _resolve_device,
)
from tribe_service.gpu_arbiter import (
    GpuArbiter,
    ScoreQueueTimeoutError,
    ScoreRunTimeoutError,
    TRIBE_IDLE_UNLOAD_SECONDS,
    TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS,
    await_worker,
    log_worker_error,
    read_nvidia_smi,
)
from tribe_service.llm_layer import (
    interpret_persuasion,
    refine_pitch_message,
    select_tribe_refinement,
    _augment_persuasion_evidence,
    _openrouter_enabled,
    plan_tribe_refinement,
    OPENROUTER_ENABLED,
)
from tribe_service.persuasion_features import calibration_quality_weight, evidence_score_from_analysis, neuro_axes_from_analysis
from tribe_service.auth import (
    AUTH_STORE,
    AuthConfigurationError,
    InvalidCredentialUpdateError,
    InvalidCredentialsError,
)
from tribe_service.errors import PitchError
from tribe_service.mcp import MAX_BODY_BYTES as MCP_MAX_BODY_BYTES, Job, McpAuthMiddleware, McpJobs, router as mcp_router

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        return max(minimum, float(os.getenv(name, str(default))))
    except ValueError:
        return default


TRIBE_SCORE_TIMEOUT_SECONDS = _env_float("TRIBE_SCORE_TIMEOUT_SECONDS", 900.0, 1.0)
TRIBE_MAX_LLM_CONCURRENCY = _env_int("TRIBE_MAX_LLM_CONCURRENCY", 2, 1)
TRIBE_LLM_TIMEOUT_SECONDS = _env_float("TRIBE_LLM_TIMEOUT_SECONDS", 180.0, 1.0)
MAX_REQUEST_BODY_BYTES = _env_int("PITCHCHECK_MAX_REQUEST_BODY_BYTES", 128 * 1024, 1024)

_llm_lock = asyncio.Semaphore(TRIBE_MAX_LLM_CONCURRENCY)
_worker_tasks: set[asyncio.Task] = set()
_bearer = HTTPBearer(auto_error=False)


def _read_service_gpu():
    if TRIBE_ALLOW_MOCK or TRIBE_DEVICE not in {"auto", "cuda"}:
        return None
    reading = read_nvidia_smi()
    return reading if _resolve_device() == "cuda" else None


gpu_arbiter = GpuArbiter(
    reader=_read_service_gpu, is_loaded=is_model_loaded,
    reserved_gb=cuda_reserved_gb, unload_model=unload_model,
)


class RequestBodyLimitMiddleware:
    """Bound JSON bodies before FastAPI buffers or validates them, including chunked requests."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        body = bytearray()
        limit = min(MAX_REQUEST_BODY_BYTES, MCP_MAX_BODY_BYTES) if scope.get("state", {}).get("mcp_owner") else MAX_REQUEST_BODY_BYTES
        try:
            async with asyncio.timeout(15):
                while True:
                    event = await receive()
                    if event["type"] == "http.disconnect":
                        return
                    chunk = event.get("body", b"")
                    if len(body) + len(chunk) > limit:
                        return await JSONResponse({"detail": "Request body too large."}, 413)(scope, receive, send)
                    body.extend(chunk)
                    if not event.get("more_body", False):
                        break
        except TimeoutError:
            return await JSONResponse({"detail": "Request body timed out."}, 408)(scope, receive, send)

        delivered = False

        async def buffered_receive():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, buffered_receive, send)


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    LOGGER.info(
        "PitchScore TRIBE service starting - model=%s device=%s openrouter=%s auth=%s idle_unload=%ss",
        TRIBE_MODEL_ID,
        TRIBE_DEVICE,
        OPENROUTER_ENABLED,
        AUTH_STORE.status(),
        TRIBE_IDLE_UNLOAD_SECONDS,
    )
    monitor = asyncio.create_task(gpu_arbiter.monitor())
    try:
        yield
    finally:
        await mcp_jobs.close()
        monitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor
        if _worker_tasks:
            await asyncio.gather(*tuple(_worker_tasks), return_exceptions=True)
        await gpu_arbiter.drain()
        await gpu_arbiter.unload("shutdown")


app = FastAPI(
    title="PitchScore TRIBE Service",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)
app.add_middleware(RequestBodyLimitMiddleware)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://pitch.machinity.ai",
        "https://www.pitch.machinity.ai",
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.add_middleware(McpAuthMiddleware, verify=lambda token: AUTH_STORE.verify_agent_token(token))


def _auth_error(error: Exception) -> HTTPException:
    if isinstance(error, AuthConfigurationError):
        return HTTPException(status_code=503, detail=str(error))
    if isinstance(error, InvalidCredentialUpdateError):
        return HTTPException(status_code=400, detail=str(error))
    if isinstance(error, InvalidCredentialsError):
        return HTTPException(status_code=401, detail=str(error))
    return HTTPException(status_code=500, detail="Authentication failed.")


def _token_from_credentials(credentials: HTTPAuthorizationCredentials | None) -> str | None:
    return credentials.credentials if credentials else None


def _pipeline_status() -> dict:
    return {
        "model_loaded": is_model_loaded(),
        "text_model_loaded": is_text_model_loaded(),
        "active_scores": gpu_arbiter.active_scores,
        "idle_for_seconds": round(gpu_arbiter.idle_seconds, 3),
        "idle_unload_seconds": TRIBE_IDLE_UNLOAD_SECONDS,
    }


async def _run_with_backpressure(function, *args, lock, timeout, **kwargs):
    try:
        await asyncio.wait_for(lock.acquire(), timeout=TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS)
    except TimeoutError as exc:
        raise ScoreQueueTimeoutError from exc

    async def run_worker():
        try:
            return await run_in_threadpool(function, *args, **kwargs)
        finally:
            lock.release()

    task = asyncio.create_task(run_worker())
    _worker_tasks.add(task)
    task.add_done_callback(_worker_tasks.discard)
    return await await_worker(task, timeout)


async def _run_interactive(function, *args, words: int, loading: bool = False):
    return await gpu_arbiter.run(
        function, *args, priority="interactive", words=words, loading=loading,
        queue_timeout=TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS, timeout=TRIBE_SCORE_TIMEOUT_SECONDS,
    )


async def _score_text_with_backpressure(message: str):
    return await _run_interactive(score_text, message, words=count_words(message))


def _service_error(exc: Exception, *, detail: str, status: int, queue_detail: str, timeout_detail: str):
    reason = exc.reason if isinstance(exc, PitchError) else "internal_error"
    if reason == "queue_timeout":
        status, detail = 429, queue_detail
    elif reason == "timeout":
        status, detail = 504, timeout_detail
    elif reason == "gpu_busy":
        status, detail = 503, "The GPU is busy. Try again shortly."
    elif reason == "gpu_oom":
        status, detail = 503, "The GPU ran out of memory. Try again shortly."
    elif isinstance(exc, RuntimeError) and "API key is missing" in str(exc):
        status, detail, reason = 503, "OpenRouter API key is missing.", "llm_unavailable"
    elif reason.startswith("llm_"):
        status, detail = 502, "The language model could not complete the request."
    elif reason == "validation_rejected":
        status, detail = 422, "The result did not pass validation."
    else:
        reason = "internal_error"
    headers = {"Retry-After": "5"} if reason in {"queue_timeout", "gpu_busy", "gpu_oom"} else None
    gpu_arbiter.record_reason(reason)
    log_worker_error(exc, reason)
    return JSONResponse({"detail": detail, "reason": reason}, status_code=status, headers=headers)


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    try:
        return AUTH_STORE.verify_token(_token_from_credentials(credentials))
    except Exception as error:
        raise _auth_error(error) from error


@app.get("/health")
async def health():
    return {
        "ok": True,
        "service": "pitchscore-tribe",
        "auth": AUTH_STORE.status(),
        "model_id": TRIBE_MODEL_ID,
        "device": TRIBE_DEVICE,
        "model_loaded": is_model_loaded(),
        "pipeline": _pipeline_status(),
        "runtime": runtime_config(),
        "max_score_concurrency": 1,
        "gpu": gpu_arbiter.status(),
        "score_queue_timeout_seconds": TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS,
        "openrouter_enabled": OPENROUTER_ENABLED,
    }


@app.post("/auth/login")
def auth_login(request: AuthLoginRequest):
    try:
        return AUTH_STORE.login(request.username, request.password)
    except Exception as error:
        raise _auth_error(error) from error


@app.post("/auth/change-password")
def auth_change_password(
    request: AuthChangePasswordRequest,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
):
    try:
        return AUTH_STORE.change_credentials(
            token=_token_from_credentials(credentials),
            current_password=request.current_password,
            new_username=request.new_username,
            new_password=request.new_password,
        )
    except Exception as error:
        raise _auth_error(error) from error


@app.post("/auth/logout")
def auth_logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    _: str = Depends(require_auth),
):
    AUTH_STORE.logout(_token_from_credentials(credentials))
    return {"ok": True}


async def _interpret_scored_pitch(predictions, message: str, persona: str, platform: str,
                                  openrouter_model: str | None = None):
    raw_features, fmri_data, neural_signals = await run_in_threadpool(
        analyze_predictions, predictions, text_input_mode=TRIBE_TEXT_INPUT_MODE,
    )
    llm_result = await _run_with_backpressure(
        interpret_persuasion,
        lock=_llm_lock, timeout=TRIBE_LLM_TIMEOUT_SECONDS,
        message=message, persona=persona, platform=platform,
        neural_signals=neural_signals, raw_features=raw_features, fmri_summary=fmri_data,
        openrouter_model=openrouter_model,
    )
    return llm_result, fmri_data, neural_signals


@app.post("/score")
async def score_pitch(request: PitchScoreRequest, _: str = Depends(require_auth)):
    """Score a sales pitch for persuasion effectiveness against a target persona."""
    try:
        predictions = await _score_text_with_backpressure(request.message)
        llm_result, fmri_data, neural_signals = await _interpret_scored_pitch(
            predictions, request.message, request.persona, request.platform, request.open_router_model,
        )

        breakdown = [
            BreakdownSection(
                key=b["key"],
                label=b["label"],
                score=max(0, min(100, float(b["score"]))),
                explanation=b.get("explanation", ""),
            )
            for b in llm_result.get("breakdown", [])
        ]

        neural_signal_list = [
            NeuralSignal(
                key=k,
                label=PERSUASION_SIGNAL_LABELS.get(k, k),
                score=round(v, 1),
                direction="up" if v >= 60 else "down" if v < 40 else "neutral",
            )
            for k, v in neural_signals.items()
        ]

        rewrite_suggestions = [
            RewriteSuggestion(
                title=r.get("title", ""),
                before=r.get("before", ""),
                after=r.get("after", ""),
                why=r.get("why", ""),
            )
            for r in llm_result.get("rewrite_suggestions", [])
        ]

        top_moves = [
            TopMove(
                priority=min(3, max(1, int(m.get("priority", i + 1)))),
                title=str(m.get("title", "")),
                do=str(m.get("do", "")),
                because=str(m.get("because", "")),
                principle=str(m.get("principle", "")),
            )
            for i, m in enumerate(llm_result.get("top_moves", [])[:3])
            if isinstance(m, dict) and m.get("title") and m.get("do")
        ]

        report = PitchScoreReport(
            persuasion_score=max(0, min(100, float(llm_result.get("persuasion_score", 50)))),
            verdict=llm_result.get("verdict", "Analysis complete"),
            narrative=llm_result.get("narrative", ""),
            breakdown=breakdown,
            neural_signals=neural_signal_list,
            strengths=llm_result.get("strengths", [])[:3],
            risks=llm_result.get("risks", [])[:3],
            rewrite_suggestions=rewrite_suggestions,
            persona_summary=llm_result.get("persona_summary", request.persona),
            top_moves=top_moves,
            context_fit=llm_result.get("context_fit"),
            fmri_output=FmriOutput(**fmri_data),
            persuasion_evidence=llm_result.get("persuasion_evidence"),
            robustness=llm_result.get("robustness"),
            platform=request.platform,
            scored_at=datetime.now(timezone.utc).isoformat(),
        )

        return {"report": report.model_dump()}

    except Exception as exc:
        return _service_error(
            exc, status=500,
            detail="Scoring failed while running TRIBE. Check service logs for the internal error code.",
            queue_detail="Scoring service is busy. Try again shortly or increase TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS.",
            timeout_detail="Scoring timed out while processing the request. "
                           "Try again shortly, use a shorter message, or reconnect the runtime.",
        )


def _measure_refine_text(text: str, persona: str, platform: str, measurement_id: str) -> dict:
    return _summarize_refine_text(score_text(text), text, persona, platform, measurement_id)


def _summarize_refine_text(predictions, text: str, persona: str, platform: str, measurement_id: str) -> dict:
    raw, fmri, signals = analyze_predictions(predictions, text_input_mode=TRIBE_TEXT_INPUT_MODE)
    evidence = _augment_persuasion_evidence(text, persona, platform, raw, fmri)
    return {
        "id": measurement_id, "message": text,
        "model_id": TRIBE_MODEL_ID, "mode": "mock" if TRIBE_ALLOW_MOCK else "model",
        "neural_score": round(evidence_score_from_analysis(signals, evidence), 3),
        "quality_weight": float((fmri.get("empirical_evidence") or {}).get("quality_weight", 0)),
        "neural_signals": signals, "neuro_axes": neuro_axes_from_analysis(signals, evidence),
        "voxel_count": fmri["voxel_count"], "segments": fmri["segments"],
        "temporal_trace": fmri.get("temporal_trace", []),
        "temporal_trace_basis": fmri.get("temporal_trace_basis", "unknown"),
        "text_feature_model": fmri.get("text_feature_model"),
        "expected_text_feature_model": fmri.get("expected_text_feature_model"),
        "text_feature_compatible": fmri.get("text_feature_compatible") is True,
        "response_features": {key: raw[key] for key in (
            "global_mean_abs", "global_peak_abs", "focus_ratio", "spatial_spread", "sustain_ratio", "arc_ratio",
        ) if key in raw},
        "empirical_evidence": fmri.get("empirical_evidence"),
        "segment_alignment": fmri.get("segment_alignment", []),
        "alignment_status": fmri.get("alignment_status", "model_segments_unavailable"),
        "runtime_provenance": fmri.get("runtime_provenance", {}),
    }


def _measure_refine_candidates(message: str, candidates: list[str], persona: str, platform: str,
                               baseline: dict | None = None) -> list[dict]:
    source = baseline if baseline is not None else _measure_refine_text(message, persona, platform, "original")
    return [source, *(
        _measure_refine_text(text, persona, platform, f"c{index}")
        for index, text in enumerate(candidates, start=1)
    )]


@app.post("/refine")
async def refine_pitch(request: PitchRefineRequest, _: str = Depends(require_auth)):
    """Generate drafts, measure each with TRIBE, then select a context-validated measured draft."""
    try:
        baseline = strategy = None
        if request.jev_strategy:
            if not _openrouter_enabled(request.open_router_model):
                raise RuntimeError("OpenRouter API key is missing.")
            baseline = (await _run_interactive(
                _measure_refine_candidates, request.message, [], request.persona, request.platform,
                words=count_words(request.message),
            ))[0]
            strategy = await _run_with_backpressure(
                plan_tribe_refinement, request.message, request.persona, request.platform, baseline,
                [item.model_dump() for item in request.clarification_answers],
                lock=_llm_lock, timeout=TRIBE_LLM_TIMEOUT_SECONDS,
            )
        result = await _run_with_backpressure(
            refine_pitch_message,
            lock=_llm_lock, timeout=TRIBE_LLM_TIMEOUT_SECONDS,
            message=request.message,
            persona=request.persona,
            platform=request.platform,
            suggestions=request.suggestions,
            clarification_answers=[item.model_dump() for item in request.clarification_answers],
            clarification_round=request.clarification_round,
            force_rewrite=request.force_rewrite,
            openrouter_model=request.open_router_model,
            **({"decision_strategy": strategy} if strategy is not None else {}),
        )
        if not result.get("needs_clarification"):
            candidates = result["candidates"]
            texts = candidates if baseline is not None else [request.message, *candidates]
            measurements = await _run_interactive(
                _measure_refine_candidates, request.message, candidates, request.persona, request.platform, baseline,
                words=max(map(count_words, texts), default=0),
            )
            result = await _run_with_backpressure(
                select_tribe_refinement, request.message, request.persona, request.platform,
                request.suggestions, result, measurements,
                [item.model_dump() for item in request.clarification_answers],
                include_validator_verdicts=True,
                lock=_llm_lock, timeout=TRIBE_LLM_TIMEOUT_SECONDS,
            )
        return PitchRefineResponse(**result).model_dump()
    except Exception as exc:
        return _service_error(
            exc, status=502 if isinstance(exc, RuntimeError) else 500,
            detail=("Refine candidates could not be measured and validated." if isinstance(exc, RuntimeError)
                    else "Refine failed while evaluating candidates."),
            queue_detail="Refine service is busy. Try again shortly.",
            timeout_detail="Refine service timed out.",
        )


@app.post("/runtime/load")
async def load_runtime(_: str = Depends(require_auth)):
    try:
        await _run_interactive(load_runtime_models, words=0, loading=True)
    except Exception as exc:
        return _service_error(
            exc, status=503, detail="Model could not be loaded within the available resources.",
            queue_detail="Runtime is busy. Try again shortly.",
            timeout_detail="Model loading is still running. Check runtime status.",
        )
    return {"ok": True, "pipeline": _pipeline_status(), "runtime": runtime_config()}


@app.post("/runtime/unload")
async def unload_runtime(_: str = Depends(require_auth)):
    return await gpu_arbiter.unload("requested")


async def _score_mcp_text(job: Job, text: str):
    job.transition("queued")
    return await gpu_arbiter.run(
        score_text, text, priority="background", words=count_words(text), timeout=TRIBE_SCORE_TIMEOUT_SECONDS,
        on_start=lambda: job.transition("running"), on_blocked=lambda: job.transition("queued", "gpu_busy"),
    )


async def _mcp_score(job: Job, message: str, persona: str, platform: str):
    predictions = await _score_mcp_text(job, message)
    job.models.update(tribe=TRIBE_MODEL_ID, mode="mock" if TRIBE_ALLOW_MOCK else "model")
    report, _, _ = await _interpret_scored_pitch(predictions, message, persona, platform)
    if model := (report.get("robustness") or {}).get("llm_model"):
        job.models["report"] = model
    return report


async def _mcp_measure(job: Job, text: str, persona: str, platform: str, measurement_id: str):
    predictions = await _score_mcp_text(job, text)
    return await run_in_threadpool(_summarize_refine_text, predictions, text, persona, platform, measurement_id)


async def _mcp_llm(function, *args, **kwargs):
    return await _run_with_backpressure(function, *args, lock=_llm_lock, timeout=TRIBE_LLM_TIMEOUT_SECONDS, **kwargs)


async def _unload_mcp_idle_gpu():
    if not gpu_arbiter.has_work:
        await gpu_arbiter.unload("idle_timeout")


mcp_jobs = McpJobs(score=_mcp_score, measure=_mcp_measure, llm=_mcp_llm, unload_when_idle=_unload_mcp_idle_gpu)
app.include_router(mcp_router(mcp_jobs))
