import asyncio
import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import tribe_service.app as service
from tribe_service import llm_layer, mcp as server
from tribe_service import gpu_arbiter as gpu
from tribe_service.auth import AuthStore
from tribe_service.errors import PitchError
from tribe_service.gpu_arbiter import GpuArbiter, GpuReading
from tribe_service.tests.test_gpu_arbiter import wait_until


SOURCE = "Would you join me for coffee after the design review?"
PERSONA = "A colleague who prefers a direct invitation."
INPUT = {"message": SOURCE, "persona": PERSONA}
DRAFTS = [
    "Coffee after the design review? I'd like to go together.",
    "I'd enjoy getting coffee with you after the design review.",
    "Would you get coffee with me Friday after the design review [time]?",
]
MODEL = "anthropic/claude-haiku-5.5:test"
TOOL_NAMES = ["pitch_score", "pitch_refine", "pitch_brief", "pitch_measure", "pitch_job"]


def rpc(method, params=None, *, request_id=1):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


def headers(token):
    return {"Authorization": f"Bearer {token}"}


def payload(tool, arguments=None):
    return rpc("tools/call", {"name": tool, "arguments": arguments or {}})


def unpack(response, *, error=None):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/json"
    assert "Mcp-Session-Id" not in response.headers
    result = response.json()["result"]
    data = json.loads(result["content"][0]["text"])
    if "system_prompt" in data:
        assert "structuredContent" not in result
    else:
        assert data == result["structuredContent"]
    assert "model prediction" in data["caveat"]
    assert "models" in data
    if error:
        assert result["isError"] is True
        assert data["reason"] == error
        assert data["detail"] and isinstance(data["retriable"], bool)
    else:
        assert not result.get("isError"), data
    return data


def call(client, tool, arguments=None, *, error=None, token=None):
    return unpack(client.post("/mcp", json=payload(tool, arguments),
                              **({"headers": headers(token)} if token else {})), error=error)


@pytest.fixture
def auth(tmp_path, monkeypatch):
    state = tmp_path / "auth.json"
    monkeypatch.setenv("PITCHSERVER_AUTH_FILE", str(state))
    monkeypatch.setenv("PITCHSERVER_AUTH_REQUIRED", "1")
    monkeypatch.setenv("PITCHSERVER_AUTH_SEED_USERNAME", "operator")
    monkeypatch.setenv("PITCHSERVER_AUTH_SEED_PASSWORD", "fixture-password")
    store = AuthStore()
    monkeypatch.setattr(service, "AUTH_STORE", store)
    token = store.add_agent_token("fixture")
    return store, token, state


@pytest.fixture
def pipeline(monkeypatch):
    steps = []
    scores = []
    loaded = False
    unloads = []
    reading = GpuReading(4, 12, 16, 0)

    def unload():
        nonlocal loaded
        unloads.append(len(scores))
        loaded = False

    arbiter = GpuArbiter(reader=lambda: reading, is_loaded=lambda: loaded,
                         reserved_gb=lambda: 0, unload_model=unload)

    def predict(text):
        nonlocal loaded
        loaded = True
        scores.append(text)
        return np.ones((4, 20484), dtype=np.float32) / 10

    def provider(system, user, model, step, schema, normalise, **options):
        assert arbiter.active_scores == 0
        steps.append((step, system, user))
        if step == "persuasion_report":
            raise PitchError("llm_unavailable", "Provider payload with private text")
        if step == "refinement_plan":
            output = {name: {"choice": prop["properties"]["choice"]["enum"][0], "confidence": .8}
                      for name, prop in schema["properties"].items()}
        elif step == "refinement_writer":
            output = {"needs_clarification": False, "questions": [], "safety_notes": [],
                      "drafts": [{"anchor": "design review", "idea": f"Approach {index}", "message": text}
                                 for index, text in enumerate(DRAFTS, 1)]}
        else:
            ids = schema["properties"]["evaluations"]["items"]["properties"]["id"]["enum"]
            output = {"evaluations": [
                dict(id=name, supported=True, intent_preserved=True, recipient_respected=True,
                     voice_preserved=True, issues=[],
                     context_fit=dict.fromkeys(llm_layer.CONTEXT_FIT_KEYS, 50 if name == "original" else 85))
                for name in ids],
                "winner": {"choice": "c1", "confidence": .9,
                           "probabilities": {name: float(name == "c1") for name in ids}}}
        return normalise(output), {"served_model": MODEL, "attempts": 1}

    monkeypatch.setattr(service, "gpu_arbiter", arbiter)
    monkeypatch.setattr(service, "score_text", predict)
    monkeypatch.setattr(llm_layer, "OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(llm_layer, "_call_openrouter", provider)
    return steps, scores, unloads, arbiter


@pytest.fixture
def client(auth, pipeline):
    with TestClient(service.app, headers=headers(auth[1])) as client:
        yield client


@pytest.mark.parametrize("version, expected", [
    ("2025-03-26", "2025-03-26"), ("2025-06-18", "2025-06-18"),
    ("2025-11-25", "2025-11-25"), ("unrecognized", "2026-07-28"),
])
def test_raw_protocol(client, version, expected):
    initialized = client.post("/mcp", json=rpc("initialize", {"protocolVersion": version}))
    assert initialized.json()["result"]["protocolVersion"] == expected
    notification = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notification.status_code == 202 and notification.content == b""
    assert client.post("/mcp", json=rpc("ping", request_id="echo")).json() == {
        "jsonrpc": "2.0", "id": "echo", "result": {},
    }
    listed = client.post("/mcp", json=rpc("tools/list")).json()["result"]["tools"]
    assert [tool["name"] for tool in listed] == TOOL_NAMES
    for tool in listed:
        assert tool["inputSchema"]["type"] == "object"
        assert "Anthropic" in tool["description"] and "unknown_job" in tool["description"]
    result = call(client, "pitch_score", INPUT)
    assert result["status"] == "done"
    assert 0 <= result["report"]["persuasion_score"] <= 100
    assert result["reason"] == "llm_unavailable"
    assert result["models"]["tribe"]
    assert len(json.dumps(result).encode()) < 6000


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, version", [("legacy", "2025-11-25"), ("auto", "2026-07-28")])
async def test_official_sdk(auth, pipeline, mode, version):
    pytest.importorskip("mcp")
    import httpx2
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client

    methods = []

    async def trace(request):
        if request.method == "POST":
            methods.append(json.loads(request.content)["method"])

    transport = httpx2.ASGITransport(app=service.app)
    async with service.lifespan(service.app), httpx2.AsyncClient(
        transport=transport, headers=headers(auth[1]), event_hooks={"request": [trace]},
    ) as http:
        async with Client(streamable_http_client("http://testserver/mcp", http_client=http), mode=mode) as client:
            assert client.protocol_version == version
            assert [tool.name for tool in (await client.list_tools()).tools] == TOOL_NAMES
            result = await client.call_tool("pitch_score", INPUT)
            assert result.structured_content["status"] == "done"
            assert json.loads(result.content[0].text) == result.structured_content
    assert methods[:1] == ["initialize" if mode == "legacy" else "server/discover"]
    assert methods[-2:] == ["tools/list", "tools/call"]


def test_protocol_errors_and_transports(client):
    for method in ["get", "delete"]:
        response = getattr(client, method)("/mcp")
        assert response.status_code == 405 and response.headers["Allow"] == "POST"
    assert client.post("/mcp", content="{").json()["error"]["code"] == -32700
    for invalid in ([], {"jsonrpc": "2.0", "id": False, "method": "ping"}, rpc("ping", [1])):
        assert client.post("/mcp", json=invalid).json()["error"]["code"] == -32600
    assert client.post("/mcp", json=rpc("not-a-method")).json()["error"]["code"] == -32601
    assert client.post("/mcp", json=rpc("tools/call", {"name": "nope"})).json()["error"]["code"] == -32602
    call(client, "pitch_score", {**INPUT, "wait_seconds": 46}, error="invalid_arguments")
    call(client, "pitch_measure", {**INPUT, "candidates": []}, error="invalid_arguments")
    call(client, "pitch_score", {**INPUT, "platform": "unknown"}, error="invalid_arguments")
    assert client.post("/mcp", content=b" " * (server.MAX_BODY_BYTES + 1)).status_code == 413
    assert client.post("/mcp", json=rpc("ping"), headers={"Origin": "https://other.invalid"}).status_code == 403


def test_agent_and_rest_auth_are_isolated(auth, client, monkeypatch):
    store, token, _ = auth
    rest_token = store.login("operator", "fixture-password")["token"]
    for invalid in ({}, headers("pk_" + "x" * 43), headers(rest_token)):
        response = TestClient(service.app).post("/mcp", headers=invalid, json=rpc("ping"))
        assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"
    assert client.get("/mcp", headers=headers(rest_token)).status_code == 401
    assert client.delete("/mcp", headers=headers(rest_token)).status_code == 401
    assert client.post("/score", json=INPUT).status_code == 401
    assert client.post("/score", json=INPUT, headers=headers(rest_token)).status_code == 200
    monkeypatch.setattr(service, "AUTH_STORE", AuthStore())
    assert client.post("/mcp", json=rpc("ping")).status_code == 200
    store.revoke_agent_token("fixture")
    assert client.post("/mcp", json=rpc("ping")).status_code == 401


def test_cli_stores_only_digest_and_preserves_tokens_on_password_change(auth):
    store, _, state = auth

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "tribe_service.auth", "token", *args],
                              check=True, capture_output=True, text=True).stdout

    session = store.login("operator", "fixture-password")
    token = cli("add", "code-agent").strip()
    assert re.fullmatch(r"pk_[\w-]{43}", token, re.ASCII)
    raw = state.read_text()
    assert token not in raw
    assert hashlib.sha256(token.encode()).hexdigest() == json.loads(raw)["agent_tokens"]["code-agent"]["digest"]
    listing = cli("list")
    assert re.search(r"code-agent\t\d{4}-\d{2}-\d{2}T", listing)
    assert token not in listing
    store.change_credentials(token=session["token"], current_password="fixture-password",
                             new_username="operator-next", new_password="another-password")
    assert store.verify_agent_token(token).name == "code-agent"
    assert cli("revoke", "code-agent") == ""
    with pytest.raises(service.InvalidCredentialsError):
        store.verify_agent_token(token)


def test_failed_job_logs_reason_and_keeps_private_input_out_of_errors(client, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise PitchError("llm_refused", f"Provider payload: {SOURCE}")

    monkeypatch.setattr(llm_layer, "_call_openrouter", fail)
    with caplog.at_level(logging.INFO, logger="tribe_service.mcp"):
        failed = call(client, "pitch_brief", INPUT, error="llm_refused")
    assert failed["status"] == "failed" and failed["retriable"] is False
    assert f"token=fixture tool=pitch_brief job={failed['job_id']} status=failed reason=llm_refused" in caplog.text
    assert SOURCE not in caplog.text and SOURCE not in failed["detail"]


def test_internal_error_logs_only_the_exception_class(client, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise ValueError(SOURCE)

    monkeypatch.setattr(llm_layer, "_call_openrouter", fail)
    failed = call(client, "pitch_brief", INPUT, error="internal_error")
    assert f"job={failed['job_id']} reason=internal_error error=ValueError" in caplog.text
    assert SOURCE not in caplog.text and SOURCE not in failed["detail"]


def test_score_keeps_complete_report_text_and_facets(client, monkeypatch):
    sentence = "The reason the reader might consider the offer is specific to this pitch. " * 7
    move = dict.fromkeys(("title", "do", "because", "principle"), sentence)
    facets = {"cta_ease": {"score": 58, "note": sentence}}
    original = {"persuasion_score": 51, "verdict": sentence, "narrative": sentence, "strengths": [sentence],
                "risks": [sentence], "top_moves": [move], "breakdown": [{"key": "clarity", "score": 61}],
                "context_fit": facets, "fmri_output": {"temporal_trace": [1], "top_voxel_values": [1]}}

    async def score(*args):
        return original

    monkeypatch.setattr(service.mcp_jobs, "score", score)
    report = call(client, "pitch_score", INPUT)["report"]
    assert report == {**{key: original[key] for key in
                         ("persuasion_score", "verdict", "narrative", "strengths", "risks", "top_moves", "context_fit")},
                      "breakdown": {"clarity": 61}, "platform": "general"}


@pytest.mark.parametrize("use_request_deadline", [False, True])
def test_wait_budget_does_not_cancel_job(client, monkeypatch, use_request_deadline):
    release = threading.Event()

    async def slow(*_):
        await asyncio.to_thread(release.wait, 3)
        return {"persuasion_score": 52, "verdict": "Synthetic report"}

    monkeypatch.setattr(service.mcp_jobs, "score", slow)
    if use_request_deadline:
        monkeypatch.setattr(server, "REQUEST_BUDGET_SECONDS", .03)
    start = time.monotonic()
    try:
        arguments = INPUT if use_request_deadline else {**INPUT, "wait_seconds": .03}
        pending = call(client, "pitch_score", arguments)
        assert time.monotonic() - start < 1
        assert pending["status"] in {"queued", "running"}
        assert not release.is_set()
        assert "position" in pending and "reason" in pending
    finally:
        release.set()
    assert call(client, "pitch_job", {"job_id": pending["job_id"]})["report"]["persuasion_score"] == 52


def test_jobs_are_isolated_by_token_and_generation(client, auth):
    store, _, _ = auth
    other = store.add_agent_token("other")
    job = call(client, "pitch_score", INPUT)
    status = {"job_id": job["job_id"]}
    assert call(client, "pitch_job", status) == job
    call(client, "pitch_job", status, token=other, error="unknown_job")
    store.revoke_agent_token("fixture")
    replacement = store.add_agent_token("fixture")
    call(client, "pitch_job", status, token=replacement, error="unknown_job")
    call(client, "pitch_job", {"job_id": "missing"}, token=replacement, error="unknown_job")


def test_restart_discards_jobs_but_keeps_token(auth, pipeline, monkeypatch):
    with TestClient(service.app, headers=headers(auth[1])) as client:
        done = call(client, "pitch_score", INPUT)
    monkeypatch.setattr(service, "AUTH_STORE", AuthStore())
    with TestClient(service.app, headers=headers(auth[1])) as client:
        call(client, "pitch_job", {"job_id": done["job_id"]}, error="unknown_job")


def test_queue_and_active_job_limits(client, auth, monkeypatch):
    store, _, _ = auth
    other = store.add_agent_token("other")
    third = store.add_agent_token("third")
    monkeypatch.setattr(service.mcp_jobs, "max_active", 1)
    monkeypatch.setattr(service.mcp_jobs, "max_queued", 1)
    started, release = threading.Event(), threading.Event()

    async def slow(job, *_):
        job.transition("running")
        started.set()
        await asyncio.to_thread(release.wait, 3)
        return {"persuasion_score": 51, "verdict": "Synthetic report"}

    monkeypatch.setattr(service.mcp_jobs, "score", slow)
    try:
        first = call(client, "pitch_score", {**INPUT, "wait_seconds": 0})
        assert started.wait(1)
        call(client, "pitch_score", INPUT, error="rate_limited")
        second = call(client, "pitch_score", {**INPUT, "wait_seconds": 0}, token=other)
        assert second["status"] == "queued" and second["position"] == 1
        call(client, "pitch_score", INPUT, token=third, error="queue_full")
    finally:
        release.set()
    for job, token in [(first, auth[1]), (second, other)]:
        assert call(client, "pitch_job", {"job_id": job["job_id"]}, token=token)["status"] == "done"


def test_call_rate_limit_is_per_token(client, auth, monkeypatch):
    monkeypatch.setattr(service.mcp_jobs, "calls_per_minute", 1)
    other = auth[0].add_agent_token("other")
    call(client, "pitch_score", INPUT)
    call(client, "pitch_score", INPUT, error="rate_limited")
    assert call(client, "pitch_score", INPUT, token=other)["status"] == "done"


def test_gpu_blocked_job_reports_reason_and_counts_toward_queue(client, auth, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline[3], "_reader", lambda: GpuReading(15, 1, 16, 90))
    monkeypatch.setattr(gpu, "TRIBE_BACKGROUND_MAX_WAIT_SECONDS", .2)
    monkeypatch.setattr(service.mcp_jobs, "max_queued", 1)
    other = auth[0].add_agent_token("other")
    blocked = call(client, "pitch_score", {**INPUT, "wait_seconds": .04})
    assert (blocked["status"], blocked["reason"], blocked["position"]) == ("queued", "gpu_busy", 1)
    call(client, "pitch_score", INPUT, token=other, error="queue_full")
    failed = call(client, "pitch_job", {"job_id": blocked["job_id"]}, error="gpu_busy")
    assert failed["status"] == "failed" and failed["retriable"]


def test_finished_store_is_bounded_and_expires(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_STORED_JOBS", 1)
    done = call(client, "pitch_score", INPUT)
    call(client, "pitch_score", INPUT, error="queue_full")
    service.mcp_jobs.jobs[done["job_id"]].finished_at -= service.mcp_jobs.ttl
    call(client, "pitch_job", {"job_id": done["job_id"]}, error="unknown_job")
    assert call(client, "pitch_score", INPUT)["status"] == "done"


def test_raw_brief_matches_writer_and_measure_reuses_plan(client, pipeline):
    steps, scores, _, _ = pipeline
    brief = call(client, "pitch_brief", INPUT)
    assert scores == [SOURCE]
    assert [step[0] for step in steps] == ["refinement_plan"]
    assert brief["length_band"] == {"min_words": 5, "max_words": 25}
    assert brief["length_target"] == {"min_words": 5, "max_words": 15}
    assert brief["validators"] == llm_layer.REFINE_DETERMINISTIC_RULES
    assert brief["models"]["planner"] == MODEL
    raw = call(client, "pitch_measure", {**INPUT, "candidates": DRAFTS, "brief_job_id": brief["job_id"]})
    assert scores == [SOURCE, *DRAFTS]
    assert [step[0] for step in steps] == ["refinement_plan", "refinement_review"]
    assert raw["selection"]["id"] == "c1"
    assert raw["models"]["editor"] == MODEL
    assert [row["id"] for row in raw["candidates"]] == ["c1", "c2", "c3"]
    assert raw["candidates"][0]["validators"]["length"]["passed"]
    rejected = raw["candidates"][2]
    assert not rejected["eligible"] and rejected["editor_checks"]["supported"]
    assert rejected["validators"]["concrete_details"] == {"passed": False, "reason": "unsupported_concrete_detail"}
    assert rejected["validators"]["placeholders"] == {"passed": False, "reason": "unfilled_placeholder"}
    assert "available" in rejected["comparison"] and rejected["axes"]
    encoded = json.dumps(raw).encode()
    assert len(encoded) < 6000 and b"temporal_trace" not in encoded and b"voxel" not in encoded

    refined = call(client, "pitch_refine", INPUT)
    _, system, user = next(step for step in steps if step[0] == "refinement_writer")
    assert (brief["system_prompt"], brief["user_prompt"]) == (system, user)
    assert "No clarification questions" in user
    assert json.dumps(brief).count(SOURCE) == 1
    polled = client.post("/mcp", json=payload("pitch_job", {"job_id": brief["job_id"]}))
    assert polled.text.count(SOURCE) == 1
    assert unpack(polled) == brief
    assert refined["refined_message"] == DRAFTS[0]
    assert [row["message"] for row in refined["candidates"]] == DRAFTS
    assert refined["candidates"][2]["validators"] == rejected["validators"]
    assert refined["selection"] == raw["selection"]
    assert refined["models"]["writer"] == MODEL
    assert len(json.dumps(refined).encode()) < 6000


@pytest.mark.parametrize("source_words,draft_words,eligible,reason", [
    (20, 34, True, "within_length_band"),
    (20, 36, False, "length_out_of_band"),
    (425, 330, False, "length_out_of_band"),
])
def test_raw_measure_enforces_length_acceptance(client, source_words, draft_words, eligible, reason):
    raw = call(client, "pitch_measure", {
        **INPUT, "message": " ".join(["please"] * source_words),
        "candidates": [" ".join(["please"] * draft_words)],
    })
    candidate = raw["candidates"][0]
    assert candidate["eligible"] is eligible
    assert candidate["validators"]["length"] == {"passed": eligible, "reason": reason}
    assert raw["selection"]["source_stays"] is (not eligible)


def test_raw_measure_rejects_a_model_approved_draft_that_drops_a_name(client, pipeline):
    raw = call(client, "pitch_measure", {
        **INPUT, "message": "Would you join me for coffee at Fenvor Relay after the review?",
        "candidates": ["After the review, would you like to join me for coffee?"],
    })
    rejected = raw["candidates"][0]
    assert rejected["editor_checks"]["intent_preserved"]
    assert not rejected["eligible"] and raw["selection"]["source_stays"]
    assert rejected["validators"]["retained_details"] == {
        "passed": False, "reason": "dropped_detail", "details": ["Fenvor Relay"],
    }


def test_rewrite_preserves_full_editor_issue(client, monkeypatch):
    issue = "The draft needs a more direct opener. " * 6 + "The offer and next step are clear."
    original = llm_layer._jev_refinement_reviews

    def review(*args):
        evaluations, decision, call_audit = original(*args)
        next(row for row in evaluations if row["id"] == "c1")["issues"] = [issue]
        return evaluations, decision, call_audit

    monkeypatch.setattr(llm_layer, "_jev_refinement_reviews", review)
    assert call(client, "pitch_refine", INPUT)["candidates"][0]["issues"] == [issue]


@pytest.mark.parametrize("brief_id", [None, "unknown", "expired", "other-owner", "different-input"])
def test_raw_measure_falls_back_and_keeps_original_when_no_candidate_passes(client, pipeline, auth, brief_id):
    steps, scores, _, _ = pipeline
    args = {**INPUT, "candidates": ["Friday [time]"]}
    if brief_id in {"expired", "other-owner", "different-input"}:
        token = auth[0].add_agent_token("other") if brief_id == "other-owner" else None
        brief = call(client, "pitch_brief", INPUT, token=token)
        args["brief_job_id"] = brief["job_id"]
        if brief_id == "expired":
            service.mcp_jobs.jobs[brief["job_id"]].finished_at -= service.mcp_jobs.ttl
        elif brief_id == "different-input":
            args["platform"] = "email"
    elif brief_id:
        args["brief_job_id"] = brief_id
    steps.clear()
    scores.clear()
    result = call(client, "pitch_measure", args)
    assert scores == [SOURCE, "Friday [time]"]
    assert [step[0] for step in steps] == ["refinement_plan", "refinement_review"]
    assert result["selection"]["source_stays"]
    assert result["selection"]["reason"] == "no_eligible_draft_original_retained"
    assert result["candidates"][0]["validators"]["length"]["reason"] == "length_out_of_band"


@pytest.mark.asyncio
async def test_background_yields_at_text_boundary_then_unloads_once(auth, pipeline, monkeypatch):
    _, scores, unloads, arbiter = pipeline
    predict = service.score_text
    started, finish = threading.Event(), threading.Event()

    def gated_prediction(text):
        value = predict(text)
        if text == DRAFTS[0]:
            started.set()
            assert finish.wait(3)
        return value

    monkeypatch.setattr(service, "score_text", gated_prediction)
    async with service.lifespan(service.app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.app), base_url="http://testserver", headers=headers(auth[1]),
    ) as http:
        submitted = await http.post("/mcp", json=payload("pitch_refine", {**INPUT, "wait_seconds": 0}))
        job = unpack(submitted)
        try:
            await wait_until(started.is_set)
            interactive = asyncio.create_task(service._score_text_with_backpressure("Interactive pitch"))
            await wait_until(lambda: arbiter.status()["queue"]["interactive"] == 1)
        finally:
            finish.set()
        await interactive
        done = await http.post("/mcp", json=payload("pitch_job", {"job_id": job["job_id"]}))
        assert unpack(done)["status"] == "done"
        await wait_until(lambda: bool(unloads))
        assert scores == [SOURCE, DRAFTS[0], "Interactive pitch", DRAFTS[1], DRAFTS[2]]
        assert unloads == [5]
