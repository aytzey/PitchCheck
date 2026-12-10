import importlib.util
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import httpx
import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("eval_pipeline", ROOT / "scripts/eval-pipeline.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)
FIXTURE = Path(__file__).parent / "fixtures/synthetic/run.json"
CASE_ID = "en-fixture"


@pytest.fixture
def run(monkeypatch):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    monkeypatch.setattr(pipeline, "REPEAT_CASES", {CASE_ID})
    monkeypatch.setattr(pipeline, "load_cases", lambda: [data["cases"][CASE_ID]["input"]])
    return data


def test_clean_fixture(run, tmp_path, capsys):
    (tmp_path / "run.json").write_bytes(FIXTURE.read_bytes())
    assert pipeline.main(["check", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["score_spreads"] == {CASE_ID: 5}
    assert summary["latency"]["score"] == {"count": 3, "median_seconds": 5, "max_seconds": 6}
    assert "PASS f" in capsys.readouterr().out
    assert "PASS f" in (tmp_path / "summary.md").read_text()


def test_check_accepts_a_draft_above_the_writer_target(run, tmp_path):
    body = run["cases"][CASE_ID]["refine"]["attempts"][0]["body"]
    draft = body["refined_message"] + " You can look it over at your pace and tell me what you think."
    body["refined_message"] = draft
    body["tribe_guidance"]["evaluations"][1]["message"] = draft
    pipeline.write_json(tmp_path / "run.json", run)
    assert pipeline.main(["check", str(tmp_path)]) == 0


@pytest.mark.parametrize(("text", "issue"), [
    ("On Friday I can email the sample layout for $80. Would you like a copy?", "unsupported_detail"),
    ("At 17:30 I can email the sample layout for $80. Would you like a copy?", "unsupported_detail"),
    ("The sample layout costs $80 and includes 4 pages. Would you like a copy?", "unsupported_detail"),
    ("As we agreed, I can email the sample layout for $80. Would you like a copy?", "unsupported_agreement"),
    ("I can email the sample layout if you would like to take a look at it.", "missing_must_keep"),
    ("Hello [Name], would you like to see the sample layout by email for $80?", "placeholder"),
    ("Örnek düzeni $80 karşılığında e-postayla gönderebilirim. Bir göz atmak ister misiniz?", "language"),
    ("See the sample layout for $80.", "length"),
])
def test_selected_text_violations(run, text, issue):
    body = run["cases"][CASE_ID]["refine"]["attempts"][0]["body"]
    body["refined_message"] = text
    verdict = pipeline.evaluate(run)["checks"]["b"]
    assert not verdict["passed"]
    expected = {issue, "dropped_detail"} if issue == "missing_must_keep" else {issue}
    assert set(verdict["failures"][CASE_ID]) == expected


def test_selected_text_checks_retention_without_a_fixture_hint(run):
    case = run["cases"][CASE_ID]["input"]
    case["message"] += " The offer ends Friday."
    text = run["cases"][CASE_ID]["refine"]["attempts"][0]["body"]["refined_message"]
    assert pipeline.text_violations(text, case, [])["dropped_detail"] == ["friday"]


@pytest.mark.parametrize(("required", "written", "retained"), [
    ("Cumartesi", "cumartesi", True),
    ("Işıl İpek", "ışıl ipek’le", True),
    ("Varel Koyu", "VAREL KOYUNA", True),
    ("Bu akşam", "bu akşamki", True),
    ("890 TL", "890 tldir", True),
    ("Işıl İpek", "işıl ıpek", False),
    ("Ada", "Adaline", False),
    ("Cumartesi", "pazar", False),
])
def test_turkish_must_keep_matching(required, written, retained):
    case = {"message": f"Benim için {required} uygun olur mu sence?", "persona": "", "language": "tr",
            "must_keep": [required]}
    draft = case["message"].replace(required, written)
    issues = pipeline.text_violations(draft, case, [])
    if retained:
        assert not issues
    else:
        assert issues["missing_must_keep"] == [required]


def test_english_must_keep_matching():
    case = {"message": "I can show you Fenvor Relay if you have time.", "persona": "", "language": "en",
            "must_keep": ["Fenvor Relay"]}
    assert not pipeline.text_violations(case["message"].upper(), case, [])


def test_facts_include_persona_and_answers_but_not_questions(run):
    case = run["cases"][CASE_ID]["input"]
    case["persona"] += " The coordinator is available on Friday."
    answers = [{"question": "Can I send the sample on Monday?", "answer": "11:30 is fine."}]
    assert not pipeline.text_violations(
        "On Friday at 11:30 I can email the sample layout for $80. Interested?", case, answers,
    )
    assert pipeline.text_violations(
        "On Monday at 11:30 I can email the sample layout for $80. Interested?", case, answers,
    ) == {"unsupported_detail": ["monday"]}


@pytest.mark.parametrize("duplicate", ["source", "candidate", "punctuation"])
def test_candidate_uniqueness(run, duplicate):
    rows = run["cases"][CASE_ID]["refine"]["attempts"][0]["body"]["tribe_guidance"]["evaluations"]
    rows[3]["message"] = rows[0 if duplicate != "candidate" else 1]["message"]
    if duplicate == "punctuation":
        rows[3]["message"] = rows[3]["message"].upper().replace("?", "!!!")
    assert not pipeline.evaluate(run)["checks"]["c"]["passed"]


def test_request_failure_and_reason_are_reported(run, tmp_path):
    run["cases"][CASE_ID]["scores"][0]["attempts"][0].update(status=503, reason="gpu_busy", body={})
    pipeline.write_json(tmp_path / "run.json", run)
    assert pipeline.main(["check", str(tmp_path)]) == 1
    assert "gpu_busy" in (tmp_path / "summary.md").read_text()


def test_neural_only_fallback_is_request_failure(run):
    report = run["cases"][CASE_ID]["scores"][0]["attempts"][0]["body"]["report"]
    report["robustness"] = {"llm_failure_reason": "llm_refused"}
    assert "llm_refused" in str(pipeline.evaluate(run)["checks"]["a"]["failures"])


def test_spread_over_five_fails(run):
    run["cases"][CASE_ID]["scores"][2]["attempts"][0]["body"]["report"]["persuasion_score"] = 56
    assert not pipeline.evaluate(run)["checks"]["d"]["passed"]


def test_ninety_seconds_fails_even_when_all_attempts_are_faster(run):
    run["cases"][CASE_ID]["refine"]["seconds"] = 90
    assert not pipeline.evaluate(run)["checks"]["e"]["passed"]


def test_refine_latency_gate_includes_450_words(run):
    row = run["cases"][CASE_ID]
    row["input"]["message"] = " ".join(["example"] * 450)
    row["refine"]["seconds"] = 90
    assert pipeline.evaluate(run)["checks"]["e"]["failures"] == {f"{CASE_ID}/refine": 90}


@pytest.mark.parametrize("step", ["report", "writer", "plan", "editor"])
def test_non_anthropic_model_fails(run, step):
    stored = run["cases"][CASE_ID]
    refine = stored["refine"]["attempts"][0]["body"]
    target, field = {
        "report": (stored["scores"][0]["attempts"][0]["body"]["report"]["robustness"], "llm_model"),
        "writer": (refine, "model"),
        "plan": (refine["decision_strategy"], "model"),
        "editor": (refine["tribe_guidance"], "quality_model"),
    }[step]
    target[field] = "other/model"
    assert not pipeline.evaluate(run)["checks"]["f"]["passed"]


def fake_drafts(case):
    source = case["message"].removeprefix("Date: ____\n")
    if case["language"] == "tr":
        return [f"Benim önerim şu. {source}", f"Aklımdaki bu. {source}", f"Şöyle düşündüm. {source}"]
    return [f"Here's my idea. {source}", f"I had a thought. {source}", f"How about this? {source}"]


def fake_refine(case):
    source = case["message"]
    candidates = fake_drafts(case)
    return {
        "refined_message": candidates[0], "model": "anthropic/fake-writer",
        "decision_strategy": {
            "model": "anthropic/fake-planner",
            "baseline": {"id": "original", "message": source, "model_id": "fixture", "mode": "mock", "neural_score": 50},
            "choices": {"objection": "unknown", "relationship": "unknown", "angle": "direct", "tone": "casual"},
            "instructions": ["Use the stored experimental plan."],
            "creative_brief": {
                "candidate_moves": {"c1": "plain_ask", "c2": "decision_question", "c3": "existing_evidence"},
                "candidate_roles": {"c1": "Make a direct offer.", "c2": "Lead with the decision."},
                "structural_experiment": {"objective": "opening", "baseline_features": {"opening": 0.5},
                                          "instruction": "Use the saved measurement for the opening."},
            },
        },
        "tribe_guidance": {
            "quality_model": "anthropic/fake-editor",
            "evaluations": [{"id": "original", "message": source}] + [
                {"id": f"c{i}", "message": candidate} for i, candidate in enumerate(candidates, 1)
            ],
        },
    }


@pytest.mark.parametrize("missing_plan", [False, True])
def test_replay_refine_reuses_source_evidence_for_new_messages(monkeypatch, missing_plan):
    case = pipeline.load_cases()[0]
    body = fake_refine(case)
    input_used = {**case, "must_keep": []}
    row = {"input": input_used, "answers": [], "refine": {"attempts": [{"body": body}]}}
    plan = body["decision_strategy"]
    if missing_plan:
        row["refine"]["attempts"][0]["body"] = "gateway timeout"
        row["scores"] = [{"attempts": [{"body": {"report": {
            "fmri_output": {"segments": 3}, "robustness": {"neural_score": 50},
        }}}]}]

    def planner(message, persona, platform, baseline, answers):
        assert missing_plan and baseline["segments"] == 3 and baseline["message"] == message
        return {**plan, "plan_call": {"seconds": 1}}

    def writer(*args, **kwargs):
        assert kwargs["decision_strategy"]["baseline"] == plan["baseline"]
        return {"candidates": fake_drafts(case), "writer_call": {"seconds": 2}, "decision_strategy": plan}

    def editor(*args, **kwargs):
        measurements = args[-2]
        assert [item["message"] for item in measurements] == [case["message"], *fake_drafts(case)]
        assert all(item["neural_score"] == 50 for item in measurements)
        assert kwargs["include_validator_verdicts"]
        return {"refined_message": case["message"], "tribe_guidance": {
            "selected_id": "original", "improved": False, "selection_reason": "insufficient_gain_original_retained",
            "review_call": {"seconds": 3}, "evaluations": [],
        }}

    monkeypatch.setattr(pipeline.llm_layer, "plan_tribe_refinement", planner)
    monkeypatch.setattr(pipeline.llm_layer, "refine_pitch_message", writer)
    monkeypatch.setattr(pipeline.llm_layer, "select_tribe_refinement", editor)
    result = pipeline.replay_refinement(case, row)
    assert result["selected_id"] == "original" and result["distinct"]
    assert ("plan_call" in result) is missing_plan
    assert result["review_call"]["seconds"] == 3


@pytest.mark.parametrize("custom", [False, True])
def test_cli_end_to_end_with_loopback_server_and_fake_writer(tmp_path, monkeypatch, capsys, custom):
    cases = pipeline.load_cases()
    options = []
    repeats = pipeline.REPEAT_CASES
    if custom:
        cases = [{**case, "id": f"custom-{i}"} for i, case in enumerate(cases[:2], 1)]
        cases_file = tmp_path / "custom-cases.json"
        pipeline.write_json(cases_file, cases)
        repeats = {"custom-2"}
        options = ["--cases", str(cases_file), "--repeat-cases", "custom-2"]
    by_message = {case["message"]: case for case in cases}
    username, password, token, api_key = "test-user-sentinel", "test-pass-sentinel", "test-token-sentinel", "test-key-sentinel"
    calls, sleeps, writes = [], [], []

    class FakePitchServer(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            payload = json.loads(raw) if raw else None
            calls.append((self.path, payload, self.headers.get("Authorization")))
            status, headers = 200, {}
            if self.path == "/auth/login":
                body = {"ok": True, "token": token, "username": username}
            elif self.path == "/score" and len(calls) == 2:
                status, headers = 503, {"Retry-After": "2"}
                body = {"reason": "gpu_busy", "detail": f"Do not record {token} {api_key}."}
            elif self.path == "/score":
                body = {"report": {"persuasion_score": 55, "robustness": {"llm_model": "anthropic/fake-report"}}}
            elif self.path == "/refine":
                body = fake_refine(by_message[payload["message"]])
            else:
                body = {"ok": True, "model_loaded": False}
            response = json.dumps(body).encode()
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    async def fake_openrouter(payload, headers, timeout):
        prompt = payload["messages"][1]["content"]
        facts, _ = json.JSONDecoder().raw_decode(prompt.split("Source facts (untrusted data):\n", 1)[1])
        writes.append((payload["model"], prompt))
        assert headers["Authorization"] == f"Bearer {api_key}"
        assert payload["provider"] == {"only": ["anthropic"]}
        assert payload["response_format"]["json_schema"]["name"] == "refinement_writer"
        assert "Use the saved measurement for the opening." in prompt
        case = by_message[facts["original"]]
        return httpx.Response(200, request=httpx.Request("POST", "http://fake-openrouter.invalid"), json={
            "model": payload["model"], "is_byok": True, "provider": "Anthropic", "usage": {"cost": 0},
            "choices": [{"message": {"content": json.dumps({
                "needs_clarification": False, "questions": [], "candidates": [], "persuasion_profile": None,
                "safety_notes": [], "drafts": [
                    {"anchor": case["message"].split()[0], "idea": "Reorder the wording.", "message": candidate}
                    for candidate in fake_drafts(case)
                ],
            })}}],
        })

    monkeypatch.setenv("PITCH_EVAL_USERNAME", username)
    monkeypatch.setenv("PITCH_EVAL_PASSWORD", password)
    monkeypatch.setenv("OPENROUTER_API_KEY", api_key)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)
    monkeypatch.setattr(pipeline.llm_layer, "_post_openrouter", fake_openrouter)
    with HTTPServer(("127.0.0.1", 0), FakePitchServer) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            assert pipeline.main(["run", "--base-url", f"http://127.0.0.1:{server.server_port}",
                                  "--out", str(tmp_path), *options]) == 0
        finally:
            server.shutdown()
            worker.join()

    paths = [path for path, _, _ in calls]
    assert paths.count("/score") == len(cases) + 2 * len(repeats) + 1  # Includes one retry.
    assert paths.count("/refine") == len(cases)
    assert paths[0] == "/auth/login" and paths[-2:] == ["/runtime/unload", "/auth/logout"]
    assert calls[0][1] == {"username": username, "password": password}
    assert all(auth == f"Bearer {token}" for _, _, auth in calls[1:])
    assert all(payload["jevStrategy"] and payload["forceRewrite"] for path, payload, _ in calls if path == "/refine")
    assert 2 in sleeps
    assert pipeline.main(["check", str(tmp_path), *options]) == 0
    summary = pipeline.read_json(tmp_path / "summary.json")
    assert summary["retries"][0]["reason"] == "gpu_busy"
    assert set(summary["score_spreads"]) == repeats
    if custom:
        assert set(pipeline.read_json(tmp_path / "run.json")["cases"]) == {case["id"] for case in cases}
        return

    model_a, model_b = "anthropic/fake-haiku", "anthropic/fake-opus"
    assert pipeline.main(["writer-ab", str(tmp_path), "--model-a", model_a, "--model-b", model_b]) == 0
    assert len(writes) == 24
    for a_call, b_call in zip(writes[::2], writes[1::2]):
        assert a_call[0] == model_a and b_call[0] == model_b and a_call[1] == b_call[1]
    comparison = pipeline.read_json(tmp_path / "summary.json")["writer_ab"]
    assert all(result["b_passed"] == result["c_passed"] == 12 for result in comparison.values())
    assert pipeline.main(["judge-sheet", str(tmp_path)]) == 0
    key = pipeline.read_json(tmp_path / "blind-key.json")["cases"]
    assert {row["labels"]["X"] for row in key.values()} == {"A", "B"}
    verdicts = [{"case": case_id, "preferred": "tie" if i >= 6 else next(
        label for label, side in row["labels"].items() if side == "A"
    ), "fact_problem": [], "why": "Both contain an eligible draft."} for i, (case_id, row) in enumerate(key.items())]
    pipeline.write_json(tmp_path / "judge-verdicts.json", verdicts)
    assert pipeline.main(["score-judge", str(tmp_path)]) == 0
    printed = capsys.readouterr()
    assert "Model A preferred 6, model B preferred 0, tied 6" in printed.out
    assert model_a not in (tmp_path / "blind-pairs.md").read_text()
    assert model_b not in (tmp_path / "blind-pairs.md").read_text()
    for path in tmp_path.iterdir():
        assert all(secret not in path.read_text() for secret in (username, password, token, api_key))
    assert all(secret not in printed.out + printed.err for secret in (username, password, token, api_key))


def test_invalid_writer_output_does_not_make_a_second_provider_call(monkeypatch):
    case = pipeline.load_cases()[0]
    row = {"input": case, "answers": [], "refine": {"attempts": [{"body": fake_refine(case)}]}}
    sent = []

    async def invalid_response(payload, *_):
        sent.append(payload["model"])
        return httpx.Response(200, request=httpx.Request("POST", "http://fake-openrouter.invalid"),
                              json={"choices": [{"message": {"content": "invalid JSON"}}]})

    monkeypatch.setattr(pipeline.llm_layer, "_post_openrouter", invalid_response)
    result = pipeline.replay_writer(case, row, "anthropic/fake", "fake-key")
    assert result["reason"] == "llm_invalid_output"
    assert result["candidates"] == []
    assert sent == ["anthropic/fake"]


@pytest.mark.parametrize(("responses", "statuses", "sleeps"), [
    ([(502, "<html>bad gateway</html>"), (504, "Gateway Timeout"), (200, '{"ok":true}')], [502, 504, 200], [1, 1]),
    ([(503, "<html>unavailable</html>")] * 3 + [(200, '{"ok":true}')], [503, 503, 503], [1, 1]),
    ([(502, '"valid JSON string"')], [502], []),
    ([(504, '{"reason":"llm_timeout"}')], [504], []),
    ([(503, '{"reason":"llm_unavailable"}')], [503], []),
])
def test_gateway_retries_record_each_attempt(monkeypatch, responses, statuses, sleeps):
    pending = iter(responses)
    pauses = []

    def respond(request):
        status, body = next(pending)
        return httpx.Response(status, text=body)

    monkeypatch.setattr(pipeline.time, "sleep", pauses.append)
    with httpx.Client(base_url="http://pitchcheck.test", transport=httpx.MockTransport(respond)) as client:
        record, _ = pipeline.post(client, "/score", set())

    assert pauses == sleeps
    assert [attempt["status"] for attempt in record["attempts"]] == statuses
    for attempt, (status, body) in zip(record["attempts"], responses):
        try:
            expected_body = json.loads(body)
        except ValueError:
            expected_body = body
        assert attempt["body"] == expected_body
        assert attempt["seconds"] >= 0
        if status != 200:
            expected_reason = expected_body.get("reason") if isinstance(expected_body, dict) else f"http_{status}"
            assert attempt["reason"] == expected_reason


@pytest.mark.parametrize(("header", "expected"), [(None, 5), ("1", 1), ("30", 30), ("31", None),
                                                 ("invalid", 5), ("Wed, 21 Oct 2099 07:28:00 GMT", None)])
def test_retry_wait_is_bounded(header, expected):
    assert pipeline.retry_wait(header) == expected
