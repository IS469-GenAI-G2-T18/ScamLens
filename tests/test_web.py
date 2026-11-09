"""The web API: security checks, parameter limits, metric calculations and each flow, without SSH or a GPU."""
import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from agent import run_batch, run_scamlens
from agent.config import AgentConfig
from cluster.client import FinetuneParams, UnknownHostKey
from tests.fake_llm import ScriptedLLM, call, submit, text
from tests.test_cluster import QWEN, CacheCluster, FakeCluster
from web import comparison, routes_cluster, routes_investigate
from web.comparison import (cell_metrics, merge_comparisons, quick_classification_metrics, scam_metrics, wilson,
                            with_metrics)
from web.server import HOST, create_app
from web.state import AppState

BASE = "http://127.0.0.1:8600"


class AliveCluster(FakeCluster):
    alive = True
    user, host = "me", "origami"
    closed = False

    def __init__(self, metrics=b"", **kwargs):
        super().__init__(**kwargs)
        self.files = {}
        self.metrics = metrics

    def read_from(self, remote_path, offset=0, limit=1 << 20):
        if remote_path.endswith("metrics.jsonl"):
            return self.metrics[offset:offset + limit]
        return self.files.get(remote_path, b"")[offset:offset + limit]

    def list_dir(self, remote_path):
        return ["v1"] if remote_path.endswith("/runs") else []

    def run_log(self, name, lines=60):
        return "training..."

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def no_real_llm_server(monkeypatch):
    """.env points at localhost:8000, where a real tunnel may be open. Tests that need a server stub this again."""
    def unreachable(*args, **kwargs):
        raise ConnectionError("tests never contact a real LLM server")
    monkeypatch.setattr("web.state.list_models", unreachable)


@pytest.fixture(autouse=True)
def own_settings_file(tmp_path, monkeypatch):
    """Tests never read or write this laptop's real saved settings."""
    path = tmp_path / "web_settings.json"
    monkeypatch.setattr("web.state.SETTINGS_FILE", path)
    return path


@pytest.fixture
def state():
    s = AppState()
    s.metrics_poll_s = 0.01
    s.llm_overrides = {}
    return s


@pytest.fixture
def client(state, tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "RESULTS_DIR", tmp_path / "comparisons")
    with TestClient(create_app(state), base_url=BASE) as c:
        yield c


def events_of(client, job_id):
    with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
        lines = [line.removeprefix("data: ") for line in response.iter_lines() if line.startswith("data: ")]
    return [json.loads(line) for line in lines]


# ---- security --------------------------------------------------------------------------

@pytest.mark.parametrize("headers", [
    {"host": "evil.example"},                                 # DNS rebinding
    {"host": "127.0.0.1:8600", "origin": "https://evil.example"},
    {"host": "127.0.0.1:8600", "origin": "http://127.0.0.1:9999"},  # another local site
    {"host": "127.0.0.1:8600", "origin": "null"},
    {"host": "127.0.0.1:8600", "sec-fetch-site": "cross-site"},
    {"host": "127.0.0.1:8600", "sec-fetch-site": "same-site"},
])
def test_other_websites_are_refused(client, headers):
    assert client.get("/api/status", headers=headers).status_code == 403
    assert client.post("/api/cluster/logout", headers=headers).status_code == 403


@pytest.mark.parametrize("headers", [
    {},
    {"origin": BASE},
    {"host": "localhost:5173", "origin": "http://localhost:5173"},  # the Vite dev server's proxy
    {"sec-fetch-site": "same-origin", "origin": BASE},
])
def test_this_app_is_allowed(client, headers):
    assert client.get("/api/status", headers=headers).status_code == 200


def test_server_only_binds_to_localhost():
    assert HOST == "127.0.0.1"


def test_validation_errors_never_repeat_a_password(client):
    response = client.post("/api/cluster/login", json={"host": "", "user": "me", "password": "hunter2-secret"})
    assert response.status_code == 422 and "hunter2-secret" not in response.text


def test_login_asks_for_the_fingerprint_and_never_returns_the_password(client, monkeypatch):
    seen = []

    def fake_connect(**kwargs):
        seen.append(kwargs)
        if not kwargs["trusted_fingerprint"]:
            raise UnknownHostKey("aa:bb")
        return AliveCluster()

    monkeypatch.setattr(routes_cluster, "connect", fake_connect)
    body = {"host": "origami", "user": "me", "password": "hunter2-secret"}
    first = client.post("/api/cluster/login", json=body)
    assert first.status_code == 409 and first.json()["fingerprint"] == "aa:bb"
    second = client.post("/api/cluster/login", json={**body, "trusted_fingerprint": "aa:bb"})
    assert second.status_code == 200 and second.json()["cluster"]["connected"]
    assert "hunter2-secret" not in first.text + second.text
    assert seen[1]["password"] == "hunter2-secret"
    assert "hunter2-secret" not in json.dumps(client.get("/api/status").json())


def test_dropped_connection_is_reported_once_noticed(client, state):
    cluster = AliveCluster()
    cluster.alive = False
    state.cluster = cluster
    assert client.get("/api/finetune/runs").status_code == 409
    status = client.get("/api/status").json()
    assert status["cluster"] == {"connected": False, "dropped": True, "user": None, "host": None}


def test_trace_route_refuses_paths(client):
    assert client.get("/api/traces/..%2f..%2fsecret").status_code in (400, 404)
    assert client.get("/api/traces/a..b").status_code == 400


# ---- investigate -----------------------------------------------------------------------

def test_investigation_streams_events_with_readable_tools(client, monkeypatch, tmp_path):
    llm = ScriptedLLM([
        call("check_link", url="dbs-secure.co", thought="Check the link."),
        submit("likely_scam", findings=[{"claim": "Look-alike link.", "evidence": ["T1"]}]),
        text('{"issues": []}'),
    ])
    monkeypatch.setattr(routes_investigate, "run_scamlens",
                        lambda m, cfg, on_event: run_scamlens(m, cfg.model_copy(update={"trace_dir": str(tmp_path)}),
                                                              llm=llm, on_event=on_event))
    job = client.post("/api/investigate", json={"text": "DBS: verify at dbs-secure.co", "model": "m1"}).json()
    events = events_of(client, job["id"])
    kinds = [e["type"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "end" and "tool_call" in kinds and "review" in kinds
    tool = next(e for e in events if e["type"] == "tool_call")
    assert tool["data"]["summary"]["headline"]
    final = events[-1]["data"]
    assert final["status"] == "done" and final["result"]["verdict"]["risk"] == "likely_scam"
    assert final["result"]["model"] == "m1"
    assert "api_key" not in json.dumps(events)


def test_failed_investigation_says_why(client, monkeypatch):
    def broken(*a, **k):
        raise ConnectionError("refused")

    monkeypatch.setattr(routes_investigate, "run_scamlens", broken)
    job = client.post("/api/investigate", json={"text": "hello"}).json()
    end = events_of(client, job["id"])[-1]["data"]
    assert end["status"] == "failed" and "refused" in end["error"]


def test_model_choice_is_remembered_and_dead_server_still_lists_one(client):
    client.put("/api/models/selected", json={"model": "ghost"})
    data = client.get("/api/models").json()
    assert data["reachable"] is False or data["models"]
    assert data["selected"] in [m["id"] for m in data["models"]]


def test_examples_and_tools(client):
    assert any("DBS" in e["label"] for e in client.get("/api/examples").json())
    tools = client.get("/api/tools").json()
    assert "check_link" in tools["tools"] and tools["mode"] in ("mock", "live", "replay", "record")


# ---- fine-tuning -----------------------------------------------------------------------

CSV = b"text,label\n" + b"".join(b"Pay now %d,scam\nSee you %d,genuine\n" % (i, i) for i in range(30))


def test_options_share_the_limits_with_the_form(client):
    options = client.get("/api/finetune/options").json()
    assert options["limits"]["lora_r"][1] == 64 == options["max_lora_rank"]
    assert set(options["presets"]) == {"Quick test", "Balanced", "Thorough"}
    for preset in options["presets"].values():
        FinetuneParams.from_dict(preset)  # every preset passes the same check as the form


def test_dataset_check_then_submit(client, state):
    state.cluster = AliveCluster()
    check = client.post("/api/finetune/check?filename=My%20Data.csv", content=CSV).json()
    assert check["kind"] == "labelled" and check["examples"] == 60 and check["suggested_name"] == "my-data"
    response = client.post("/api/finetune/submit", json={
        "name": "v1", "dataset_id": check["id"], "params": {"epochs": 2, "lora_r": 8, "lora_alpha": 16}})
    assert response.json()["job_id"] == "555"
    saved = json.loads(state.cluster.uploads["/home/me/scratch/scamlens/runs/v1/params.json"])
    assert saved["epochs"] == 2 and saved["lora_r"] == 8


@pytest.mark.parametrize("params", [{"lora_r": 128}, {"epochs": 0}, {"lr": "fast"}, {"made_up": 1}, {"gpu": "a;b"}])
def test_bad_parameters_are_refused_before_anything_is_uploaded(client, state, params):
    state.cluster = AliveCluster()
    check = client.post("/api/finetune/check?filename=a.csv", content=CSV).json()
    response = client.post("/api/finetune/submit", json={"name": "v1", "dataset_id": check["id"], "params": params})
    assert response.status_code == 400 and not state.cluster.uploads


def test_unusable_dataset_and_overlapping_test_file_are_reported(client):
    assert client.post("/api/finetune/check?filename=a.jsonl", content=b"").status_code == 400
    train = client.post("/api/finetune/check?filename=a.csv", content=CSV).json()
    test = client.post(f"/api/finetune/check?filename=t.csv&against={train['id']}",
                       content=b"text,label\nPay now 1,scam\nNew message,genuine\n").json()
    assert any("1 of 2 test rows" in w for w in test["warnings"])


def test_submit_with_a_forgotten_upload_explains_itself(client, state):
    state.cluster = AliveCluster()
    response = client.post("/api/finetune/submit", json={"name": "v1", "dataset_id": "gone"})
    assert response.status_code == 400 and "Choose the file again" in response.json()["detail"]


def test_runs_log_and_cancel(client, state):
    state.cluster = AliveCluster(jobs="9|scamlens-finetune-v1|RUNNING|1:00|8:00:00|avenue|avenue\n")
    runs = client.get("/api/finetune/runs").json()
    assert runs[0]["name"] == "v1" and runs[0]["job"]["id"] == "9"
    assert client.get("/api/finetune/runs/v1/log").json()["log"] == "training..."
    assert client.post("/api/finetune/runs/v1/cancel").json() == {"cancelled": "9"}
    assert any(c == "scancel 9" for c in state.cluster.commands)


def test_metrics_endpoint_removes_duplicates_from_a_resumed_run(client, state):
    lines = [{"step": 1, "loss": 3.0}, {"step": 2, "loss": 2.0}, {"step": 1, "loss": 2.9}]
    state.cluster = AliveCluster(metrics="".join(json.dumps(r) + "\n" for r in lines).encode())
    rows = client.get("/api/finetune/runs/v1/metrics").json()
    assert [(r["step"], r["loss"]) for r in rows] == [(1, 2.9), (2, 2.0)]


def test_metrics_stream_sends_new_rows_and_ends_when_the_job_stops(client, state):
    state.cluster = AliveCluster(metrics=b'{"step": 1, "loss": 3.0}\n{"step": 2, "lo')
    with client.stream("GET", "/api/finetune/runs/v1/metrics/stream") as response:
        text_ = "\n".join(response.iter_lines())
    assert "event: metrics" in text_ and '"step": 1' in text_ and '"step": 2' not in text_ and "event: end" in text_


def test_quick_classification_route(client, state):
    state.cluster = AliveCluster()
    state.cluster.run_eval = lambda name: None
    assert client.get("/api/finetune/runs/v1/eval").json() == {"status": "pending"}
    state.cluster.run_eval = lambda name: {"status": "not_available", "reason": "chat"}
    assert client.get("/api/finetune/runs/v1/eval").json()["reason"] == "chat"


# ---- metrics ---------------------------------------------------------------------------

def test_wilson_matches_known_values():
    low, high = wilson(0.5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    low, high = wilson(1.0, 10)
    assert low == pytest.approx(0.7225, abs=1e-3) and high == 1.0
    assert wilson(0.0, 10)[0] == 0.0 and wilson(0.5, 0) is None


def test_unsure_counts_as_not_scam():
    m = scam_metrics([("scam", "likely_scam"), ("scam", "unsure"), ("genuine", "unsure"), ("genuine", "likely_scam")])
    assert m["accuracy"]["value"] == 0.5 and m["precision"]["value"] == 0.5 and m["recall"]["value"] == 0.5
    assert m["f1"] == 0.5
    assert m["confusion"]["scam"] == {"likely_scam": 1, "unsure": 1}


def test_unreadable_answers_are_never_correct():
    m = scam_metrics([("genuine", None), ("scam", None), ("genuine", "likely_genuine"), ("scam", "likely_scam")])
    assert m["accuracy"]["value"] == 0.5 and m["unreadable"] == 2 and m["recall"]["value"] == 0.5
    assert m["confusion"]["genuine"]["unreadable"] == 1


def test_empty_denominators_are_none_not_zero():
    m = scam_metrics([("genuine", "likely_genuine")])
    assert m["precision"]["value"] is None and m["recall"]["value"] is None and m["f1"] is None


def test_repeats_do_not_narrow_the_interval():
    once = scam_metrics([("scam", "likely_scam")] * 10)
    three_times = scam_metrics([("scam", "likely_scam")] * 30, repeats=3)
    assert once["accuracy"]["low"] == pytest.approx(three_times["accuracy"]["low"])
    assert three_times["accuracy"]["n"] == 10


def test_quick_classification_compares_the_same_rows():
    rows = [{"label": "likely_scam", "base": "likely_genuine", "adapter": "likely_scam", "text": "a"},
            {"label": "likely_genuine", "base": None, "adapter": "likely_genuine", "text": "b"}]
    out = quick_classification_metrics({"status": "ok", "source": "validation", "total_rows": 2, "rows": rows})
    assert out["models"]["adapter"]["accuracy"]["value"] == 1.0 and out["models"]["base"]["accuracy"]["value"] == 0.0
    assert any("Only 2 rows" in w for w in out["warnings"])
    assert quick_classification_metrics({"status": "failed", "error": "x"}) == {"status": "failed", "error": "x"}


def _run(message_id, risk, model="m1", system="S4", repeat=1, error=None, **extra):
    return {"message_id": message_id, "model": model, "system": system, "repeat": repeat, "risk": risk, "error": error,
            "run_id": f"{message_id}-x", "tool_calls": 2, "tools_used": ["check_link"], "llm_calls": 3, "prompt_tokens": 100,
            "completion_tokens": 20, "latency_s": 1.5, "review_rounds": 0, "review_approved": True,
            "injection_detected": False, "verdict_via": "tool", **extra}


def test_crashed_runs_are_counted_but_not_scored():
    labels = {"a": "scam", "b": "genuine"}
    m = cell_metrics([_run("a", "likely_scam"), _run("b", "unsure", error="boom")], labels, 1)
    assert m["runs"] == 2 and m["errors"] == 1 and m["n"] == 1 and m["accuracy"]["value"] == 1.0
    assert m["tool_calls"] == 2 and m["tokens"] == 120 and m["verdict_via"] == {"tool": 1}


def test_examples_flag_disagreements_and_errors():
    doc = {"config": {"models": ["m1", "m2"], "systems": ["S4"], "repeats": 1},
           "messages": [{"id": "a", "label": "scam", "text": "x"}, {"id": "b", "label": "genuine", "text": "y"}],
           "runs": [_run("a", "likely_scam"), _run("a", "unsure", model="m2"),
                    _run("b", "likely_genuine"), _run("b", "unsure", model="m2", error="boom")]}
    out = with_metrics(doc)
    a, b = out["examples"]
    assert a["disagree"] and not a["has_error"] and not b["disagree"] and b["has_error"]
    assert set(out["cells"]) == {"m1 · S4", "m2 · S4"} and out["cells"]["m2 · S4"]["errors"] == 1


def test_cells_carry_the_agent_scorecard_from_each_runs_trace(tmp_path):
    trace = tmp_path / "a-x.jsonl"
    verdict = {"risk": "likely_scam", "findings": [{"claim": "Bad link.", "evidence": ["E1"]}],
               "could_not_check": [], "next_steps": []}
    trace.write_text("\n".join(json.dumps({"run_id": "a-x", "t": 0, "type": t, "data": d}) for t, d in [
        ("llm_call", {}), ("tool_call", {"id": "E1", "name": "check_link", "args": {"url": "http://x.test"},
                                         "result": {"ok": True}}),
        ("llm_call", {}), ("final", {"verdict": verdict})]) + "\n")
    doc = {"config": {"models": ["m1"], "systems": ["S4"], "repeats": 1},
           "messages": [{"id": "a", "label": "scam", "text": "Pay at http://x.test"}],
           "runs": [_run("a", "likely_scam", trace_path=str(trace))]}
    sc = with_metrics(doc)["cells"]["m1 · S4"]["scorecard"]
    assert sc["task_success"]["citation_grounded_rate"]["numerator"] == sc["task_success"]["citation_grounded_rate"]["denominator"] == 1
    assert sc["task_success"]["schema_valid_rate"]["rate"] == 1.0
    assert sc["tool_call_accuracy"]["tool_call_success_rate"]["denominator"] == 1
    assert sc["step_efficiency"]["goal_convergence_rate"]["rate"] == 1.0 and sc["step_efficiency"]["avg_steps"] == 2
    assert "estimated_cost_usd" not in sc["cost_and_latency"]


def _saved(cid, model, runs, messages=None, created="2026-11-07 20:00:00", mode="replay"):
    return {"id": cid, "status": "done", "created": created, "error": None,
            "test_set": {"name": "t.jsonl", "messages": 2},
            "config": {"models": [model], "systems": ["S4"], "repeats": 1, "disabled_tools": [], "tool_mode": mode},
            "warnings": [], "runs": runs,
            "messages": messages or [{"id": "a", "label": "scam", "text": "x"}, {"id": "b", "label": "genuine", "text": "y"}]}


def test_example_runs_name_their_cell():
    doc = _saved("c1", "m1", [_run("a", "likely_scam")])
    assert with_metrics(doc)["examples"][0]["runs"][0]["cell"] == "m1 · S4"


def test_merged_comparisons_put_each_model_side_by_side():
    one = _saved("c1", "m1", [_run("a", "likely_scam"), _run("b", "likely_genuine")])
    two = _saved("c2", "m2", [_run("a", "unsure", model="m2"), _run("b", "likely_genuine", model="m2")],
                 created="2026-11-07 21:00:00", mode="live")
    out = merge_comparisons([one, two])
    assert list(out["cells"]) == ["m1 · S4", "m2 · S4"] and out["sources"] == 2
    assert out["cells"]["m1 · S4"]["accuracy"]["value"] == 1.0 and out["cells"]["m2 · S4"]["accuracy"]["value"] == 0.5
    a, b = out["examples"]
    assert a["disagree"] and not b["disagree"] and {r["cell"] for r in a["runs"]} == {"m1 · S4", "m2 · S4"}
    assert out["config"]["tool_mode"] == "mixed" and any("Tool mode differs" in w for w in out["warnings"])


def test_the_same_model_twice_gets_the_run_time_in_its_name():
    one = _saved("c1", "m1", [_run("a", "likely_scam")])
    two = _saved("c2", "m1", [_run("a", "unsure")], created="2026-11-07 23:01:17")
    assert list(merge_comparisons([one, two])["cells"]) == ["m1 · S4", "m1 · S4 · 11-07 23:01"]


def test_the_same_model_twice_is_told_apart_by_its_comparison_name():
    one = _saved("c1", "m1", [_run("a", "likely_scam")])
    two = {**_saved("c2", "m1", [_run("a", "unsure")]), "name": "new quick_score"}
    assert list(merge_comparisons([one, two])["cells"]) == ["m1 · S4", "m1 · S4 · new quick_score"]


def test_merging_refuses_different_test_sets_and_too_many_cells():
    one = _saved("c1", "m1", [])
    other = _saved("c2", "m2", [], messages=[{"id": "a", "label": "scam", "text": "different"}])
    with pytest.raises(ValueError, match="different test sets"):
        merge_comparisons([one, other])
    with pytest.raises(ValueError, match="at most 8"):
        merge_comparisons([_saved(f"c{i}", f"m{i}", []) for i in range(9)])


def test_combined_route(client):
    for doc in (_saved("20260101-000000-aaaaaa", "m1", [_run("a", "likely_scam")]),
                _saved("20260101-000001-bbbbbb", "m2", [_run("a", "unsure", model="m2")]),
                _saved("20260101-000002-cccccc", "m3", [], messages=[{"id": "z", "label": "scam", "text": "q"}])):
        comparison._save(doc)
    ok = client.get("/api/evaluate/comparisons/combined?ids=20260101-000000-aaaaaa,20260101-000001-bbbbbb")
    assert ok.status_code == 200 and list(ok.json()["cells"]) == ["m1 · S4", "m2 · S4"]
    bad = client.get("/api/evaluate/comparisons/combined?ids=20260101-000000-aaaaaa,20260101-000002-cccccc")
    assert bad.status_code == 400 and "different test sets" in bad.json()["detail"]
    assert client.get("/api/evaluate/comparisons/combined?ids=20260101-000000-aaaaaa").status_code == 400
    assert client.get("/api/evaluate/comparisons/combined?ids=20260101-000000-aaaaaa,../x").status_code == 400
    assert client.get("/api/evaluate/comparisons/combined?ids=20260101-000000-aaaaaa,20260101-000009-ffffff").status_code == 404


def test_a_cell_without_runs_has_no_scorecard():
    doc = {"config": {"models": ["m1"], "systems": ["S4"], "repeats": 1},
           "messages": [{"id": "a", "label": "scam", "text": "x"}], "runs": []}
    assert with_metrics(doc)["cells"]["m1 · S4"]["scorecard"] is None


# ---- comparison ------------------------------------------------------------------------

def _scripted_batch(tmp_path):
    def fake(messages, cfg, tag, on_result):
        replies = []
        for m in messages:
            replies.append(call("quick_score", text=m["text"]))
            replies.append(submit("likely_scam" if m["label"] == "scam" else "likely_genuine",
                                  findings=[{"claim": "The wording.", "evidence": ["T1"]}]))
            if cfg.use_reviewer:
                replies.append(text('{"issues": []}'))
        return run_batch(messages, cfg.model_copy(update={"trace_dir": str(tmp_path)}), tag=tag,
                         llm=ScriptedLLM(replies), on_result=on_result)
    return fake


def test_comparison_runs_saves_and_reports(client, monkeypatch, tmp_path):
    monkeypatch.delenv("MCP_SERVER_CMD", raising=False)  # the mock tools, whatever .env says
    monkeypatch.setattr(comparison, "run_batch", _scripted_batch(tmp_path))
    sample = client.get("/api/evaluate/test-sets/sample").json()
    assert sample["messages"] == 10 and any("10 labelled messages" in w for w in sample["warnings"])
    job = client.post("/api/evaluate/comparisons", json={
        "test_set_id": sample["id"], "models": ["m1", "m2"], "systems": ["S3", "S4"], "repeats": 1}).json()
    events = events_of(client, job["id"])
    progress = [e["data"] for e in events if e["type"] == "progress"]
    assert progress[-1]["done"] == progress[-1]["total"] == 40
    assert events[-1]["data"]["status"] == "done"

    doc = client.get(f"/api/evaluate/comparisons/{job['id']}").json()
    assert doc["status"] == "done" and len(doc["runs"]) == 40 and doc["config"]["tool_mode"] == "mock"
    cell = doc["cells"]["m1 · S4"]
    assert cell["accuracy"]["value"] == 1.0 and cell["n"] == 10 and cell["accuracy"]["low"] < 0.8  # n=10 is honest
    assert cell["review_approval"]["value"] == 1.0 and doc["cells"]["m1 · S3"]["review_approval"]["n"] == 0
    assert any("10 labelled messages" in w for w in doc["warnings"]) and any("mock" in w for w in doc["warnings"])
    assert [c["id"] for c in client.get("/api/evaluate/comparisons").json()] == [job["id"]]
    assert len(list((tmp_path / "compare" / job["id"]).glob("*.jsonl"))) == 40  # one folder per comparison
    assert all(r["trace_path"] for r in doc["runs"])
    sc = cell["scorecard"]
    assert sc["total_runs"] == 10 and sc["tool_call_accuracy"]["tool_distribution"] == {"quick_score": 10}
    assert sc["task_success"]["citation_grounded_rate"]["rate"] == 1.0  # read from each run's trace


def test_comparison_can_be_cancelled_and_keeps_what_finished(client, monkeypatch, tmp_path, state):
    real = _scripted_batch(tmp_path)

    def cancel_after_first(messages, cfg, tag, on_result):
        def wrapped(i, m, r):
            state.jobs[job_id].cancel.set()
            on_result(i, m, r)
        return real(messages, cfg, tag, wrapped)

    monkeypatch.setattr(comparison, "run_batch", cancel_after_first)
    sample = client.get("/api/evaluate/test-sets/sample").json()
    job_id = "20260101-000000-abc123"
    monkeypatch.setattr(comparison, "new_comparison_id", lambda: job_id)
    client.post("/api/evaluate/comparisons", json={"test_set_id": sample["id"], "models": ["m1"], "systems": ["S3"]})
    end = events_of(client, job_id)[-1]["data"]
    assert end["status"] == "cancelled"
    doc = client.get(f"/api/evaluate/comparisons/{job_id}").json()
    assert doc["status"] == "cancelled" and len(doc["runs"]) == 1


def _cancelled_after_one(client, monkeypatch, tmp_path, state, job_id="20260101-000000-abc123"):
    real = _scripted_batch(tmp_path)

    def cancel_after_first(messages, cfg, tag, on_result):
        def wrapped(i, m, r):
            state.jobs[job_id].cancel.set()
            on_result(i, m, r)
        return real(messages, cfg, tag, wrapped)

    monkeypatch.setattr(comparison, "run_batch", cancel_after_first)
    monkeypatch.setattr(comparison, "new_comparison_id", lambda: job_id)
    sample = client.get("/api/evaluate/test-sets/sample").json()
    client.post("/api/evaluate/comparisons", json={"test_set_id": sample["id"], "models": ["m1"], "systems": ["S3", "S4"]})
    events_of(client, job_id)
    monkeypatch.setattr(comparison, "run_batch", _scripted_batch(tmp_path))
    return job_id


def test_cancelled_comparison_continues_with_only_the_missing_runs(client, monkeypatch, tmp_path, state):
    job_id = _cancelled_after_one(client, monkeypatch, tmp_path, state)
    row = client.get("/api/evaluate/comparisons").json()[0]
    assert row["status"] == "cancelled" and row["runs"] == 1 and row["total"] == 20

    seen = []
    real = comparison.run_batch
    monkeypatch.setattr(comparison, "run_batch", lambda messages, *a, **k: seen.append(len(messages)) or real(messages, *a, **k))
    job = client.post(f"/api/evaluate/comparisons/{job_id}/continue").json()
    assert job["id"] == job_id
    progress = [e["data"] for e in events_of(client, job_id) if e["type"] == "progress"]
    assert seen == [9, 10] and progress[0]["done"] == 2 and progress[-1]["done"] == progress[-1]["total"] == 20

    doc = client.get(f"/api/evaluate/comparisons/{job_id}").json()
    keys = [(r["message_id"], r["system"]) for r in doc["runs"]]
    assert doc["status"] == "done" and len(keys) == len(set(keys)) == 20
    assert client.post(f"/api/evaluate/comparisons/{job_id}/continue").status_code == 400  # nothing left


def test_continue_is_refused_when_the_agent_settings_changed(client, monkeypatch, tmp_path, state):
    job_id = _cancelled_after_one(client, monkeypatch, tmp_path, state)
    doc = comparison.load_comparison(job_id)
    assert doc["config"]["agent_settings"] == comparison.agent_settings(state.config())
    doc["config"]["agent_settings"]["tool_budget"] += 4
    comparison._save(doc)
    refused = client.post(f"/api/evaluate/comparisons/{job_id}/continue")
    assert refused.status_code == 409 and "tool_budget was" in refused.json()["detail"]
    assert len(comparison.load_comparison(job_id)["runs"]) == 1

    del doc["config"]["agent_settings"]  # saved before settings were recorded
    comparison._save(doc)
    refused = client.post(f"/api/evaluate/comparisons/{job_id}/continue")
    assert refused.status_code == 409 and "can't be checked" in refused.json()["detail"]
    assert client.post("/api/evaluate/comparisons/20260101-000009-ffffff/continue").status_code == 404


def test_continue_drops_the_partial_trace_of_the_message_that_was_cut_off(tmp_path):
    cfg = AgentConfig(trace_dir=str(tmp_path), trace_group="compare/x")
    partial = tmp_path / "compare" / "x" / "m1-x-c1-r1.jsonl"
    partial.parent.mkdir(parents=True)
    partial.write_text('{"type": "start"}\n')
    comparison._forget_traces(cfg, [{"id": "m1"}, {"id": "m2"}], "x-c1-r1")
    assert not partial.exists()


def test_comparison_cut_off_by_a_restart_says_so(client):
    test_set = {"name": "t", "messages": [{"id": "a", "text": "x", "label": "scam"}]}
    doc = comparison.new_document("20260101-000000-dead00", test_set, ["m"], ["S3"], 1, [], "mock", [])
    comparison._save(doc)
    assert client.get("/api/evaluate/comparisons").json()[0]["status"] == "interrupted"
    assert client.get(f"/api/evaluate/comparisons/{doc['id']}").json()["status"] == "interrupted"


def test_comparison_name_is_saved_and_can_be_changed(client, monkeypatch, tmp_path, state):
    monkeypatch.setattr(comparison, "run_batch", _scripted_batch(tmp_path))
    sample = client.get("/api/evaluate/test-sets/sample").json()
    body = {"test_set_id": sample["id"], "models": ["m1"], "systems": ["S3"]}
    assert client.post("/api/evaluate/comparisons", json={**body, "name": "x" * 81}).status_code == 422
    job = client.post("/api/evaluate/comparisons", json={**body, "name": "  old quick_score  "}).json()
    events_of(client, job["id"])
    assert client.get(f"/api/evaluate/comparisons/{job['id']}").json()["name"] == "old quick_score"
    assert client.get("/api/evaluate/comparisons").json()[0]["name"] == "old quick_score"

    renamed = client.patch(f"/api/evaluate/comparisons/{job['id']}", json={"name": "baseline"})
    assert renamed.status_code == 200 and renamed.json()["name"] == "baseline" and renamed.json()["status"] == "done"
    assert client.get(f"/api/evaluate/comparisons/{job['id']}").json()["name"] == "baseline"
    assert client.patch(f"/api/evaluate/comparisons/{job['id']}", json={"name": " "}).json()["name"] is None

    assert client.patch("/api/evaluate/comparisons/bad.id", json={"name": "a"}).status_code == 400
    assert client.patch("/api/evaluate/comparisons/20260101-000009-ffffff", json={"name": "a"}).status_code == 404
    release = threading.Event()
    state.start_job("comparison", "busy", lambda _job: release.wait(5), job_id="20260101-000008-eeeeee")
    running = client.patch("/api/evaluate/comparisons/20260101-000008-eeeeee", json={"name": "a"})
    release.set()
    assert running.status_code == 409 and "once it finishes" in running.json()["detail"]


def test_comparisons_saved_before_names_existed_still_load(client):
    doc = _saved("20260101-000000-aaaaaa", "m1", [_run("a", "likely_scam")])
    comparison._save(doc)
    assert client.get("/api/evaluate/comparisons").json()[0]["name"] is None
    assert client.get("/api/evaluate/comparisons/20260101-000000-aaaaaa").status_code == 200
    assert client.patch("/api/evaluate/comparisons/20260101-000000-aaaaaa", json={"name": "llama"}).json()["name"] == "llama"


def test_too_many_combinations_for_the_chart_colors_are_refused(client):
    sample = client.get("/api/evaluate/test-sets/sample").json()
    body = {"test_set_id": sample["id"], "models": list("abcde"), "systems": ["S3", "S4"]}
    assert client.post("/api/evaluate/comparisons", json=body).status_code == 400


def test_comparison_refuses_a_model_the_server_no_longer_offers(client, state, monkeypatch):
    """Switching the server to Qwen3 while Qwen2.5 was still ticked sent 30 investigations to a 404."""
    monkeypatch.setattr("web.state.list_models", lambda *a, **k: [{"id": "Qwen/Qwen3-14B", "parent": None}])
    sample = client.get("/api/evaluate/test-sets/sample").json()
    response = client.post("/api/evaluate/comparisons", json={
        "test_set_id": sample["id"], "models": ["Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3-14B"], "systems": ["S4"]})
    assert response.status_code == 400
    assert "Not served right now: Qwen/Qwen2.5-14B-Instruct" in response.json()["detail"]
    assert not state.running("comparison")


def test_only_one_comparison_at_a_time(client, state):
    sample = client.get("/api/evaluate/test-sets/sample").json()
    release = threading.Event()
    state.start_job("comparison", "busy", lambda job: release.wait(5))
    response = client.post("/api/evaluate/comparisons", json={"test_set_id": sample["id"], "models": ["m"], "systems": ["S3"]})
    release.set()
    assert response.status_code == 409


def test_typed_messages_compare_models_and_score_only_labelled_ones(client, monkeypatch, tmp_path):
    monkeypatch.delenv("MCP_SERVER_CMD", raising=False)
    monkeypatch.setattr(comparison, "run_batch", _scripted_batch(tmp_path))
    typed = client.post("/api/evaluate/test-sets/typed", json={"messages": [
        {"text": "Pay now at bad.test", "channel": "sms", "sender": " +65 8000 0000 ", "label": "scam"},
        {"text": "Lunch at 12?", "channel": "chat", "label": "genuine"},
        {"text": "Your parcel is held", "channel": "email", "sender": "Post <a@post.test>", "headers": "From: a@post.test"},
    ]}).json()
    assert typed["messages"] == 3 and typed["unlabelled"] == 1 and typed["name"] == "3 typed messages"
    assert any("1 of 3 messages has no label" in w for w in typed["warnings"])
    job = client.post("/api/evaluate/comparisons", json={"test_set_id": typed["id"], "models": ["m1", "m2"],
                                                          "systems": ["S3"]}).json()
    assert events_of(client, job["id"])[-1]["data"]["status"] == "done"
    doc = client.get(f"/api/evaluate/comparisons/{job['id']}").json()
    cell = doc["cells"]["m1 · S3"]
    assert cell["finished"] == 3 and cell["n"] == 2  # all three compared, two scored
    third = next(e for e in doc["examples"] if e["id"] == "t3")
    assert third["label"] is None and len(third["runs"]) == 2 and third["headers"] == "From: a@post.test"
    assert next(e for e in doc["examples"] if e["id"] == "t1")["sender"] == "+65 8000 0000"


def test_typed_messages_are_checked(client):
    assert client.post("/api/evaluate/test-sets/typed", json={"messages": []}).status_code == 422
    assert client.post("/api/evaluate/test-sets/typed", json={"messages": [{"text": ""}]}).status_code == 422
    assert client.post("/api/evaluate/test-sets/typed", json={"messages": [{"text": "x", "channel": "fax"}]}).status_code == 422
    unlabelled = client.post("/api/evaluate/test-sets/typed", json={"messages": [{"text": "x"}]}).json()
    assert any("not scored" in w for w in unlabelled["warnings"])
    sms = client.post("/api/evaluate/test-sets/typed", json={"messages": [{"text": "x", "headers": "From: y"}]}).json()
    assert sms["messages"] == 1  # headers only apply to email, so they are dropped for sms


def test_uploaded_test_set_checks(client):
    data = b"text,label\nPay now,scam\nHello,???\n"
    out = client.post("/api/evaluate/test-sets?filename=t.csv", content=data).json()
    assert out["messages"] == 1 and out["skipped_total"] == 1
    assert any("same label" in w for w in out["warnings"])
    assert client.post("/api/evaluate/test-sets?filename=t.csv", content=b"foo,bar\n1,2\n").status_code == 400


def test_overlap_with_training_data_warns(state):
    cluster = AliveCluster()
    train = {"messages": [{"role": "user", "content": "MESSAGE:\nDBS: Your account is locked. Verify at dbs-secure.co within 24h."},
                          {"role": "assistant", "content": "x"}]}
    cluster.files["/home/me/scratch/scamlens/runs/v1/dataset.jsonl"] = (json.dumps(train) + "\n").encode()
    state.cluster = cluster
    messages = [{"id": "a", "text": "DBS: your account is locked. Verify at dbs-secure.co within 24h.", "label": "scam"}]
    warnings = comparison.training_overlap_warnings(state, messages, [{"id": "v1", "parent": "base"}])
    assert warnings and "1 of 1" in warnings[0]
    state.cluster = None
    assert "could not be checked" in comparison.training_overlap_warnings(state, messages, [{"id": "v1", "parent": "base"}])[0]


def test_saved_results_refuse_path_tricks(client):
    assert client.get("/api/evaluate/comparisons/..%2f..%2fetc").status_code in (400, 404)
    assert client.get("/api/evaluate/comparisons/a.b").status_code == 400


def test_server_status_follows_the_job(client, state):
    cluster = AliveCluster(jobs="7|scamlens-llm|PENDING|0:00|8:00:00||(Priority)\n")
    state.cluster = cluster
    state.forget_status()
    assert client.get("/api/status").json()["server"]["state"] == "queued"
    cluster.queue = ""
    state.forget_status()
    assert client.get("/api/status").json()["server"]["state"] == "stopped"


class ServingCluster(AliveCluster):
    """A running server job whose log names its base model and port, with the tunnel and key stubbed."""

    def __init__(self, model, port=None, **kwargs):
        super().__init__(jobs="7|scamlens-llm|RUNNING|1:00|8:00:00|lucas|lucas\n", **kwargs)
        self.model, self.port, self.heads, self.tunnels = model, port, 0, []

    def run(self, command, timeout=60):
        if command.startswith("grep -a '^Node: '"):
            self.heads += 1
            if not self.model:
                return 0, "", ""
            return 0, f"Node: lucas  Model: {self.model}" + (f"  Port: {self.port}" if self.port else "") + "\n", ""
        return super().run(command, timeout)

    def open_tunnel(self, node, local_port=8000, remote_port=8000):
        self.tunnels.append((node, local_port, remote_port))

        class T:
            pass
        t = T()
        t.local_port, t.node, t.remote_port = local_port, node, remote_port
        return t

    def api_key(self):
        return "k"


@pytest.mark.parametrize("model, kwargs, parser", [
    ("Qwen/Qwen3-14B", {"enable_thinking": False}, "hermes"),
    ("mistralai/Ministral-3-14B-Instruct-2512", {}, "mistral"),
])
def test_requests_get_the_served_models_options(client, state, monkeypatch, model, kwargs, parser):
    monkeypatch.setattr("web.state.list_models", lambda *a, **k: [{"id": model, "parent": None}])
    state.cluster = ServingCluster(model)
    state.forget_status()
    server = client.get("/api/status").json()["server"]
    assert server["state"] == "ready" and server["model"] == model and server["tool_parser"] == parser
    assert state.config("S4").chat_template_kwargs == kwargs
    state.forget_status()
    client.get("/api/status")
    assert state.cluster.heads == 1  # the log is read once per job


def test_tunnel_goes_to_the_port_the_job_printed(client, state, monkeypatch):
    monkeypatch.setattr("web.state.list_models", lambda *a, **k: [{"id": "Qwen/Qwen3-14B", "parent": None}])
    state.cluster = ServingCluster("Qwen/Qwen3-14B", port=41234)
    state.local_port = 8001
    state.forget_status()
    server = client.get("/api/status").json()["server"]
    assert server["state"] == "ready" and server["port"] == 41234 and server["base_url"] == "http://localhost:8001/v1"
    assert state.cluster.tunnels == [("lucas", 8001, 41234)]


def test_a_job_from_before_the_port_line_uses_8000(client, state):
    state.cluster = ServingCluster("Qwen/Qwen3-14B")
    state.forget_status()
    client.get("/api/status")
    assert state.cluster.tunnels == [("lucas", 8000, 8000)]


def test_no_tunnel_until_the_job_has_printed_its_port(client, state):
    state.cluster = ServingCluster(None)
    state.forget_status()
    assert client.get("/api/status").json()["server"]["state"] == "loading"
    assert state.cluster.tunnels == [] and state.llm_overrides == {}


def test_the_log_is_read_again_while_the_server_does_not_answer(client, state):
    """A requeued job keeps its id but prints a new port, and the old tunnel then reaches nothing."""
    state.cluster = ServingCluster("Qwen/Qwen3-14B", port=41234)
    for _ in range(2):
        state.forget_status()
        assert client.get("/api/status").json()["server"]["state"] == "loading"
    assert state.cluster.heads == 2


def test_the_local_port_is_remembered_across_restarts(client, state, own_settings_file):
    assert client.get("/api/cluster/defaults").json()["local_port"] == 8000
    state.cluster = AliveCluster()
    response = client.post("/api/cluster/server/start", json={"model": "Qwen/Qwen3-14B", "local_port": 8001})
    assert response.status_code == 200, response.text
    assert json.loads(own_settings_file.read_text()) == {"local_port": 8001}
    restarted = AppState()
    assert restarted.local_port == 8001
    with TestClient(create_app(restarted), base_url=BASE) as c:
        assert c.get("/api/cluster/defaults").json()["local_port"] == 8001


@pytest.mark.parametrize("saved", ['{"local_port": 80}', '{"local_port": true}', "not json", '["x"]'])
def test_a_bad_saved_port_falls_back_to_8000(own_settings_file, saved):
    own_settings_file.write_text(saved)
    assert AppState().local_port == 8000


def test_chat_template_options_are_sent_only_when_set(monkeypatch):
    from agent.config import AgentConfig
    from agent.llm import LLM
    sent = []

    async def create(**kwargs):
        sent.append(kwargs)

    for options in ({"enable_thinking": False}, {}):
        llm = LLM(AgentConfig(base_url="http://localhost:1/v1", api_key="x", chat_template_kwargs=options))
        monkeypatch.setattr(llm.client.chat.completions, "create", create)
        asyncio.run(llm.chat([{"role": "user", "content": "hi"}]))
    assert sent[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "extra_body" not in sent[1]


# ---- downloaded models -----------------------------------------------------------------

class AliveCacheCluster(CacheCluster):
    alive = True
    user, host = "me", "origami"

    def close(self):
        pass


def test_models_are_listed_and_deleted(client, state):
    state.cluster = AliveCacheCluster()
    assert [m["id"] for m in client.get("/api/cluster/models").json()] == ["gpt2", QWEN]
    response = client.post("/api/cluster/models/delete", json={"model": QWEN})
    assert response.json() == {"deleted": QWEN, "freed_bytes": 29360128 * 1024}


def test_deleting_the_served_model_explains_itself(client, state):
    state.cluster = AliveCacheCluster(jobs="7|scamlens-llm|RUNNING|1:00|8:00:00|avenue|avenue\n", serve_head=f"Model: {QWEN}\n")
    response = client.post("/api/cluster/models/delete", json={"model": QWEN})
    assert response.status_code == 400 and "Stop the server first" in response.json()["detail"]
    assert not state.cluster.deletes()


class SetupCluster(AliveCacheCluster):
    def __init__(self, setup="failed", log="", **kwargs):
        super().__init__(setup=setup, **kwargs)
        self.log = log

    def setup_log(self, lines=40):
        return self.log


def test_a_gated_model_failure_is_named_in_the_setup_status(client, state):
    log = ("huggingface_hub.errors.GatedRepoError: 401 Client Error.\n\nCannot access gated repo for url "
           "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/0e9e39f/.gitattributes.\n"
           "Access to model meta-llama/Llama-3.1-8B-Instruct is restricted. You must have access to it.")
    state.cluster = SetupCluster(log=log)
    status = client.get("/api/cluster/setup").json()
    assert status["gated"] is True and status["gated_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    state.cluster = SetupCluster(log="GatedRepoError: 401\nCannot access gated repo")  # name cut off the tail
    status = client.get("/api/cluster/setup").json()
    assert status["gated"] is True and status["gated_model"] is None
    state.cluster = SetupCluster(log="pip: No space left on device")
    assert client.get("/api/cluster/setup").json()["gated"] is False


def test_setup_refuses_a_malformed_hf_token(client, state):
    state.cluster = SetupCluster(setup="not_started")
    response = client.post("/api/cluster/setup", json={"model": "meta-llama/Llama-3.1-8B-Instruct", "hf_token": "nope"})
    assert response.status_code == 400 and "Hugging Face token" in response.json()["detail"]
    assert not state.cluster.uploads
