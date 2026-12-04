"""HTTP 服务：摄入、查询、重放、评测、鉴权。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agenttrace.agent import Agent
from agenttrace.providers import DeterministicProvider
from agenttrace.replay import RecordingProvider, RecordingToolRunner
from agenttrace.sdk import StoreExporter, Tracer
from agenttrace.server import create_app
from agenttrace.store import TraceStore

DATASET_YAML = """
name: api-ds
cases:
  - id: calc
    task: 帮我计算 1250*3+99
    expected:
      answer_contains: ["3849"]
      tool_sequence: [calculator]
"""


@pytest.fixture()
def client(tmp_path: Path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "api-ds.yaml").write_text(DATASET_YAML, encoding="utf-8")
    app = create_app(tmp_path / "api.db", datasets_dir=datasets, project="apitest")
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def recorded_trace(client, tmp_path: Path) -> str:
    """通过服务内的 store 直接写入一条带录制带的 trace。"""
    store: TraceStore = client.app.state.store
    tracer = Tracer(project="apitest", exporter=StoreExporter(store))
    agent = Agent(
        tracer,
        RecordingProvider(DeterministicProvider(), store),
        RecordingToolRunner(__import__("agenttrace.agent", fromlist=["default_tools"]).default_tools(), store),
    )
    result = agent.run("差旅报销标准是多少？另外帮我算一下 1250*3+99")
    return result.trace_id


def test_health_and_index(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert client.get("/").status_code == 200


def test_ingest_and_query(client: TestClient) -> None:
    payload = {
        "items": [
            {
                "type": "trace",
                "data": {
                    "trace_id": "a" * 32,
                    "name": "manual",
                    "project": "apitest",
                    "status": "ok",
                    "start_time": 1000.0,
                    "end_time": 1200.0,
                    "duration_ms": 200.0,
                    "input": {"task": "hi"},
                },
            },
            {
                "type": "span",
                "data": {
                    "span_id": "b" * 16,
                    "trace_id": "a" * 32,
                    "name": "llm.call",
                    "kind": "llm",
                    "status": "ok",
                    "start_time": 1000.0,
                    "end_time": 1100.0,
                    "duration_ms": 100.0,
                    "model": "deepseek-chat",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost": 0.001,
                    "seq": 1,
                },
            },
        ]
    }
    resp = client.post("/api/v1/ingest", json=payload)
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "traces": 1, "spans": 1}

    listed = client.get("/api/v1/traces", params={"project": "apitest"}).json()
    assert listed["total"] == 1
    assert listed["items"][0]["total_tokens"] == 15

    detail = client.get(f"/api/v1/traces/{'a' * 32}").json()
    assert len(detail["spans"]) == 1
    assert detail["spans"][0]["model"] == "deepseek-chat"

    stats = client.get("/api/v1/stats", params={"project": "apitest"}).json()
    assert stats["traces"] == 1
    assert stats["by_model"][0]["model"] == "deepseek-chat"

    assert client.get("/api/v1/projects").json()["items"] == ["apitest"]


def test_ingest_rejects_oversized_batch(client: TestClient) -> None:
    items = [{"type": "span", "data": {"span_id": str(i), "trace_id": "x"}} for i in range(5001)]
    resp = client.post("/api/v1/ingest", json={"items": items})
    assert resp.status_code == 413


def test_trace_not_found(client: TestClient) -> None:
    assert client.get("/api/v1/traces/nope").status_code == 404
    assert client.delete("/api/v1/traces/nope").status_code == 404


def test_replay_endpoint(client: TestClient, recorded_trace: str) -> None:
    resp = client.post(f"/api/v1/traces/{recorded_trace}/replay", json={"strict": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["diff"]["identical"] is True
    assert body["provider"]["misses"] == 0
    assert body["replay_trace_id"]

    detail = client.get(f"/api/v1/traces/{body['replay_trace_id']}").json()
    assert detail["trace"]["source"] == "replay"
    assert detail["trace"]["source_trace_id"] == recorded_trace

    cassettes = client.get(f"/api/v1/traces/{recorded_trace}/cassettes").json()
    assert cassettes["total"] >= 2


def test_replay_not_found(client: TestClient) -> None:
    resp = client.post("/api/v1/traces/zzz/replay", json={"strict": True})
    assert resp.status_code == 409


def test_agent_run_endpoint(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/agent/run",
        json={"task": "帮我计算 1250*3+99", "provider": "deterministic", "record": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "3849" in body["answer"]
    assert body["tool_sequence"] == ["calculator"]
    assert client.get(f"/api/v1/traces/{body['trace_id']}").status_code == 200


def test_datasets_and_eval_flow(client: TestClient) -> None:
    datasets = client.get("/api/v1/datasets").json()
    assert any(d["name"] == "api-ds" for d in datasets["items"])

    created = client.post(
        "/api/v1/evals/runs", json={"dataset": "api-ds", "provider": "deterministic"}
    )
    assert created.status_code == 202
    run_id = created.json()["run_id"]

    detail = None
    for _ in range(100):
        detail = client.get(f"/api/v1/evals/runs/{run_id}").json()
        if detail["status"] != "running":
            break
        time.sleep(0.05)
    assert detail["status"] == "completed"
    assert detail["passed_cases"] == 1
    assert detail["pass_rate"] == 1.0
    assert detail["results"][0]["case_id"] == "calc"

    report = client.get(f"/api/v1/evals/runs/{run_id}/report")
    assert report.status_code == 200
    assert "评测报告" in report.text

    runs = client.get("/api/v1/evals/runs").json()
    assert runs["total"] == 1


def test_dataset_path_traversal_blocked(client: TestClient) -> None:
    resp = client.post("/api/v1/evals/runs", json={"dataset": "../../etc/passwd"})
    assert resp.status_code == 400


def test_dataset_missing(client: TestClient) -> None:
    resp = client.post("/api/v1/evals/runs", json={"dataset": "nope"})
    assert resp.status_code == 404


def test_api_key_auth(tmp_path: Path) -> None:
    app = create_app(tmp_path / "auth.db", api_key="secret", datasets_dir=tmp_path)
    with TestClient(app) as c:
        assert c.get("/api/v1/health").status_code == 200  # 健康检查免鉴权
        assert c.get("/api/v1/traces").status_code == 401
        assert c.get("/api/v1/traces", headers={"X-API-Key": "secret"}).status_code == 200
        assert c.post("/api/v1/ingest", json={"items": []}).status_code == 401
