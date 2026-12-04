"""存储层：幂等写入、聚合、筛选、统计、录制带、评测记录。"""

from __future__ import annotations

import pytest

from agenttrace.models import Span, SpanKind, Status, Trace, TraceSource
from agenttrace.store import TraceStore


def _trace(trace_id: str = "t1", **kwargs) -> Trace:
    kwargs.setdefault("name", "agent.run")
    kwargs.setdefault("project", "p")
    return Trace(trace_id=trace_id, **kwargs)


def _span(trace_id: str = "t1", span_id: str = "s1", **kwargs) -> Span:
    kwargs.setdefault("name", "llm.call")
    kwargs.setdefault("kind", SpanKind.LLM)
    kwargs.setdefault("status", Status.OK)
    kwargs.setdefault("model", "deepseek-chat")
    kwargs.setdefault("start_time", 1000.0)
    kwargs.setdefault("end_time", 1100.0)
    kwargs.setdefault("duration_ms", 100.0)
    kwargs.setdefault("prompt_tokens", 10)
    kwargs.setdefault("completion_tokens", 5)
    kwargs.setdefault("total_tokens", 15)
    kwargs.setdefault("cost", 0.001)
    return Span(span_id=span_id, trace_id=trace_id, **kwargs)


def test_upsert_is_idempotent(store: TraceStore) -> None:
    store.upsert_trace(_trace())
    store.upsert_spans([_span()])
    store.upsert_spans([_span()])  # 重复上报
    spans = store.get_spans("t1")
    assert len(spans) == 1
    assert store.get_trace("t1") is not None


def test_aggregates_recomputed_from_spans(store: TraceStore) -> None:
    store.upsert_trace(_trace())
    store.upsert_spans(
        [
            _span(span_id="s1"),
            _span(span_id="s2", status=Status.ERROR, total_tokens=25, cost=0.002),
        ]
    )
    store.recompute_aggregates("t1")
    trace = store.get_trace("t1")
    assert trace is not None
    assert trace.span_count == 2
    assert trace.error_count == 1
    assert trace.total_tokens == 40
    assert trace.total_cost == pytest.approx(0.003)


def test_span_before_trace_creates_placeholder(store: TraceStore) -> None:
    store.upsert_spans([_span(trace_id="later")])
    placeholder = store.get_trace("later")
    assert placeholder is not None and placeholder.name == "pending"
    store.upsert_trace(_trace(trace_id="later", name="agent.run"))
    assert store.get_trace("later").name == "agent.run"


def test_ingest_batch(store: TraceStore) -> None:
    trace = _trace(trace_id="b1")
    span = _span(trace_id="b1", span_id="bs1")
    result = store.ingest(
        [
            {"type": "span", "data": span.to_dict()},
            {"type": "trace", "data": trace.to_dict()},
        ]
    )
    assert result == {"traces": 1, "spans": 1}
    assert store.get_trace("b1").span_count == 1


def test_list_filters_and_pagination(store: TraceStore) -> None:
    for i in range(5):
        store.upsert_trace(
            _trace(
                trace_id=f"t{i}",
                start_time=1000.0 + i,
                status=Status.ERROR if i % 2 else Status.OK,
                source=TraceSource.EVAL if i == 4 else TraceSource.LIVE,
                total_cost=0.01 * i,
                input={"task": f"task-{i}"},
            )
        )
    items, total = store.list_traces(project="p", limit=2)
    assert total == 5 and len(items) == 2
    assert items[0].trace_id == "t4"  # 按开始时间倒序

    errors, total_err = store.list_traces(project="p", status="error")
    assert total_err == 2

    evals, total_eval = store.list_traces(project="p", source="eval")
    assert total_eval == 1 and evals[0].trace_id == "t4"

    found, _ = store.list_traces(project="p", q="task-3")
    assert [t.trace_id for t in found] == ["t3"]

    costly, _ = store.list_traces(project="p", min_cost=0.03)
    assert {t.trace_id for t in costly} == {"t3", "t4"}


def test_stats(store: TraceStore) -> None:
    store.upsert_trace(_trace(trace_id="x1", duration_ms=100.0, total_cost=0.001, total_tokens=10))
    store.upsert_trace(
        _trace(trace_id="x2", duration_ms=300.0, total_cost=0.002, total_tokens=20, status=Status.ERROR)
    )
    store.upsert_spans(
        [
            _span(trace_id="x1", span_id="a1", tool_name=None),
            Span(
                span_id="a2",
                trace_id="x1",
                name="tool.kb_search",
                kind=SpanKind.TOOL,
                status=Status.OK,
                start_time=1.0,
                end_time=2.0,
                duration_ms=1.0,
                tool_name="kb_search",
            ),
        ]
    )
    stats = store.stats(project="p")
    assert stats["traces"] == 2
    assert stats["errors"] == 1
    assert stats["error_rate"] == 0.5
    assert stats["p95_latency_ms"] == 300.0
    assert stats["by_model"][0]["model"] == "deepseek-chat"
    assert stats["by_tool"][0]["tool"] == "kb_search"
    assert stats["by_day"]


def test_delete_trace_removes_spans(store: TraceStore) -> None:
    store.upsert_trace(_trace())
    store.upsert_spans([_span()])
    assert store.delete_trace("t1") is True
    assert store.get_trace("t1") is None
    assert store.get_spans("t1") == []
    assert store.delete_trace("t1") is False


def test_cassettes(store: TraceStore) -> None:
    store.add_cassette(
        trace_id="t1", kind="llm", seq=1, request_hash="h1", request={"a": 1}, response={"b": 2}
    )
    hit = store.find_cassette("t1", "llm", "h1")
    assert hit is not None and hit["response"] == {"b": 2}
    assert store.find_cassette("t1", "tool", "h1") is None
    assert len(store.get_cassettes("t1")) == 1


def test_eval_run_lifecycle(store: TraceStore) -> None:
    store.create_eval_run(
        {
            "run_id": "run1",
            "dataset_name": "ds",
            "provider": "deterministic",
            "total_cases": 2,
            "started_at": 1.0,
        }
    )
    store.add_eval_result("run1", {"case_id": "c1", "passed": True, "cost": 0.1, "tokens": 10})
    store.add_eval_result("run1", {"case_id": "c2", "passed": False, "cost": 0.2, "tokens": 20})
    store.finalize_eval_run("run1", status="failed", passed_cases=1, failed_cases=1)

    run = store.get_eval_run("run1")
    assert run["status"] == "failed"
    assert run["passed_cases"] == 1
    results = store.get_eval_results("run1")
    assert [r["passed"] for r in results] == [True, False]
    runs, total = store.list_eval_runs()
    assert total == 1 and runs[0]["run_id"] == "run1"


def test_events_are_stored(store: TraceStore) -> None:
    span = _span(span_id="e1")
    span.add_event("retry", attempt=2)
    store.upsert_trace(_trace())
    store.upsert_spans([span])
    loaded = store.get_spans("t1")[0]
    assert loaded.events[0].name == "retry"
    assert loaded.events[0].attributes["attempt"] == 2


def test_projects(store: TraceStore) -> None:
    store.upsert_trace(_trace(trace_id="p1"))
    store.upsert_trace(Trace(trace_id="p2", name="n", project="other"))
    assert store.projects() == ["other", "p"]
