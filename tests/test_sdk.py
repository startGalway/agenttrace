"""埋点 SDK：span 树、上下文传播、错误标记、成本核算、导出器。"""

from __future__ import annotations

import pytest

from agenttrace.models import SpanKind, Status
from agenttrace.sdk import InMemoryExporter, Tracer, pricing, traced
from agenttrace.sdk.exporters import JsonlFileExporter


def test_nested_spans_form_tree(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter
    with memory_tracer.trace("root", input={"a": 1}) as trace:
        with memory_tracer.span("outer"):
            with memory_tracer.span("inner", kind=SpanKind.TOOL):
                pass
        trace_id = trace.trace_id

    spans = exporter.spans()
    by_name = {s["name"]: s for s in spans}
    assert by_name["outer"]["parent_span_id"] is None
    assert by_name["inner"]["parent_span_id"] == by_name["outer"]["span_id"]
    assert all(s["trace_id"] == trace_id for s in spans)
    # 导出顺序按 span 结束先后（内层先结束），seq 反映创建顺序
    assert sorted(s["seq"] for s in spans) == [1, 2]

    trace_dict = exporter.traces()[0]
    assert trace_dict["span_count"] == 2
    assert trace_dict["status"] == Status.OK.value


def test_exception_marks_span_and_trace(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter
    with pytest.raises(ValueError):
        with memory_tracer.trace("boom"):
            with memory_tracer.span("step"):
                raise ValueError("bad")

    span = exporter.spans()[0]
    assert span["status"] == Status.ERROR.value
    assert span["error_type"] == "ValueError"
    assert "bad" in span["error"]
    assert span["events"][0]["name"] == "exception"

    trace = exporter.traces()[0]
    assert trace["status"] == Status.ERROR.value
    assert trace["error_count"] == 1


def test_implicit_trace_when_no_active_trace(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter
    with memory_tracer.span("standalone"):
        pass
    assert len(exporter.traces()) == 1
    assert exporter.traces()[0]["name"] == "standalone"


def test_context_is_isolated_between_threads(memory_tracer: Tracer) -> None:
    import threading

    exporter = memory_tracer.exporter

    def worker(idx: int) -> None:
        with memory_tracer.trace(f"t{idx}"):
            with memory_tracer.span(f"s{idx}"):
                pass

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    traces = exporter.traces()
    assert len(traces) == 4
    spans = exporter.spans()
    assert len(spans) == 4
    # 每个 span 必须归属于自己那条 trace
    for span in spans:
        owner = next(t for t in traces if t["trace_id"] == span["trace_id"])
        assert owner["name"] == span["name"].replace("s", "t")


def test_llm_result_records_usage_and_cost(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter
    with memory_tracer.trace("llm"):
        ctx = memory_tracer.llm_span(model="deepseek-chat", provider="mock")
        with ctx:
            ctx.set_llm_result(
                {
                    "content": "hi",
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
                    "finish_reason": "stop",
                }
            )

    span = exporter.spans()[0]
    assert span["total_tokens"] == 1500
    assert span["finish_reason"] == "stop"
    expected = pricing.estimate_cost("deepseek-chat", 1000, 500)
    assert span["cost"] == pytest.approx(expected)
    trace = exporter.traces()[0]
    assert trace["total_tokens"] == 1500
    assert trace["total_cost"] == pytest.approx(expected)


def test_unknown_model_flags_missing_pricing(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter
    with memory_tracer.trace("llm"):
        ctx = memory_tracer.llm_span(model="mystery-model")
        with ctx:
            ctx.set_llm_result({"usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    span = exporter.spans()[0]
    assert span["cost"] == 0.0
    assert span["attributes"]["pricing_missing"] is True


def test_traced_decorator_sync_and_async(memory_tracer: Tracer) -> None:
    exporter = memory_tracer.exporter

    @traced(memory_tracer, "add")
    def add(a: int, b: int) -> int:
        return a + b

    @traced(memory_tracer, "aadd")
    async def aadd(a: int, b: int) -> int:
        return a + b

    import asyncio

    with memory_tracer.trace("run"):
        assert add(1, 2) == 3
        assert asyncio.run(aadd(2, 3)) == 5

    names = [s["name"] for s in exporter.spans()]
    assert "add" in names and "aadd" in names
    add_span = next(s for s in exporter.spans() if s["name"] == "add")
    assert add_span["output"] == 3


def test_jsonl_exporter(tmp_path) -> None:
    path = tmp_path / "out.jsonl"
    tracer = Tracer(project="p", exporter=JsonlFileExporter(path))
    with tracer.trace("t"):
        with tracer.span("s"):
            pass
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_payload_is_truncated(memory_tracer: Tracer) -> None:
    memory_tracer.max_payload_bytes = 200
    exporter = memory_tracer.exporter
    with memory_tracer.trace("big", input={"blob": "x" * 5000}):
        pass
    trace = exporter.traces()[0]
    assert trace["input"]["__oversize__"] is True


def test_inmemory_exporter_is_default() -> None:
    tracer = Tracer()
    assert isinstance(tracer.exporter, InMemoryExporter)
