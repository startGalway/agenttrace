"""确定性重放：录制、命中、未命中、行为比对。"""

from __future__ import annotations

import pytest

from agenttrace.agent import Agent, default_tools
from agenttrace.providers import DeterministicProvider, ScriptedProvider
from agenttrace.replay import (
    RecordingProvider,
    RecordingToolRunner,
    ReplayMissError,
    ReplayingProvider,
    ReplayingToolRunner,
    diff_traces,
    is_replayable,
    replay_trace,
    summarize_trace,
)
from agenttrace.store import TraceStore


def test_replay_is_deterministic(store: TraceStore, tracer, recorded_agent: Agent) -> None:
    result = recorded_agent.run("差旅报销标准是多少？另外帮我算一下 1250*3+99")
    report = replay_trace(store, tracer, result.trace_id, tools=default_tools())

    assert report["provider"]["misses"] == 0
    assert report["tools"]["misses"] == 0
    diff = report["diff"]
    assert diff["identical"] is True
    assert diff["metrics"]["tokens_delta"] == 0
    assert diff["metrics"]["cost_delta"] == 0.0
    assert report["result"]["answer"] == result.answer
    assert report["result"]["tool_sequence"] == result.tool_sequence


def test_replay_trace_is_linked_and_marked(store: TraceStore, tracer, recorded_agent: Agent) -> None:
    result = recorded_agent.run("把 12 公斤换算成磅")
    report = replay_trace(store, tracer, result.trace_id, tools=default_tools())
    replayed = store.get_trace(report["replay_trace_id"])
    assert replayed is not None
    assert replayed.source.value == "replay"
    assert replayed.source_trace_id == result.trace_id
    assert replayed.tags["replay.of"] == result.trace_id


def test_replay_miss_raises_in_strict_mode(store: TraceStore, tracer) -> None:
    provider = RecordingProvider(
        ScriptedProvider([{"content": "第一次回答"}]), store
    )
    agent = Agent(tracer, provider, RecordingToolRunner(default_tools(), store))
    result = agent.run("你好")

    # 换一个工具集 → 工具 schema 变化 → 请求指纹变化 → 未命中
    from agenttrace.agent.tools import Tool, ToolRegistry

    other = ToolRegistry(
        [
            Tool(
                name="noop",
                description="空操作",
                parameters={"type": "object", "properties": {}},
                fn=lambda: {"ok": True},
            )
        ]
    )
    with pytest.raises(ReplayMissError):
        replay_trace(store, tracer, result.trace_id, tools=other, strict=True)


def test_replay_miss_falls_back_when_not_strict(store: TraceStore, tracer, recorded_agent: Agent) -> None:
    result = recorded_agent.run("你好")
    from agenttrace.agent.tools import Tool, ToolRegistry

    other = ToolRegistry(
        [
            Tool(
                name="noop",
                description="空操作",
                parameters={"type": "object", "properties": {}},
                fn=lambda: {"ok": True},
            )
        ]
    )
    report = replay_trace(
        store,
        tracer,
        result.trace_id,
        tools=other,
        strict=False,
        fallback_provider=DeterministicProvider(),
    )
    assert report["provider"]["misses"] >= 1
    assert report["replay_trace_id"]


def test_tool_cassette_replay_returns_recorded_result(store: TraceStore, tracer) -> None:
    provider = RecordingProvider(
        ScriptedProvider(
            [
                {"tool_calls": [{"name": "calculator", "arguments": {"expression": "2+2"}}]},
                {"content": "结果是 4"},
            ]
        ),
        store,
    )
    agent = Agent(tracer, provider, RecordingToolRunner(default_tools(), store))
    result = agent.run("计算 2+2")
    assert result.tool_sequence == ["calculator"]

    runner = ReplayingToolRunner(store, result.trace_id, default_tools())
    assert runner.call("calculator", {"expression": "2+2"}) == {
        "expression": "2+2",
        "result": 4.0,
    }
    with pytest.raises(ReplayMissError):
        runner.call("calculator", {"expression": "3+3"})


def test_replaying_provider_reports_error_from_cassette(store: TraceStore, tracer) -> None:
    provider = RecordingProvider(
        ScriptedProvider([{"raise": "上游 500"}]), store
    )
    agent = Agent(tracer, provider, RecordingToolRunner(default_tools(), store))
    from agenttrace.agent.loop import AgentRunError

    with pytest.raises(AgentRunError):
        agent.run("你好")

    traces, _ = store.list_traces()
    source_id = traces[0].trace_id
    cassettes = store.get_cassettes(source_id)
    assert cassettes and cassettes[0]["error"]

    from agenttrace.providers.base import ChatRequest, ProviderError

    replayer = ReplayingProvider(store, source_id)
    with pytest.raises(ProviderError):
        replayer.chat(ChatRequest.from_dict(cassettes[0]["request"]))


def test_diff_detects_behavior_change(store: TraceStore, tracer, recorded_agent: Agent) -> None:
    result = recorded_agent.run("帮我计算 1250*3+99")
    # 手工篡改原 trace 的工具序列，制造差异
    spans = store.get_spans(result.trace_id)
    for span in spans:
        if span.tool_name:
            span.tool_name = "kb_search"
    store.upsert_spans(spans)
    store.recompute_aggregates(result.trace_id)

    report = replay_trace(store, tracer, result.trace_id, tools=default_tools())
    assert report["diff"]["identical"] is False
    fields = {d["field"] for d in report["diff"]["differences"]}
    assert "tool_sequence" in fields


def test_summarize_and_is_replayable(store: TraceStore, recorded_agent: Agent) -> None:
    result = recorded_agent.run("你好")
    summary = summarize_trace(store, result.trace_id)
    assert summary["trace_id"] == result.trace_id
    assert summary["llm_calls"] >= 1
    assert is_replayable(store, result.trace_id) is True
    assert is_replayable(store, "nonexistent") is False


def test_diff_traces_missing(store: TraceStore) -> None:
    diff = diff_traces(store, "a", "b")
    assert diff["identical"] is False
