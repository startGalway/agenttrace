"""参考 Agent 与工具集。"""

from __future__ import annotations

import pytest

from agenttrace.agent import Agent, ToolError, ToolRegistry, calculator, default_tools, get_doc, kb_search, unit_convert
from agenttrace.agent.loop import AgentRunError
from agenttrace.providers import DeterministicProvider, ScriptedProvider


# ---------------------------------------------------------------- 工具
def test_calculator_basic() -> None:
    assert calculator("1250*3+99")["result"] == 3849
    assert calculator("2 ** 10")["result"] == 1024
    assert calculator("sqrt(16)")["result"] == 4


def test_calculator_rejects_unsafe_expression() -> None:
    with pytest.raises(ToolError):
        calculator("__import__('os').system('ls')")
    with pytest.raises(ToolError):
        calculator("1 +")


def test_kb_search_ranks_relevant_doc() -> None:
    result = kb_search("差旅报销标准")
    assert result["total"] >= 1
    assert result["results"][0]["doc_id"] == "DOC-001"
    assert result["results"][0]["score"] > 0


def test_kb_search_empty_query() -> None:
    with pytest.raises(ToolError):
        kb_search("   ")


def test_get_doc() -> None:
    doc = get_doc("doc-005")
    assert doc["doc_id"] == "DOC-005"
    with pytest.raises(ToolError):
        get_doc("DOC-999")


def test_unit_convert() -> None:
    assert unit_convert(12, "公斤", "磅")["result"] == pytest.approx(26.455471, rel=1e-5)
    assert unit_convert(100, "c", "f")["result"] == 212
    with pytest.raises(ToolError):
        unit_convert(1, "kg", "m")
    with pytest.raises(ToolError):
        unit_convert(1, "kg", "unknown")


def test_registry_schema_and_dispatch() -> None:
    registry = default_tools()
    names = registry.names()
    assert names == ["calculator", "get_doc", "kb_search", "unit_convert"]
    schemas = registry.list_schemas()
    assert {s["function"]["name"] for s in schemas} == set(names)
    assert registry.call("calculator", {"expression": "1+1"})["result"] == 2
    with pytest.raises(ToolError):
        registry.call("calculator", {"wrong": 1})
    with pytest.raises(ToolError):
        registry.call("nope", {})


# ---------------------------------------------------------------- Agent 循环
def test_agent_tool_then_answer(memory_tracer) -> None:
    provider = ScriptedProvider(
        [
            {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1250*3+99"}}]},
            {"content": "结果是 3849"},
        ]
    )
    agent = Agent(memory_tracer, provider)
    result = agent.run("帮我算 1250*3+99")
    assert result.answer == "结果是 3849"
    assert result.tool_sequence == ["calculator"]
    assert result.steps == 2
    assert result.stopped_reason == "final_answer"


def test_agent_records_tool_error_and_continues(memory_tracer) -> None:
    provider = ScriptedProvider(
        [
            {"tool_calls": [{"name": "calculator", "arguments": {"expression": "1/0"}}]},
            {"content": "除零了"},
        ]
    )
    agent = Agent(memory_tracer, provider)
    result = agent.run("计算 1/0")
    assert result.tool_errors == 1
    assert result.answer == "除零了"

    exporter = memory_tracer.exporter
    tool_span = next(s for s in exporter.spans() if s["kind"] == "tool")
    assert tool_span["status"] == "error"


def test_agent_respects_max_steps(memory_tracer) -> None:
    from agenttrace.agent import AgentConfig

    provider = ScriptedProvider(
        [{"tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}]}],
        loop=True,
    )
    agent = Agent(memory_tracer, provider, config=AgentConfig(max_steps=3))
    result = agent.run("循环调用")
    assert result.steps == 3
    assert result.stopped_reason == "max_steps"
    assert len(result.tool_sequence) == 3


def test_agent_provider_error_raises_with_trace_id(memory_tracer) -> None:
    provider = ScriptedProvider([{"raise": "上游超时"}])
    agent = Agent(memory_tracer, provider)
    with pytest.raises(AgentRunError) as exc:
        agent.run("你好")
    assert exc.value.trace_id


def test_agent_span_structure(memory_tracer) -> None:
    provider = DeterministicProvider()
    agent = Agent(memory_tracer, provider)
    result = agent.run("差旅报销标准是多少？")
    exporter = memory_tracer.exporter
    kinds = {s["kind"] for s in exporter.spans()}
    assert {"agent", "step", "llm", "tool", "guardrail"} <= kinds
    assert exporter.traces()[0]["trace_id"] == result.trace_id


def test_deterministic_provider_multi_tool(memory_tracer) -> None:
    agent = Agent(memory_tracer, DeterministicProvider())
    result = agent.run("差旅报销标准是多少？另外帮我算一下 1250*3+99")
    assert result.tool_sequence == ["calculator", "kb_search"]
    assert "3849" in result.answer
    assert "600" in result.answer


def test_deterministic_provider_no_tool(memory_tracer) -> None:
    agent = Agent(memory_tracer, DeterministicProvider())
    result = agent.run("你好")
    assert result.tool_sequence == []
    assert "mock" in result.answer


def test_custom_registry(memory_tracer) -> None:
    from agenttrace.agent import Tool

    registry = ToolRegistry(
        [
            Tool(
                name="echo",
                description="回声",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                fn=lambda text: {"echo": text},
            )
        ]
    )
    provider = ScriptedProvider(
        [
            {"tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]},
            {"content": "done"},
        ]
    )
    agent = Agent(memory_tracer, provider, registry)
    result = agent.run("echo hi")
    assert result.tool_sequence == ["echo"]
