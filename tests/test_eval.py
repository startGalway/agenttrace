"""评测框架：数据集校验、断言、Runner、报告。"""

from __future__ import annotations

import json

import pytest

from agenttrace.eval import (
    DatasetError,
    EvalContext,
    EvalRunner,
    Expected,
    evaluate,
    load_dataset,
    parse_dataset,
    to_markdown,
    validate_json_schema,
)
from agenttrace.eval.report import summary_dict
from agenttrace.store import TraceStore


# ---------------------------------------------------------------- 数据集
def test_load_dataset(tmp_path) -> None:
    path = tmp_path / "ds.yaml"
    path.write_text(
        """
name: demo
defaults:
  max_latency_ms: 1000
cases:
  - id: c1
    task: 计算 1+1
    expected:
      answer_contains: ["2"]
""",
        encoding="utf-8",
    )
    dataset = load_dataset(path)
    assert dataset.name == "demo"
    assert dataset.cases[0].id == "c1"
    merged = dataset.expected_for(dataset.cases[0])
    assert merged.max_latency_ms == 1000
    assert merged.answer_contains == ["2"]


def test_case_overrides_defaults() -> None:
    dataset = parse_dataset(
        {
            "name": "d",
            "defaults": {"max_cost_usd": 1.0, "max_steps": 5},
            "cases": [{"id": "c", "task": "t", "expected": {"max_cost_usd": 0.1}}],
        }
    )
    merged = dataset.expected_for(dataset.cases[0])
    assert merged.max_cost_usd == 0.1
    assert merged.max_steps == 5


def test_unknown_assertion_key_is_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset({"name": "d", "cases": [{"id": "c", "task": "t", "expected": {"nope": 1}}]})


def test_duplicate_case_ids_rejected() -> None:
    with pytest.raises(DatasetError):
        parse_dataset({"name": "d", "cases": [{"id": "c", "task": "a"}, {"id": "c", "task": "b"}]})


def test_missing_file() -> None:
    with pytest.raises(DatasetError):
        load_dataset("does_not_exist.yaml")


# ---------------------------------------------------------------- 断言
def _ctx(**kwargs) -> EvalContext:
    base = dict(
        answer="根据《差旅报销标准》：住宿 600 元",
        tool_sequence=["kb_search"],
        tool_calls=[{"name": "kb_search", "args": {"query": "差旅报销"}}],
        cost=0.0001,
        latency_ms=12.0,
        tokens=100,
        steps=2,
    )
    base.update(kwargs)
    return EvalContext(**base)


def test_answer_assertions() -> None:
    expected = Expected(
        answer_contains=["600"],
        answer_not_contains=["404"],
        answer_regex=r"\d+ 元",
    )
    results = evaluate(expected, _ctx())
    assert all(r.passed for r in results)

    failed = evaluate(Expected(answer_contains=["999"]), _ctx())
    assert not all(r.passed for r in failed)


def test_tool_sequence_modes() -> None:
    exact_ok = evaluate(Expected(tool_sequence=["kb_search"]), _ctx())
    assert all(r.passed for r in exact_ok)

    exact_fail = evaluate(Expected(tool_sequence=["calculator"]), _ctx())
    assert any(not r.passed for r in exact_fail)

    sub_ok = evaluate(
        Expected(tool_sequence=["kb_search"], tool_sequence_mode="subsequence"),
        _ctx(tool_sequence=["calculator", "kb_search"]),
    )
    assert all(r.passed for r in sub_ok)


def test_tool_args_and_call_rules() -> None:
    results = evaluate(
        Expected(
            tool_args_contain={"kb_search": {"query": "差旅"}},
            must_call=["kb_search"],
            must_not_call=["calculator"],
            min_tool_calls=1,
            max_tool_calls=1,
        ),
        _ctx(),
    )
    assert all(r.passed for r in results)

    bad = evaluate(Expected(tool_args_contain={"kb_search": {"query": "年假"}}), _ctx())
    assert any(not r.passed for r in bad)


def test_budget_assertions() -> None:
    results = evaluate(
        Expected(max_cost_usd=0.001, max_latency_ms=100, max_tokens=200, max_steps=3), _ctx()
    )
    assert all(r.passed for r in results)

    over = evaluate(Expected(max_cost_usd=0.0, max_tokens=1), _ctx())
    failed = [r.name for r in over if not r.passed]
    assert set(failed) == {"max_cost_usd", "max_tokens"}


def test_error_assertion() -> None:
    results = evaluate(Expected(), _ctx(error="boom"))
    assert results[0].name == "no_error"
    assert results[0].passed is False


def test_json_schema_assertion() -> None:
    schema = {
        "type": "object",
        "required": ["answer"],
        "properties": {"answer": {"type": "string", "minLength": 1}},
    }
    ok = evaluate(Expected(json_schema=schema), _ctx(answer='{"answer": "hi"}'))
    assert all(r.passed for r in ok)

    bad = evaluate(Expected(json_schema=schema), _ctx(answer="not json"))
    assert any(not r.passed for r in bad)


def test_validate_json_schema_errors() -> None:
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert validate_json_schema({"a": 1}, schema) == []
    errors = validate_json_schema({"a": "x"}, schema)
    assert errors and "期望类型" in errors[0]
    assert validate_json_schema({}, schema)  # 缺必填字段


# ---------------------------------------------------------------- Runner
def test_runner_all_pass(store: TraceStore) -> None:
    dataset = parse_dataset(
        {
            "name": "ds",
            "cases": [
                {
                    "id": "calc",
                    "task": "帮我计算 1250*3+99",
                    "expected": {"answer_contains": ["3849"], "tool_sequence": ["calculator"]},
                },
                {
                    "id": "kb",
                    "task": "差旅报销标准是多少？",
                    "expected": {"must_call": ["kb_search"], "answer_contains": ["600"]},
                },
            ],
        }
    )
    run = EvalRunner(store, project="test").run(dataset, provider="deterministic")
    assert run.total_cases == 2
    assert run.passed_cases == 2
    assert run.status == "completed"
    assert run.pass_rate == 1.0
    assert run.total_tokens > 0

    persisted = store.get_eval_run(run.run_id)
    assert persisted["status"] == "completed"
    results = store.get_eval_results(run.run_id)
    assert len(results) == 2
    assert all(r["trace_id"] for r in results)


def test_runner_detects_budget_regression(store: TraceStore) -> None:
    dataset = parse_dataset(
        {
            "name": "budget",
            "cases": [
                {
                    "id": "cost",
                    "task": "差旅报销标准是多少？",
                    "expected": {"max_cost_usd": 0.0},
                }
            ],
        }
    )
    run = EvalRunner(store, project="test").run(dataset)
    assert run.failed_cases == 1
    assert run.status == "failed"
    assert summary_dict(run)["failed_cases"] == ["cost"]

    md = to_markdown(run)
    assert "失败详情" in md
    assert "max_cost_usd" in md


def test_runner_scripted_provider(store: TraceStore) -> None:
    dataset = parse_dataset(
        {
            "name": "scripted",
            "cases": [
                {
                    "id": "s1",
                    "task": "随便",
                    "mock_script": [{"content": "脚本答案"}],
                    "expected": {"exact_answer": "脚本答案", "max_tool_calls": 0},
                }
            ],
        }
    )
    run = EvalRunner(store, project="test").run(dataset, provider="scripted")
    assert run.passed_cases == 1


def test_runner_case_filter(store: TraceStore) -> None:
    dataset = parse_dataset(
        {"name": "d", "cases": [{"id": "a", "task": "你好"}, {"id": "b", "task": "你好"}]}
    )
    run = EvalRunner(store, project="test").run(dataset, case_ids=["a"])
    assert run.total_cases == 1

    with pytest.raises(ValueError):
        EvalRunner(store, project="test").run(dataset, case_ids=["zzz"])


def test_runner_case_error_is_captured(store: TraceStore) -> None:
    dataset = parse_dataset(
        {
            "name": "d",
            "cases": [
                {
                    "id": "boom",
                    "task": "你好",
                    "mock_script": [{"raise": "上游 500"}],
                }
            ],
        }
    )
    run = EvalRunner(store, project="test").run(dataset, provider="scripted")
    assert run.failed_cases == 1
    result = run.results[0]
    assert result.error is not None
    assert result.trace_id


def test_eval_traces_are_recorded_for_replay(store: TraceStore, tracer) -> None:
    dataset = parse_dataset({"name": "d", "cases": [{"id": "a", "task": "帮我计算 1+1"}]})
    run = EvalRunner(store, project="test", tracer=tracer).run(dataset)
    trace_id = run.results[0].trace_id
    assert trace_id
    from agenttrace.replay import is_replayable, replay_trace

    assert is_replayable(store, trace_id)
    report = replay_trace(store, tracer, trace_id)
    assert report["diff"]["identical"] is True


def test_report_json_roundtrip(store: TraceStore) -> None:
    dataset = parse_dataset({"name": "d", "cases": [{"id": "a", "task": "你好"}]})
    run = EvalRunner(store, project="test").run(dataset)
    from agenttrace.eval.report import to_json

    data = json.loads(to_json(run))
    assert data["run_id"] == run.run_id
    assert data["results"][0]["case_id"] == "a"
