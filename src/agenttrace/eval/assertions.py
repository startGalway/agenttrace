"""断言引擎：把一次 agent 运行的结果与期望逐项比对。

断言分三类，对应评测的三个维度：
- 答案质量（contains / regex / exact / json_schema）
- 行为正确性（工具序列、参数、禁用工具）
- 资源预算（成本、延迟、token、步数）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from agenttrace.eval.dataset import Expected


@dataclass
class EvalContext:
    """一次运行的被评测数据。"""

    answer: str = ""
    tool_sequence: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cost: float = 0.0
    latency_ms: float = 0.0
    tokens: int = 0
    steps: int = 0
    error: str | None = None


@dataclass
class AssertionResult:
    name: str
    passed: bool
    message: str = ""
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
        }


def evaluate(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    results: list[AssertionResult] = []
    for check in _CHECKS:
        results.extend(check(expected, ctx))
    return results


# ---------------------------------------------------------------- 答案维度
def _check_error(_: Expected, ctx: EvalContext) -> list[AssertionResult]:
    return [
        AssertionResult(
            name="no_error",
            passed=ctx.error is None,
            message="运行无异常" if ctx.error is None else f"运行异常: {ctx.error}",
            actual=ctx.error,
        )
    ]


def _check_answer_contains(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.answer_contains:
        return []
    lowered = ctx.answer.lower()
    results = []
    for needle in expected.answer_contains:
        ok = needle.lower() in lowered
        results.append(
            AssertionResult(
                name="answer_contains",
                passed=ok,
                message=f"答案应包含 {needle!r}" if not ok else f"包含 {needle!r}",
                expected=needle,
                actual=ctx.answer[:300],
            )
        )
    return results


def _check_answer_not_contains(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.answer_not_contains:
        return []
    lowered = ctx.answer.lower()
    results = []
    for needle in expected.answer_not_contains:
        ok = needle.lower() not in lowered
        results.append(
            AssertionResult(
                name="answer_not_contains",
                passed=ok,
                message=f"答案不应包含 {needle!r}",
                expected=needle,
                actual=ctx.answer[:300],
            )
        )
    return results


def _check_answer_regex(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.answer_regex:
        return []
    try:
        ok = re.search(expected.answer_regex, ctx.answer, re.DOTALL) is not None
        message = "正则匹配成功" if ok else f"答案未匹配正则 {expected.answer_regex!r}"
    except re.error as exc:
        ok, message = False, f"正则表达式非法: {exc}"
    return [
        AssertionResult(
            name="answer_regex",
            passed=ok,
            message=message,
            expected=expected.answer_regex,
            actual=ctx.answer[:300],
        )
    ]


def _check_exact_answer(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if expected.exact_answer is None:
        return []
    ok = ctx.answer.strip() == expected.exact_answer.strip()
    return [
        AssertionResult(
            name="exact_answer",
            passed=ok,
            message="答案完全一致" if ok else "答案与期望不一致",
            expected=expected.exact_answer,
            actual=ctx.answer,
        )
    ]


def _check_json_schema(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.json_schema:
        return []
    payload = _extract_json(ctx.answer)
    if payload is None:
        return [
            AssertionResult(
                name="json_schema",
                passed=False,
                message="答案不是合法 JSON",
                expected=expected.json_schema,
                actual=ctx.answer[:300],
            )
        ]
    errors = validate_json_schema(payload, expected.json_schema)
    return [
        AssertionResult(
            name="json_schema",
            passed=not errors,
            message="JSON 结构符合 schema" if not errors else "; ".join(errors[:5]),
            expected=expected.json_schema,
            actual=payload,
        )
    ]


# ---------------------------------------------------------------- 行为维度
def _check_tool_sequence(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if expected.tool_sequence is None:
        return []
    if expected.tool_sequence_mode == "subsequence":
        ok = _is_subsequence(expected.tool_sequence, ctx.tool_sequence)
        mode = "子序列"
    else:
        ok = expected.tool_sequence == ctx.tool_sequence
        mode = "完全一致"
    return [
        AssertionResult(
            name="tool_sequence",
            passed=ok,
            message=f"工具序列{mode}" if ok else f"工具序列不满足{mode}",
            expected=expected.tool_sequence,
            actual=ctx.tool_sequence,
        )
    ]


def _check_tool_args(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.tool_args_contain:
        return []
    results = []
    for tool_name, wanted in expected.tool_args_contain.items():
        candidates = [c for c in ctx.tool_calls if c.get("name") == tool_name]
        if not candidates:
            results.append(
                AssertionResult(
                    name="tool_args_contain",
                    passed=False,
                    message=f"工具 {tool_name} 未被调用",
                    expected=wanted,
                    actual=None,
                )
            )
            continue
        matched = any(_args_contain(call.get("args") or {}, wanted) for call in candidates)
        results.append(
            AssertionResult(
                name="tool_args_contain",
                passed=matched,
                message=(
                    f"工具 {tool_name} 参数包含期望值"
                    if matched
                    else f"工具 {tool_name} 参数不满足期望"
                ),
                expected=wanted,
                actual=[c.get("args") for c in candidates],
            )
        )
    return results


def _check_must_call(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.must_call:
        return []
    return [
        AssertionResult(
            name="must_call",
            passed=tool in ctx.tool_sequence,
            message=f"必须调用 {tool}" if tool in ctx.tool_sequence else f"未调用 {tool}",
            expected=tool,
            actual=ctx.tool_sequence,
        )
        for tool in expected.must_call
    ]


def _check_must_not_call(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    if not expected.must_not_call:
        return []
    return [
        AssertionResult(
            name="must_not_call",
            passed=tool not in ctx.tool_sequence,
            message=f"不应调用 {tool}",
            expected=tool,
            actual=ctx.tool_sequence,
        )
        for tool in expected.must_not_call
    ]


def _check_tool_call_count(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    results = []
    count = len(ctx.tool_sequence)
    if expected.min_tool_calls is not None:
        results.append(
            AssertionResult(
                name="min_tool_calls",
                passed=count >= expected.min_tool_calls,
                message=f"工具调用次数 {count}，要求 >= {expected.min_tool_calls}",
                expected=expected.min_tool_calls,
                actual=count,
            )
        )
    if expected.max_tool_calls is not None:
        results.append(
            AssertionResult(
                name="max_tool_calls",
                passed=count <= expected.max_tool_calls,
                message=f"工具调用次数 {count}，要求 <= {expected.max_tool_calls}",
                expected=expected.max_tool_calls,
                actual=count,
            )
        )
    return results


# ---------------------------------------------------------------- 预算维度
def _budget_check(
    name: str, actual: float, limit: float | None, unit: str = ""
) -> list[AssertionResult]:
    if limit is None:
        return []
    ok = actual <= limit
    return [
        AssertionResult(
            name=name,
            passed=ok,
            message=f"{name}: {actual}{unit} <= {limit}{unit}" if ok else f"{name} 超限: {actual}{unit} > {limit}{unit}",
            expected=limit,
            actual=actual,
        )
    ]


def _check_budgets(expected: Expected, ctx: EvalContext) -> list[AssertionResult]:
    return [
        *_budget_check("max_cost_usd", round(ctx.cost, 10), expected.max_cost_usd, " USD"),
        *_budget_check("max_latency_ms", round(ctx.latency_ms, 3), expected.max_latency_ms, " ms"),
        *_budget_check("max_tokens", ctx.tokens, expected.max_tokens),
        *_budget_check("max_steps", ctx.steps, expected.max_steps),
    ]


_CHECKS: list[Callable[[Expected, EvalContext], list[AssertionResult]]] = [
    _check_error,
    _check_answer_contains,
    _check_answer_not_contains,
    _check_answer_regex,
    _check_exact_answer,
    _check_json_schema,
    _check_tool_sequence,
    _check_tool_args,
    _check_must_call,
    _check_must_not_call,
    _check_tool_call_count,
    _check_budgets,
]


# ---------------------------------------------------------------- 工具函数
def _is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    it = iter(haystack)
    return all(item in it for item in needle)


def _args_contain(actual: dict[str, Any], wanted: dict[str, Any]) -> bool:
    for key, value in wanted.items():
        if key not in actual:
            return False
        got = actual[key]
        if got == value:
            continue
        if isinstance(got, str) and isinstance(value, str) and value.lower() in got.lower():
            continue
        return False
    return True


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n", "", cleaned)
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # 尝试截取第一个 { ... } / [ ... ]
        for start, end in (("{", "}"), ("[", "]")):
            i, j = cleaned.find(start), cleaned.rfind(end)
            if i != -1 and j > i:
                try:
                    return json.loads(cleaned[i : j + 1])
                except Exception:
                    continue
    return None


def validate_json_schema(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """极简 JSON Schema 校验（type / required / properties / items / enum / 数值范围）。"""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type:
        type_map = {
            "object": dict,
            "array": list,
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "null": type(None),
        }
        py_type = type_map.get(expected_type)
        if py_type and not isinstance(instance, py_type):
            errors.append(f"{path}: 期望类型 {expected_type}，实际 {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: 值 {instance!r} 不在 enum {schema['enum']} 中")

    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: 缺少必填字段 {key}")
        for key, sub_schema in (schema.get("properties") or {}).items():
            if key in instance:
                errors.extend(validate_json_schema(instance[key], sub_schema, f"{path}.{key}"))

    if isinstance(instance, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(instance):
            errors.extend(validate_json_schema(item, schema["items"], f"{path}[{idx}]"))

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(f"{path}: 字符串长度 {len(instance)} < minLength {schema['minLength']}")

    return errors
