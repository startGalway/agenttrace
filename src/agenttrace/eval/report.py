"""评测报告渲染：Markdown（人看）+ JSON（CI 机器读）。"""

from __future__ import annotations

import json
from typing import Any

from agenttrace.eval.runner import EvalRunResult


def to_json(run: EvalRunResult, *, indent: int = 2) -> str:
    return json.dumps(run.to_dict(), ensure_ascii=False, indent=indent)


def to_markdown(run: EvalRunResult) -> str:
    lines: list[str] = []
    lines.append(f"# 评测报告：{run.dataset_name}")
    lines.append("")
    lines.append(f"- Run ID：`{run.run_id}`")
    lines.append(f"- Provider：`{run.provider}`　Model：`{run.model}`")
    lines.append(f"- 状态：**{run.status}**")
    lines.append(
        f"- 通过率：**{run.passed_cases}/{run.total_cases}（{run.pass_rate * 100:.1f}%）**"
    )
    lines.append(
        f"- 总成本：${run.total_cost:.6f}　总 token：{run.total_tokens}　"
        f"平均延迟：{run.avg_latency_ms:.1f} ms　P95：{run.p95_latency_ms:.1f} ms"
    )
    lines.append("")
    lines.append("## 用例结果")
    lines.append("")
    lines.append("| 用例 | 结果 | 工具序列 | 成本 | 延迟(ms) | trace |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for case in run.results:
        mark = "PASS" if case.passed else "FAIL"
        tools = " → ".join(case.tool_sequence) or "-"
        trace = f"`{case.trace_id[:12]}`" if case.trace_id else "-"
        lines.append(
            f"| {case.case_id} | {mark} | {tools} | ${case.cost:.6f} | "
            f"{case.latency_ms:.1f} | {trace} |"
        )

    failures = [c for c in run.results if not c.passed]
    if failures:
        lines.append("")
        lines.append("## 失败详情")
        for case in failures:
            lines.append("")
            lines.append(f"### {case.case_id}")
            if case.error:
                lines.append(f"- 运行异常：`{case.error}`")
            if case.answer:
                lines.append(f"- 实际答案：{case.answer[:300]}")
            for assertion in case.assertions:
                if assertion["passed"]:
                    continue
                lines.append(
                    f"- ❌ `{assertion['name']}`：{assertion['message']}"
                    f"（期望 `{_short(assertion['expected'])}`，"
                    f"实际 `{_short(assertion['actual'])}`）"
                )
    return "\n".join(lines) + "\n"


def summary_dict(run: EvalRunResult) -> dict[str, Any]:
    """给 CI 用的精简摘要。"""
    return {
        "run_id": run.run_id,
        "dataset": run.dataset_name,
        "status": run.status,
        "pass_rate": run.pass_rate,
        "passed": run.passed_cases,
        "failed": run.failed_cases,
        "total": run.total_cases,
        "total_cost": run.total_cost,
        "total_tokens": run.total_tokens,
        "p95_latency_ms": run.p95_latency_ms,
        "failed_cases": [c.case_id for c in run.results if not c.passed],
    }


def _short(value: Any, limit: int = 120) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"
