"""参考 Agent：带工具调用的最小循环，全链路已埋点。

它同时承担三个角色：
1. 平台自带的示例 Agent（demo / 看板演示数据）；
2. 评测与重放的被测对象；
3. 埋点 SDK 的用法范例。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agenttrace.agent.tools import ToolRunner, default_tools, to_json_text
from agenttrace.models import SpanKind, TraceSource, aggregate
from agenttrace.providers.base import (
    ChatRequest,
    LLMProvider,
    assistant_message,
    system_message,
    tool_message,
    user_message,
)
from agenttrace.sdk.instrument import trace_llm_call, trace_tool_call
from agenttrace.sdk.tracer import Tracer

DEFAULT_SYSTEM_PROMPT = (
    "你是一个企业助手。可以使用提供的工具查询知识库、读取文档、计算与单位换算。"
    "优先使用工具获取事实依据；工具返回结果后再给出简洁中文结论。"
)


@dataclass
class AgentConfig:
    model: str = "deepseek-chat"
    max_steps: int = 6
    temperature: float = 0.0
    max_tokens: int | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass
class AgentResult:
    answer: str
    trace_id: str
    steps: int = 0
    tool_sequence: list[str] = field(default_factory=list)
    stopped_reason: str = "final_answer"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    tool_errors: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "trace_id": self.trace_id,
            "steps": self.steps,
            "tool_sequence": self.tool_sequence,
            "stopped_reason": self.stopped_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost": self.cost,
            "latency_ms": self.latency_ms,
            "tool_errors": self.tool_errors,
            "error": self.error,
        }


class Agent:
    def __init__(
        self,
        tracer: Tracer,
        provider: LLMProvider,
        tools: ToolRunner | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.tracer = tracer
        self.provider = provider
        self.tools = tools if tools is not None else default_tools()
        self.config = config or AgentConfig()

    # ------------------------------------------------------------------
    def run(
        self,
        task: str,
        *,
        tags: dict[str, Any] | None = None,
        source: TraceSource = TraceSource.LIVE,
        source_trace_id: str | None = None,
        trace_name: str = "agent.run",
    ) -> AgentResult:
        cfg = self.config
        messages: list[dict[str, Any]] = [
            system_message(cfg.system_prompt),
            user_message(task),
        ]
        tool_sequence: list[str] = []
        tool_errors = 0
        answer = ""
        stopped_reason = "final_answer"
        steps = 0
        error: str | None = None

        trace_ctx = self.tracer.trace(
            trace_name,
            input={"task": task},
            tags={
                "agent.model": cfg.model,
                "agent.max_steps": cfg.max_steps,
                "agent.provider": getattr(self.provider, "name", "unknown"),
                "agent.tools": _tool_names(self.tools),
                **(tags or {}),
            },
            source=source,
            source_trace_id=source_trace_id,
        )

        try:
            with trace_ctx as trace:
                loop_ctx = self.tracer.span(
                    "agent.loop",
                    kind=SpanKind.AGENT,
                    input={"task": task, "max_steps": cfg.max_steps},
                )
                with loop_ctx:
                    for step in range(1, cfg.max_steps + 1):
                        steps = step
                        step_ctx = self.tracer.span(f"step.{step}", kind=SpanKind.STEP)
                        with step_ctx:
                            request = ChatRequest(
                                model=cfg.model,
                                messages=messages,
                                tools=self.tools.list_schemas(),
                                temperature=cfg.temperature,
                                max_tokens=cfg.max_tokens,
                            )
                            response = trace_llm_call(self.tracer, self.provider, request)
                            messages.append(
                                assistant_message(response.content, response.tool_calls)
                            )
                            if not response.has_tool_calls:
                                answer = (response.content or "").strip()
                                step_ctx.set_output({"final_answer": answer})
                                break

                            for call in response.tool_calls:
                                tool_sequence.append(call.name)
                                try:
                                    result = trace_tool_call(
                                        self.tracer, self.tools, call.name, call.arguments
                                    )
                                    content = to_json_text(result)
                                except Exception as exc:  # 工具错误回灌给模型，不中断循环
                                    tool_errors += 1
                                    content = json.dumps(
                                        {"error": f"{type(exc).__name__}: {exc}"},
                                        ensure_ascii=False,
                                    )
                                messages.append(tool_message(call.id, content, name=call.name))
                            step_ctx.set_output({"tool_calls": len(response.tool_calls)})
                    else:
                        stopped_reason = "max_steps"
                        answer = answer or "（已达到最大步数，未得到最终答案）"

                    guard_ctx = self.tracer.span("guardrail.output", kind=SpanKind.GUARDRAIL)
                    with guard_ctx:
                        guard_ctx.set_input({"answer": answer})
                        checks = {
                            "non_empty": bool(answer.strip()),
                            "within_step_budget": steps <= cfg.max_steps,
                            "tool_error_free": tool_errors == 0,
                        }
                        guard_ctx.set_attribute("checks", checks)
                        guard_ctx.set_output({"passed": all(checks.values())})

                agg = aggregate(trace_ctx.spans)
                trace_ctx.set_output(
                    {
                        "answer": answer,
                        "steps": steps,
                        "tool_sequence": tool_sequence,
                        "stopped_reason": stopped_reason,
                    }
                )
                return AgentResult(
                    answer=answer,
                    trace_id=trace.trace_id,
                    steps=steps,
                    tool_sequence=tool_sequence,
                    stopped_reason=stopped_reason,
                    prompt_tokens=agg["prompt_tokens"],
                    completion_tokens=agg["completion_tokens"],
                    total_tokens=agg["total_tokens"],
                    cost=agg["total_cost"],
                    latency_ms=trace_ctx.elapsed_ms(),
                    tool_errors=tool_errors,
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise AgentRunError(error, trace_id=trace_ctx.trace.trace_id) from exc


class AgentRunError(RuntimeError):
    def __init__(self, message: str, *, trace_id: str | None = None) -> None:
        super().__init__(message)
        self.trace_id = trace_id


def _tool_names(tools: ToolRunner) -> list[str]:
    try:
        schemas = tools.list_schemas()
    except Exception:  # pragma: no cover
        return []
    return [s.get("function", {}).get("name", "") for s in schemas]
