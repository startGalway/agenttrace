"""追踪 SDK 核心：Tracer / SpanContext / TraceContext。

用法::

    tracer = Tracer(project="demo", exporter=StoreExporter(store))

    with tracer.trace("agent.run", input={"task": task}) as trace:
        with tracer.span("plan", kind=SpanKind.CHAIN):
            ...
        with tracer.llm_span(model="deepseek-chat") as span:
            resp = provider.chat(req)
            span.set_llm_result(resp)
        with tracer.tool_span("calculator", {"expression": "1+1"}) as span:
            span.set_output(2)

语义约定：
- span 父子关系由 contextvars 中的 span 栈决定，嵌套即父子；
- span 结束即导出，trace 结束时导出 trace 并写入聚合指标；
- 任何导出异常都被吞掉并告警，埋点不影响业务。
"""

from __future__ import annotations

import logging
from typing import Any

from agenttrace import jsonutil
from agenttrace.ids import now_ms
from agenttrace.models import Span, SpanKind, Status, Trace, TraceSource, aggregate
from agenttrace.sdk import context
from agenttrace.sdk import pricing
from agenttrace.sdk.context import TraceState
from agenttrace.sdk.exporters import Exporter, InMemoryExporter

logger = logging.getLogger("agenttrace.sdk")


class Tracer:
    def __init__(
        self,
        project: str = "default",
        exporter: Exporter | None = None,
        *,
        service: str | None = None,
        tags: dict[str, Any] | None = None,
        max_payload_bytes: int = 200_000,
    ) -> None:
        self.project = project
        self.exporter: Exporter = exporter or InMemoryExporter()
        self.service = service
        self.tags = dict(tags or {})
        self.max_payload_bytes = max_payload_bytes

    # ------------------------------------------------------------------ API
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        tags: dict[str, Any] | None = None,
        source: TraceSource = TraceSource.LIVE,
        source_trace_id: str | None = None,
        trace_id: str | None = None,
    ) -> "TraceContext":
        trace = Trace(
            name=name,
            project=self.project,
            input=jsonutil.limit_size(input, self.max_payload_bytes),
            tags={**self.tags, **(tags or {})},
            source=source,
            source_trace_id=source_trace_id,
        )
        if trace_id:
            trace.trace_id = trace_id
        state = TraceState(trace=trace)
        return TraceContext(self, state)

    def span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.CHAIN,
        input: Any = None,
        attributes: dict[str, Any] | None = None,
    ) -> "SpanContext":
        state = context.current_state()
        state_token = None
        if state is None:
            # 没有活跃 trace 时自动开一个隐式 trace，保证埋点不丢
            trace = Trace(name=name, project=self.project, tags=dict(self.tags))
            state = TraceState(trace=trace, implicit=True)
            state_token = context.push_state(state)
        parent = state.stack[-1] if state.stack else None
        span = Span(
            trace_id=state.trace.trace_id,
            parent_span_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            input=jsonutil.limit_size(input, self.max_payload_bytes),
            attributes=dict(attributes or {}),
            seq=state.next_seq(),
        )
        if self.service:
            span.attributes.setdefault("service", self.service)
        state.spans.append(span)
        return SpanContext(self, span, state, state_token)

    def llm_span(
        self,
        name: str = "llm.call",
        *,
        model: str | None = None,
        provider: str | None = None,
        input: Any = None,
        attributes: dict[str, Any] | None = None,
    ) -> "SpanContext":
        ctx = self.span(name, kind=SpanKind.LLM, input=input, attributes=attributes)
        ctx.span.model = model
        ctx.span.provider = provider
        return ctx

    def tool_span(
        self,
        tool_name: str,
        args: Any = None,
        *,
        name: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> "SpanContext":
        ctx = self.span(
            name or f"tool.{tool_name}",
            kind=SpanKind.TOOL,
            input=args,
            attributes=attributes,
        )
        ctx.span.tool_name = tool_name
        ctx.span.tool_args = jsonutil.to_jsonable(args)
        return ctx

    # ------------------------------------------------------------------ 便捷
    @property
    def current_trace(self) -> Trace | None:
        return context.current_trace()

    @property
    def current_span(self) -> Span | None:
        return context.current_span()

    def flush(self) -> None:
        try:
            self.exporter.flush()
        except Exception:  # pragma: no cover
            logger.warning("exporter flush failed", exc_info=True)

    def shutdown(self) -> None:
        try:
            self.exporter.shutdown()
        except Exception:  # pragma: no cover
            logger.warning("exporter shutdown failed", exc_info=True)

    # ------------------------------------------------------------------ 内部
    def _export(self, items: list[dict[str, Any]]) -> None:
        try:
            self.exporter.export(items)
        except Exception:
            logger.warning("export failed, dropping %d items", len(items), exc_info=True)

    def _finalize_trace(self, state: TraceState) -> None:
        trace = state.trace
        agg = aggregate(state.spans)
        trace.prompt_tokens = agg["prompt_tokens"]
        trace.completion_tokens = agg["completion_tokens"]
        trace.total_tokens = agg["total_tokens"]
        trace.total_cost = agg["total_cost"]
        trace.span_count = agg["span_count"]
        trace.error_count = agg["error_count"]
        if trace.status == Status.RUNNING:
            trace.status = Status.ERROR if (trace.error or trace.error_count) else Status.OK
        self._export([{"type": "trace", "data": trace.to_dict()}])


class SpanContext:
    """span 的上下文管理器，同时也可以脱离 with 直接使用（需手动 end）。"""

    def __init__(
        self,
        tracer: Tracer,
        span: Span,
        state: TraceState,
        state_token: Any = None,
    ) -> None:
        self._tracer = tracer
        self.span = span
        self._state = state
        self._state_token = state_token
        self._span_token: Any = None
        self._entered = False

    # ---- 上下文管理 ----
    def __enter__(self) -> Span:
        self._entered = True
        self._state.stack.append(self.span)
        self._span_token = context.push_span(self.span)
        return self.span

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.span.set_error(exc)
            self.span.add_event("exception", type=type(exc).__name__, message=str(exc)[:500])
        self._pop()
        self.end()
        return False

    def _pop(self) -> None:
        if self._entered and self.span in self._state.stack:
            self._state.stack.remove(self.span)
        if self._span_token is not None:
            context.pop_span(self._span_token)
            self._span_token = None

    # ---- 写入 ----
    def set_input(self, value: Any) -> None:
        self.span.input = jsonutil.limit_size(value, self._tracer.max_payload_bytes)

    def set_output(self, value: Any) -> None:
        self.span.output = jsonutil.limit_size(value, self._tracer.max_payload_bytes)

    def set_attribute(self, key: str, value: Any) -> None:
        self.span.set_attribute(key, value)

    def add_event(self, name: str, **attributes: Any) -> None:
        self.span.add_event(name, **attributes)

    def set_error(self, exc: BaseException | str) -> None:
        self.span.set_error(exc)

    def set_llm_result(self, response: Any, *, model: str | None = None, provider: str | None = None) -> None:
        """记录 LLM 响应：内容、usage、成本、finish_reason。"""
        span = self.span
        if model:
            span.model = model
        if provider:
            span.provider = provider

        prompt_tokens = completion_tokens = 0
        finish_reason: str | None = None
        if isinstance(response, dict):
            usage = response.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            finish_reason = response.get("finish_reason")
            if span.model is None:
                span.model = response.get("model")
        else:
            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            finish_reason = getattr(response, "finish_reason", None)
            if span.model is None:
                span.model = getattr(response, "model", None)

        span.prompt_tokens = prompt_tokens
        span.completion_tokens = completion_tokens
        span.total_tokens = prompt_tokens + completion_tokens
        span.finish_reason = finish_reason
        span.cost = pricing.estimate_cost(span.model, prompt_tokens, completion_tokens)
        if span.model and not pricing.has_pricing(span.model):
            span.attributes["pricing_missing"] = True
        self.set_output(response)

    def end(self, status: Status | None = None) -> None:
        if self.span.end_time is not None:
            return
        self.span.end(status)
        self._tracer._export([{"type": "span", "data": self.span.to_dict()}])
        state = self._state
        if state.implicit and not state.stack:
            state.trace.end()
            self._tracer._finalize_trace(state)
            if self._state_token is not None:
                context.pop_state(self._state_token)
                self._state_token = None


class TraceContext:
    def __init__(self, tracer: Tracer, state: TraceState) -> None:
        self._tracer = tracer
        self.state = state
        self.trace = state.trace
        self._token: Any = None

    def __enter__(self) -> Trace:
        self._token = context.push_state(self.state)
        return self.trace

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.trace.set_error(exc)
        self.trace.end()
        self._tracer._finalize_trace(self.state)
        if self._token is not None:
            context.pop_state(self._token)
            self._token = None
        return False

    # ---- 写入 ----
    def set_input(self, value: Any) -> None:
        self.trace.input = jsonutil.limit_size(value, self._tracer.max_payload_bytes)

    def set_output(self, value: Any) -> None:
        self.trace.output = jsonutil.limit_size(value, self._tracer.max_payload_bytes)

    def set_tag(self, key: str, value: Any) -> None:
        self.trace.tags[key] = jsonutil.to_jsonable(value)

    @property
    def spans(self) -> list[Span]:
        return self.state.spans

    def elapsed_ms(self) -> float:
        return round(now_ms() - self.trace.start_time, 3)
