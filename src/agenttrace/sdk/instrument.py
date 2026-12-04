"""开箱即用的埋点封装：LLM 调用、工具调用、函数装饰器。"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from agenttrace.models import SpanKind
from agenttrace.providers.base import ChatRequest, ChatResponse, LLMProvider
from agenttrace.sdk.tracer import Tracer

MOCK_PROVIDERS = {"deterministic", "scripted", "mock", "fake", "replay"}


def trace_llm_call(
    tracer: Tracer,
    provider: LLMProvider,
    request: ChatRequest,
    *,
    span_name: str = "llm.call",
    attributes: dict[str, Any] | None = None,
) -> ChatResponse:
    """执行一次 LLM 调用并完整记录请求、响应、usage 与成本。"""
    ctx = tracer.llm_span(
        span_name,
        model=request.model,
        provider=getattr(provider, "name", None),
        input=request.to_payload(),
        attributes=attributes,
    )
    provider_name = (getattr(provider, "name", "") or "").lower()
    if provider_name in MOCK_PROVIDERS:
        ctx.set_attribute("mock", True)
    if "replay" in provider_name:
        ctx.set_attribute("replayed", True)
    ctx.set_attribute("message_count", len(request.messages))
    ctx.set_attribute("tool_count", len(request.tools or []))
    with ctx:
        response = provider.chat(request)
        ctx.set_llm_result(response, model=response.model or request.model)
        return response


def trace_tool_call(
    tracer: Tracer,
    runner: Any,
    tool_name: str,
    args: dict[str, Any],
    *,
    attributes: dict[str, Any] | None = None,
) -> Any:
    """执行一次工具调用并记录入参、结果与异常。"""
    ctx = tracer.tool_span(tool_name, args, attributes=attributes)
    if getattr(runner, "replaying", False):
        ctx.set_attribute("replayed", True)
    with ctx:
        result = runner.call(tool_name, args)
        ctx.set_output(result)
        return result


def traced(
    tracer: Tracer,
    name: str | None = None,
    *,
    kind: SpanKind = SpanKind.CHAIN,
    capture_args: bool = True,
    capture_result: bool = True,
) -> Callable:
    """函数装饰器：同步与 async 函数都支持。"""

    def decorator(fn: Callable) -> Callable:
        span_name = name or f"{fn.__module__}.{fn.__qualname__}"

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                ctx = tracer.span(
                    span_name,
                    kind=kind,
                    input={"args": args, "kwargs": kwargs} if capture_args else None,
                )
                with ctx:
                    result = await fn(*args, **kwargs)
                    if capture_result:
                        ctx.set_output(result)
                    return result

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            ctx = tracer.span(
                span_name,
                kind=kind,
                input={"args": args, "kwargs": kwargs} if capture_args else None,
            )
            with ctx:
                result = fn(*args, **kwargs)
                if capture_result:
                    ctx.set_output(result)
                return result

        return wrapper

    return decorator
