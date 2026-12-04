"""上下文传播：基于 contextvars，天然支持多线程与 asyncio 任务隔离。"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from agenttrace.models import Span, Trace


@dataclass
class TraceState:
    """一次 trace 的运行期状态：span 栈 + 序号计数器。"""

    trace: "Trace"
    spans: list["Span"] = field(default_factory=list)
    stack: list["Span"] = field(default_factory=list)
    seq: int = 0
    implicit: bool = False
    data: dict[str, Any] = field(default_factory=dict)

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq


_state: contextvars.ContextVar["TraceState | None"] = contextvars.ContextVar(
    "agenttrace_state", default=None
)
_span: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "agenttrace_span", default=None
)


def current_state() -> "TraceState | None":
    return _state.get()


def current_trace() -> "Trace | None":
    state = _state.get()
    return state.trace if state else None


def current_span() -> "Span | None":
    return _span.get()


def current_trace_id() -> str | None:
    trace = current_trace()
    return trace.trace_id if trace else None


def push_state(state: "TraceState") -> contextvars.Token:
    return _state.set(state)


def pop_state(token: contextvars.Token) -> None:
    _state.reset(token)


def push_span(span: "Span") -> contextvars.Token:
    return _span.set(span)


def pop_span(token: contextvars.Token) -> None:
    _span.reset(token)
