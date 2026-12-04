"""核心数据模型：Trace / Span / SpanEvent。

设计要点：
- span 以 (trace_id, seq) 排序，seq 为 trace 内单调序号，保证重放与比对时顺序稳定；
- LLM 相关字段（model/usage/cost）与工具字段（tool_name/tool_args）内联在 span 上，
  避免多表 join，前端可直接渲染；
- 所有 payload 在落库前经过 jsonutil 裁剪，避免大对象撑爆存储。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from agenttrace import jsonutil
from agenttrace.ids import new_span_id, new_trace_id, now_ms


class SpanKind(str, enum.Enum):
    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"
    CHAIN = "chain"
    STEP = "step"
    GUARDRAIL = "guardrail"
    EVALUATOR = "evaluator"


class Status(str, enum.Enum):
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"


class TraceSource(str, enum.Enum):
    LIVE = "live"
    REPLAY = "replay"
    EVAL = "eval"


@dataclass
class SpanEvent:
    name: str
    timestamp: float
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "timestamp": self.timestamp,
            "attributes": jsonutil.to_jsonable(self.attributes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpanEvent":
        return cls(
            name=data.get("name", ""),
            timestamp=float(data.get("timestamp") or 0.0),
            attributes=data.get("attributes") or {},
        )


@dataclass
class Span:
    span_id: str = field(default_factory=new_span_id)
    trace_id: str = ""
    parent_span_id: str | None = None
    name: str = ""
    kind: SpanKind = SpanKind.CHAIN
    status: Status = Status.RUNNING
    start_time: float = field(default_factory=now_ms)
    end_time: float | None = None
    duration_ms: float | None = None
    input: Any = None
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    # LLM 维度
    model: str | None = None
    provider: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    finish_reason: str | None = None
    # 工具维度
    tool_name: str | None = None
    tool_args: Any = None
    seq: int = 0
    events: list[SpanEvent] = field(default_factory=list)

    # ---- 生命周期 ----
    def end(self, status: Status | None = None) -> None:
        if self.end_time is not None:
            return
        self.end_time = now_ms()
        self.duration_ms = round(self.end_time - self.start_time, 3)
        if status is not None:
            self.status = status
        elif self.status == Status.RUNNING:
            self.status = Status.ERROR if self.error else Status.OK

    def set_error(self, exc: BaseException | str) -> None:
        if isinstance(exc, BaseException):
            self.error = f"{type(exc).__name__}: {exc}"[:4000]
            self.error_type = type(exc).__name__
        else:
            self.error = str(exc)[:4000]
            self.error_type = self.error_type or "Error"
        self.status = Status.ERROR

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append(
            SpanEvent(name=name, timestamp=now_ms(), attributes=attributes)
        )

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = jsonutil.to_jsonable(value)

    # ---- 序列化 ----
    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind.value if isinstance(self.kind, SpanKind) else str(self.kind),
            "status": self.status.value if isinstance(self.status, Status) else str(self.status),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "input": jsonutil.to_jsonable(self.input),
            "output": jsonutil.to_jsonable(self.output),
            "error": self.error,
            "error_type": self.error_type,
            "attributes": jsonutil.to_jsonable(self.attributes),
            "model": self.model,
            "provider": self.provider,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost": self.cost,
            "finish_reason": self.finish_reason,
            "tool_name": self.tool_name,
            "tool_args": jsonutil.to_jsonable(self.tool_args),
            "seq": self.seq,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Span":
        return cls(
            span_id=data.get("span_id") or new_span_id(),
            trace_id=data.get("trace_id") or "",
            parent_span_id=data.get("parent_span_id"),
            name=data.get("name") or "",
            kind=_coerce(SpanKind, data.get("kind"), SpanKind.CHAIN),
            status=_coerce(Status, data.get("status"), Status.OK),
            start_time=float(data.get("start_time") or now_ms()),
            end_time=data.get("end_time"),
            duration_ms=data.get("duration_ms"),
            input=data.get("input"),
            output=data.get("output"),
            error=data.get("error"),
            error_type=data.get("error_type"),
            attributes=data.get("attributes") or {},
            model=data.get("model"),
            provider=data.get("provider"),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            total_tokens=int(data.get("total_tokens") or 0),
            cost=float(data.get("cost") or 0.0),
            finish_reason=data.get("finish_reason"),
            tool_name=data.get("tool_name"),
            tool_args=data.get("tool_args"),
            seq=int(data.get("seq") or 0),
            events=[SpanEvent.from_dict(e) for e in (data.get("events") or [])],
        )


@dataclass
class Trace:
    trace_id: str = field(default_factory=new_trace_id)
    name: str = ""
    project: str = "default"
    status: Status = Status.RUNNING
    start_time: float = field(default_factory=now_ms)
    end_time: float | None = None
    duration_ms: float | None = None
    input: Any = None
    output: Any = None
    error: str | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    span_count: int = 0
    error_count: int = 0
    source: TraceSource = TraceSource.LIVE
    parent_trace_id: str | None = None
    source_trace_id: str | None = None

    def end(self, status: Status | None = None) -> None:
        if self.end_time is not None:
            return
        self.end_time = now_ms()
        self.duration_ms = round(self.end_time - self.start_time, 3)
        if status is not None:
            self.status = status
        elif self.status == Status.RUNNING:
            self.status = Status.ERROR if self.error else Status.OK

    def set_error(self, exc: BaseException | str) -> None:
        if isinstance(exc, BaseException):
            self.error = f"{type(exc).__name__}: {exc}"[:4000]
        else:
            self.error = str(exc)[:4000]
        self.status = Status.ERROR

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "project": self.project,
            "status": self.status.value if isinstance(self.status, Status) else str(self.status),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "input": jsonutil.to_jsonable(self.input),
            "output": jsonutil.to_jsonable(self.output),
            "error": self.error,
            "tags": jsonutil.to_jsonable(self.tags),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 8),
            "span_count": self.span_count,
            "error_count": self.error_count,
            "source": self.source.value if isinstance(self.source, TraceSource) else str(self.source),
            "parent_trace_id": self.parent_trace_id,
            "source_trace_id": self.source_trace_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        return cls(
            trace_id=data.get("trace_id") or new_trace_id(),
            name=data.get("name") or "",
            project=data.get("project") or "default",
            status=_coerce(Status, data.get("status"), Status.OK),
            start_time=float(data.get("start_time") or now_ms()),
            end_time=data.get("end_time"),
            duration_ms=data.get("duration_ms"),
            input=data.get("input"),
            output=data.get("output"),
            error=data.get("error"),
            tags=data.get("tags") or {},
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
            total_tokens=int(data.get("total_tokens") or 0),
            total_cost=float(data.get("total_cost") or 0.0),
            span_count=int(data.get("span_count") or 0),
            error_count=int(data.get("error_count") or 0),
            source=_coerce(TraceSource, data.get("source"), TraceSource.LIVE),
            parent_trace_id=data.get("parent_trace_id"),
            source_trace_id=data.get("source_trace_id"),
        )


def _coerce(enum_cls: type[enum.Enum], value: Any, default: enum.Enum) -> Any:
    if value is None:
        return default
    try:
        return enum_cls(value)
    except ValueError:
        return default


def aggregate(spans: list[Span]) -> dict[str, Any]:
    """由 span 列表计算 trace 级聚合指标（token / cost / 错误数）。"""
    prompt = completion = total = 0
    cost = 0.0
    errors = 0
    for s in spans:
        prompt += s.prompt_tokens
        completion += s.completion_tokens
        total += s.total_tokens
        cost += s.cost
        if s.status == Status.ERROR:
            errors += 1
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "total_cost": round(cost, 8),
        "span_count": len(spans),
        "error_count": errors,
    }
