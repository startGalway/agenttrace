"""确定性重放：录制带（cassette）+ 回放 + 差异比对。

核心思想：把「不可控的外部交互」（LLM 调用、工具执行）按请求指纹录制下来，
重放时用同样的输入重新跑一遍 agent 循环，但外部交互全部由录制带应答。

- 请求指纹 = canonical JSON 的 sha256，覆盖所有影响输出的参数；
- 指纹命中即返回录制结果，因此重放零成本、零网络、可无限次重复；
- 指纹未命中时：strict 模式报错（暴露链路漂移），否则回落到 fallback provider；
- 重放产生的 trace 以 ``source=replay`` 落库，并通过 ``source_trace_id`` 关联原 trace。
"""

from __future__ import annotations

from typing import Any

from agenttrace.agent.loop import Agent, AgentConfig, AgentRunError
from agenttrace.agent.tools import ToolRunner, default_tools
from agenttrace.jsonutil import fingerprint
from agenttrace.models import SpanKind, Status, TraceSource
from agenttrace.providers.base import (
    ChatRequest,
    ChatResponse,
    LLMProvider,
    ProviderError,
)
from agenttrace.sdk.context import current_trace_id
from agenttrace.sdk.tracer import Tracer
from agenttrace.store import TraceStore


class ReplayMissError(RuntimeError):
    """重放时未命中录制带。"""


class _SeqCounter:
    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def next(self, trace_id: str, kind: str) -> int:
        key = (trace_id, kind)
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key]


# ---------------------------------------------------------------------- LLM
class RecordingProvider(LLMProvider):
    """包装真实 provider，把每次调用写入录制带。"""

    def __init__(self, inner: LLMProvider, store: TraceStore, trace_id: str | None = None) -> None:
        self.inner = inner
        self.store = store
        self.trace_id = trace_id
        self._seq = _SeqCounter()
        self.name = f"{getattr(inner, 'name', 'provider')}+record"

    def chat(self, request: ChatRequest) -> ChatResponse:
        trace_id = self.trace_id or current_trace_id()
        if not trace_id:
            raise ReplayMissError("录制需要活跃的 trace（请在 tracer.trace() 内调用）")
        payload = request.fingerprint_payload()
        req_hash = fingerprint(payload)
        try:
            response = self.inner.chat(request)
        except Exception as exc:
            self.store.add_cassette(
                trace_id=trace_id,
                kind="llm",
                seq=self._seq.next(trace_id, "llm"),
                request_hash=req_hash,
                request=payload,
                response=None,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self.store.add_cassette(
            trace_id=trace_id,
            kind="llm",
            seq=self._seq.next(trace_id, "llm"),
            request_hash=req_hash,
            request=payload,
            response=response.to_dict(),
        )
        return response


class ReplayingProvider(LLMProvider):
    """按请求指纹从录制带返回响应。"""

    name = "replay"

    def __init__(
        self,
        store: TraceStore,
        source_trace_id: str,
        *,
        strict: bool = True,
        fallback: LLMProvider | None = None,
    ) -> None:
        self.store = store
        self.source_trace_id = source_trace_id
        self.strict = strict
        self.fallback = fallback
        self.hits = 0
        self.misses = 0

    def chat(self, request: ChatRequest) -> ChatResponse:
        payload = request.fingerprint_payload()
        hit = self.store.find_cassette(
            self.source_trace_id, "llm", fingerprint(payload)
        )
        if hit is not None:
            self.hits += 1
            if hit.get("error"):
                raise ProviderError(f"[replay] 原始调用失败: {hit['error']}")
            response = ChatResponse.from_dict(hit["response"])
            response.raw = {
                "replayed": True,
                "source_trace_id": self.source_trace_id,
                "request_hash": hit["request_hash"],
            }
            return response

        self.misses += 1
        if self.fallback is not None:
            response = self.fallback.chat(request)
            response.raw = {**response.raw, "replay_fallback": True}
            return response
        if self.strict:
            raise ReplayMissError(
                f"录制带未命中: trace={self.source_trace_id} model={request.model} "
                f"fingerprint={fingerprint(payload)[:16]}"
            )
        return ChatResponse(
            content="（重放未命中，且未配置 fallback）",
            finish_reason="stop",
            model=request.model,
            raw={"replayed": True, "miss": True},
        )


# ---------------------------------------------------------------------- 工具
class RecordingToolRunner:
    replaying = False

    def __init__(self, inner: ToolRunner, store: TraceStore, trace_id: str | None = None) -> None:
        self.inner = inner
        self.store = store
        self.trace_id = trace_id
        self._seq = _SeqCounter()

    def list_schemas(self) -> list[dict[str, Any]]:
        return self.inner.list_schemas()

    def call(self, name: str, args: dict[str, Any]) -> Any:
        trace_id = self.trace_id or current_trace_id()
        if not trace_id:
            raise ReplayMissError("录制需要活跃的 trace")
        payload = {"name": name, "args": args}
        req_hash = fingerprint(payload)
        try:
            result = self.inner.call(name, args)
        except Exception as exc:
            self.store.add_cassette(
                trace_id=trace_id,
                kind="tool",
                seq=self._seq.next(trace_id, "tool"),
                request_hash=req_hash,
                request=payload,
                response=None,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self.store.add_cassette(
            trace_id=trace_id,
            kind="tool",
            seq=self._seq.next(trace_id, "tool"),
            request_hash=req_hash,
            request=payload,
            response=result,
        )
        return result


class ReplayingToolRunner:
    """工具结果来自录制带；schema 仍取自真实注册表以保证请求指纹一致。"""

    replaying = True

    def __init__(
        self,
        store: TraceStore,
        source_trace_id: str,
        inner: ToolRunner | None = None,
        *,
        strict: bool = True,
    ) -> None:
        self.store = store
        self.source_trace_id = source_trace_id
        self.inner = inner if inner is not None else default_tools()
        self.strict = strict
        self.hits = 0
        self.misses = 0

    def list_schemas(self) -> list[dict[str, Any]]:
        return self.inner.list_schemas()

    def call(self, name: str, args: dict[str, Any]) -> Any:
        payload = {"name": name, "args": args}
        hit = self.store.find_cassette(
            self.source_trace_id, "tool", fingerprint(payload)
        )
        if hit is not None:
            self.hits += 1
            if hit.get("error"):
                raise RuntimeError(f"[replay] 原始工具调用失败: {hit['error']}")
            return hit["response"]

        self.misses += 1
        if self.strict:
            raise ReplayMissError(
                f"工具录制带未命中: trace={self.source_trace_id} tool={name} "
                f"args={args}"
            )
        return self.inner.call(name, args)


# ---------------------------------------------------------------------- 编排
def replay_trace(
    store: TraceStore,
    tracer: Tracer,
    source_trace_id: str,
    *,
    tools: ToolRunner | None = None,
    strict: bool = True,
    fallback_provider: LLMProvider | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """重放一条已录制的 trace，返回新 trace 与差异报告。"""
    detail = store.get_trace_detail(source_trace_id)
    if detail is None:
        raise ReplayMissError(f"trace 不存在: {source_trace_id}")

    trace_dict = detail["trace"]
    task = (trace_dict.get("input") or {}).get("task")
    if not task:
        raise ReplayMissError("原 trace 缺少 input.task，无法重放")

    tags = trace_dict.get("tags") or {}
    config = AgentConfig(
        model=tags.get("agent.model") or "deepseek-chat",
        max_steps=int(max_steps or tags.get("agent.max_steps") or 6),
    )

    provider = ReplayingProvider(
        store, source_trace_id, strict=strict, fallback=fallback_provider
    )
    runner = ReplayingToolRunner(store, source_trace_id, tools, strict=strict)
    agent = Agent(tracer, provider, runner, config)

    try:
        result = agent.run(
            task,
            source=TraceSource.REPLAY,
            source_trace_id=source_trace_id,
            tags={"replay.of": source_trace_id, "replay.strict": strict},
            trace_name="agent.replay",
        )
    except AgentRunError as exc:
        # 录制带未命中属于「重放失败」，向上暴露为 ReplayMissError（服务端映射为 409）
        if isinstance(exc.__cause__, ReplayMissError):
            raise exc.__cause__ from None
        raise

    return {
        "source_trace_id": source_trace_id,
        "replay_trace_id": result.trace_id,
        "result": result.to_dict(),
        "provider": {"hits": provider.hits, "misses": provider.misses},
        "tools": {"hits": runner.hits, "misses": runner.misses},
        "diff": diff_traces(store, source_trace_id, result.trace_id),
    }


def summarize_trace(store: TraceStore, trace_id: str) -> dict[str, Any] | None:
    """抽取用于比对的 trace 摘要。"""
    detail = store.get_trace_detail(trace_id)
    if detail is None:
        return None
    trace = detail["trace"]
    spans = detail["spans"]
    tool_sequence = [
        s["tool_name"] for s in spans if s.get("kind") == SpanKind.TOOL.value and s.get("tool_name")
    ]
    llm_calls = [s for s in spans if s.get("kind") == SpanKind.LLM.value]
    return {
        "trace_id": trace_id,
        "status": trace.get("status"),
        "answer": (trace.get("output") or {}).get("answer"),
        "tool_sequence": tool_sequence,
        "span_count": len(spans),
        "llm_calls": len(llm_calls),
        "total_tokens": trace.get("total_tokens", 0),
        "total_cost": trace.get("total_cost", 0.0),
        "duration_ms": trace.get("duration_ms") or 0.0,
        "error": trace.get("error"),
    }


def diff_traces(store: TraceStore, source_trace_id: str, replay_trace_id: str) -> dict[str, Any]:
    """比对原 trace 与重放 trace：行为是否一致 + 指标差异。"""
    source = summarize_trace(store, source_trace_id)
    replay = summarize_trace(store, replay_trace_id)
    if source is None or replay is None:
        return {"identical": False, "differences": [{"field": "missing", "source": source, "replay": replay}]}

    differences: list[dict[str, Any]] = []
    for field in ("status", "answer", "tool_sequence", "llm_calls", "error"):
        if source.get(field) != replay.get(field):
            differences.append(
                {"field": field, "source": source.get(field), "replay": replay.get(field)}
            )

    return {
        "identical": not differences,
        "differences": differences,
        "metrics": {
            "tokens_delta": replay["total_tokens"] - source["total_tokens"],
            "cost_delta": round(replay["total_cost"] - source["total_cost"], 10),
            "duration_delta_ms": round(replay["duration_ms"] - source["duration_ms"], 3),
            "span_count_delta": replay["span_count"] - source["span_count"],
        },
        "source": source,
        "replay": replay,
    }


def is_replayable(store: TraceStore, trace_id: str) -> bool:
    return bool(store.get_cassettes(trace_id))


__all__ = [
    "RecordingProvider",
    "ReplayingProvider",
    "RecordingToolRunner",
    "ReplayingToolRunner",
    "ReplayMissError",
    "replay_trace",
    "diff_traces",
    "summarize_trace",
    "is_replayable",
]
