"""LLM Provider 抽象。

消息统一使用 OpenAI Chat Completions 格式（``list[dict]``），这样
OpenAI 兼容接口、Mock Provider 与录制带可以共用同一套结构，重放时
请求指纹天然一致。
"""

from __future__ import annotations

import abc
import json
from dataclasses import dataclass, field
from typing import Any

from agenttrace.jsonutil import canonical_json


class ProviderError(RuntimeError):
    """Provider 调用失败（网络、鉴权、响应格式等）。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        args = data.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {"__raw__": args}
        return cls(id=data.get("id") or "", name=data.get("name") or "", arguments=args or {})


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Usage":
        data = data or {}
        prompt = int(data.get("prompt_tokens") or 0)
        completion = int(data.get("completion_tokens") or 0)
        if not prompt and not completion and data.get("total_tokens"):
            prompt = int(data["total_tokens"])
        return cls(prompt_tokens=prompt, completion_tokens=completion)


@dataclass
class ChatRequest:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = self.extra.get("tool_choice", "auto")
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.seed is not None:
            payload["seed"] = self.seed
        for key, value in self.extra.items():
            if key not in payload:
                payload[key] = value
        return payload

    def fingerprint_payload(self) -> dict[str, Any]:
        """参与重放指纹的字段：影响模型输出的全部参数。"""
        return {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tools or [],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_payload()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatRequest":
        return cls(
            model=data.get("model") or "",
            messages=data.get("messages") or [],
            tools=data.get("tools"),
            temperature=float(data.get("temperature") or 0.0),
            max_tokens=data.get("max_tokens"),
            seed=data.get("seed"),
            extra={
                k: v
                for k, v in data.items()
                if k
                not in {
                    "model",
                    "messages",
                    "tools",
                    "temperature",
                    "max_tokens",
                    "seed",
                    "tool_choice",
                }
            },
        )


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    model: str = ""
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "usage": self.usage.to_dict(),
            "finish_reason": self.finish_reason,
            "model": self.model,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatResponse":
        return cls(
            content=data.get("content") or "",
            tool_calls=[ToolCall.from_dict(tc) for tc in (data.get("tool_calls") or [])],
            usage=Usage.from_dict(data.get("usage")),
            finish_reason=data.get("finish_reason") or "stop",
            model=data.get("model") or "",
            latency_ms=float(data.get("latency_ms") or 0.0),
        )


class LLMProvider(abc.ABC):
    """所有 Provider 的统一接口。"""

    name: str = "base"

    @abc.abstractmethod
    def chat(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError


# ---------------------------------------------------------------- 消息构造辅助
def system_message(content: str) -> dict[str, Any]:
    return {"role": "system", "content": content}


def user_message(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def assistant_message(content: str = "", tool_calls: list[ToolCall] | None = None) -> dict[str, Any]:
    """构造 assistant 消息。

    工具参数使用 canonical JSON（键排序），保证「录制 → 重放」两次构造出的
    消息逐字节一致，从而请求指纹可命中。
    """
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": canonical_json(tc.arguments)},
            }
            for tc in tool_calls
        ]
    return msg


def tool_message(tool_call_id: str, content: str, name: str | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "tool", "tool_call_id": tool_call_id, "content": content}
    if name:
        msg["name"] = name
    return msg
