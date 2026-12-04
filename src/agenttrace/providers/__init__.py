"""Provider 集合与工厂。"""

from __future__ import annotations

from typing import Any

from agenttrace.providers.base import (
    ChatRequest,
    ChatResponse,
    LLMProvider,
    ProviderError,
    ToolCall,
    Usage,
    assistant_message,
    system_message,
    tool_message,
    user_message,
)
from agenttrace.providers.deterministic import DeterministicProvider, ScriptedProvider
from agenttrace.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "LLMProvider",
    "ProviderError",
    "ToolCall",
    "Usage",
    "DeterministicProvider",
    "ScriptedProvider",
    "OpenAICompatProvider",
    "build_provider",
    "system_message",
    "user_message",
    "assistant_message",
    "tool_message",
]

LIVE_ALIASES = {"live", "openai", "openai_compat", "deepseek", "qwen"}


def build_provider(
    name: str,
    *,
    model: str | None = None,
    script: list[dict[str, Any]] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> LLMProvider:
    """按名字构造 Provider。

    - ``deterministic`` / ``mock``：规则式 Mock
    - ``scripted``：按脚本返回（需传 script）
    - ``live`` / ``openai_compat`` 等：真实 OpenAI 兼容接口
    """
    key = (name or "deterministic").lower()
    if key in {"deterministic", "mock", "fake"}:
        return DeterministicProvider(model=model or "deepseek-chat")
    if key == "scripted":
        return ScriptedProvider(script or [], model=model or "deepseek-chat")
    if key in LIVE_ALIASES:
        if base_url and api_key:
            return OpenAICompatProvider(
                base_url=base_url, api_key=api_key, default_model=model
            )
        provider = OpenAICompatProvider.from_env()
        if model:
            provider.default_model = model
        return provider
    raise ProviderError(f"未知 provider: {name}")
