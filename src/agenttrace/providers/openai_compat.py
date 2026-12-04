"""OpenAI 兼容接口 Provider（DeepSeek / Qwen / vLLM / OpenAI 均可用）。"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from agenttrace.providers.base import (
    ChatRequest,
    ChatResponse,
    LLMProvider,
    ProviderError,
    ToolCall,
    Usage,
)


class OpenAICompatProvider(LLMProvider):
    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        default_model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers or {})
        self._client = httpx.Client(timeout=timeout)

    @classmethod
    def from_env(cls) -> "OpenAICompatProvider":
        base_url = os.environ.get("AGENTTRACE_LLM_BASE_URL", "https://api.deepseek.com/v1")
        api_key = os.environ.get("AGENTTRACE_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ProviderError(
                "缺少 API Key：请设置 AGENTTRACE_LLM_API_KEY（或 DEEPSEEK_API_KEY）"
            )
        return cls(
            base_url=base_url,
            api_key=api_key,
            default_model=os.environ.get("AGENTTRACE_LLM_MODEL", "deepseek-chat"),
        )

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------
    def chat(self, request: ChatRequest) -> ChatResponse:
        payload = request.to_payload()
        if not payload.get("model"):
            payload["model"] = self.default_model
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        url = f"{self.base_url}/chat/completions"
        started = time.perf_counter()
        last_error: Exception | None = None
        delay = 0.5
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(url, json=payload, headers=headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = ProviderError(
                        f"HTTP {resp.status_code}: {resp.text[:500]}"
                    )
                    if attempt < self.max_retries:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    raise last_error
                if resp.status_code >= 400:
                    raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:800]}")
                data = resp.json()
                return self._parse(data, time.perf_counter() - started)
            except httpx.HTTPError as exc:
                last_error = ProviderError(f"请求失败: {exc}")
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise last_error from exc
        raise last_error or ProviderError("未知错误")  # pragma: no cover

    # ------------------------------------------------------------------
    @staticmethod
    def _parse(data: dict[str, Any], elapsed_s: float) -> ChatResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"响应缺少 choices: {str(data)[:500]}")
        message = choices[0].get("message") or {}
        tool_calls: list[ToolCall] = []
        for raw_tc in message.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            tool_calls.append(
                ToolCall.from_dict(
                    {
                        "id": raw_tc.get("id") or f"call_{len(tool_calls)}",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
            )
        usage = Usage.from_dict(data.get("usage"))
        return ChatResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choices[0].get("finish_reason") or "stop",
            model=data.get("model") or "",
            latency_ms=round(elapsed_s * 1000, 2),
            raw={
                "id": data.get("id"),
                "reasoning_content": message.get("reasoning_content"),
                "system_fingerprint": data.get("system_fingerprint"),
            },
        )
