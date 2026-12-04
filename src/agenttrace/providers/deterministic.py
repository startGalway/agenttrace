"""确定性 Mock Provider：无需网络与 API Key，按规则产生工具调用与最终答案。

用途：
- 离线演示与单测（行为完全可复现）；
- 作为重放链路被破坏时的兜底 fallback。

规则很朴素（一次工具轮 + 可选一次追问文档），但足以驱动完整的
agent 循环、埋点、评测与重放。
"""

from __future__ import annotations

import json
import re
from typing import Any

from agenttrace.jsonutil import canonical_json
from agenttrace.providers.base import (
    ChatRequest,
    ChatResponse,
    LLMProvider,
    ToolCall,
    Usage,
)

ARITHMETIC_RE = re.compile(
    r"(\(?-?\d+(?:\.\d+)?(?:\s*[\+\-\*/%\^]\s*\(?-?\d+(?:\.\d+)?\)?)+)"
)
UNIT_CONVERT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*([^\s，,。？?！!]+?)\s*(?:换算成|转换为|转成|转为|等于多少|to)\s*([^\s，,。？?！!]+)"
)
DOC_ID_RE = re.compile(r"\b(DOC-\d{3})\b", re.IGNORECASE)
KB_KEYWORDS = (
    "知识库",
    "资料",
    "文档",
    "查询",
    "搜索",
    "查一下",
    "检索",
    "标准",
    "型号",
    "政策",
    "报销",
    "差旅",
    "流程",
    "规定",
    "多少",
    "什么",
    "如何",
    "怎么",
)
DETAIL_KEYWORDS = ("详细", "全文", "原文", "具体内容", "完整")


class DeterministicProvider(LLMProvider):
    name = "deterministic"

    def __init__(self, model: str = "deepseek-chat") -> None:
        self.model = model
        self._call_counter = 0

    # ------------------------------------------------------------------
    def chat(self, request: ChatRequest) -> ChatResponse:
        messages = request.messages
        available = _tool_names(request.tools)
        user_text = _last_user_text(messages)
        tool_results = _tool_results(messages)
        called = _called_tools(messages)

        plan = self._plan(user_text, available, tool_results, called)
        if plan:
            return self._tool_response(plan, request, messages)
        answer = self._synthesize(tool_results, user_text)
        return self._final_response(answer, request, messages)

    # ------------------------------------------------------------------
    def _plan(
        self,
        user_text: str,
        available: set[str],
        tool_results: list[tuple[str, str]],
        called: set[str],
    ) -> list[tuple[str, dict[str, Any]]]:
        calls: list[tuple[str, dict[str, Any]]] = []

        if tool_results:
            # 已有工具结果：只在需要"看全文"时追加一次 get_doc
            if (
                "get_doc" in available
                and "get_doc" not in called
                and any(k in user_text for k in DETAIL_KEYWORDS)
            ):
                doc_id = _first_doc_id(tool_results)
                if doc_id:
                    calls.append(("get_doc", {"doc_id": doc_id}))
            return calls

        doc_match = DOC_ID_RE.search(user_text)
        if doc_match and "get_doc" in available:
            calls.append(("get_doc", {"doc_id": doc_match.group(1).upper()}))

        unit_match = UNIT_CONVERT_RE.search(user_text)
        if unit_match and "unit_convert" in available:
            calls.append(
                (
                    "unit_convert",
                    {
                        "value": float(unit_match.group(1)),
                        "from_unit": unit_match.group(2),
                        "to_unit": unit_match.group(3),
                    },
                )
            )

        arith = ARITHMETIC_RE.search(user_text)
        if arith and "calculator" in available:
            calls.append(("calculator", {"expression": arith.group(1).replace("^", "**")}))

        if (
            "kb_search" in available
            and not any(name == "kb_search" for name, _ in calls)
            and any(k in user_text for k in KB_KEYWORDS)
        ):
            calls.append(("kb_search", {"query": user_text.strip()[:200]}))

        return calls

    def _synthesize(self, tool_results: list[tuple[str, str]], user_text: str) -> str:
        if not tool_results:
            return f"（mock）未检索到可用工具或知识库内容，无法回答：{user_text[:80]}"
        parts: list[str] = []
        for name, content in tool_results:
            data = _try_json(content)
            if name == "calculator" and isinstance(data, dict) and "result" in data:
                parts.append(f"计算结果为 {data['result']}")
            elif name == "kb_search" and isinstance(data, dict):
                results = data.get("results") or []
                if results:
                    top = results[0]
                    parts.append(
                        f"根据《{top.get('title')}》：{top.get('snippet')}"
                    )
                else:
                    parts.append("知识库中未找到相关内容")
            elif name == "get_doc" and isinstance(data, dict):
                parts.append(f"《{data.get('title')}》内容：{str(data.get('content'))[:240]}")
            elif name == "unit_convert" and isinstance(data, dict):
                parts.append(
                    f"{data.get('value')} {data.get('from_unit')} = "
                    f"{data.get('result')} {data.get('to_unit')}"
                )
            else:
                parts.append(f"{name} 返回：{content[:200]}")
        return "；".join(parts) + "。"

    # ------------------------------------------------------------------
    def _tool_response(
        self,
        plan: list[tuple[str, dict[str, Any]]],
        request: ChatRequest,
        messages: list[dict[str, Any]],
    ) -> ChatResponse:
        tool_calls = []
        for name, args in plan:
            self._call_counter += 1
            tool_calls.append(
                ToolCall(id=f"call_{self._call_counter:03d}", name=name, arguments=args)
            )
        content = ""
        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            usage=_estimate_usage(messages, content, len(tool_calls)),
            finish_reason="tool_calls",
            model=request.model or self.model,
        )

    def _final_response(
        self, answer: str, request: ChatRequest, messages: list[dict[str, Any]]
    ) -> ChatResponse:
        return ChatResponse(
            content=answer,
            tool_calls=[],
            usage=_estimate_usage(messages, answer, 0),
            finish_reason="stop",
            model=request.model or self.model,
        )


class ScriptedProvider(LLMProvider):
    """按脚本逐条返回响应，用于精确控制测试与评测用例。

    脚本项格式::

        - content: "最终答案"
        - tool_calls:
            - name: kb_search
              arguments: {query: "差旅"}
        - raise: "模拟 provider 报错"
    """

    name = "scripted"

    def __init__(
        self,
        script: list[dict[str, Any]],
        *,
        model: str = "deepseek-chat",
        loop: bool = False,
        fallback_content: str = "（scripted 已耗尽）",
    ) -> None:
        self.script = list(script)
        self.model = model
        self.loop = loop
        self.fallback_content = fallback_content
        self.cursor = 0

    def chat(self, request: ChatRequest) -> ChatResponse:
        if not self.script:
            return self._plain(self.fallback_content, request)
        if self.cursor >= len(self.script):
            if self.loop:
                self.cursor = 0
            else:
                return self._plain(self.fallback_content, request)
        item = self.script[self.cursor]
        self.cursor += 1

        if item.get("raise"):
            from agenttrace.providers.base import ProviderError

            raise ProviderError(str(item["raise"]))

        tool_calls = []
        for i, raw in enumerate(item.get("tool_calls") or []):
            tool_calls.append(
                ToolCall(
                    id=raw.get("id") or f"call_{self.cursor}_{i}",
                    name=raw.get("name") or "",
                    arguments=raw.get("arguments") or {},
                )
            )
        content = item.get("content") or ""
        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=int(item.get("prompt_tokens") or _estimate_usage(request.messages, "", 0).prompt_tokens),
                completion_tokens=int(item.get("completion_tokens") or max(1, len(content) // 4)),
            ),
            finish_reason="tool_calls" if tool_calls else "stop",
            model=request.model or self.model,
        )

    def _plain(self, content: str, request: ChatRequest) -> ChatResponse:
        return ChatResponse(
            content=content,
            usage=_estimate_usage(request.messages, content, 0),
            finish_reason="stop",
            model=request.model or self.model,
        )


# ---------------------------------------------------------------- 辅助
def _tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names = set()
    for tool in tools or []:
        fn = tool.get("function") or {}
        if fn.get("name"):
            names.add(fn["name"])
    return names


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _tool_results(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """按出现顺序返回 (tool_name, content)。名称优先取 tool 消息的 name 字段。"""
    pending: dict[str, str] = {}
    results: list[tuple[str, str]] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                pending[tc.get("id") or ""] = fn.get("name") or ""
        elif msg.get("role") == "tool":
            call_id = msg.get("tool_call_id") or ""
            name = msg.get("name") or pending.get(call_id) or "tool"
            results.append((name, str(msg.get("content") or "")))
    return results


def _called_tools(messages: list[dict[str, Any]]) -> set[str]:
    called: set[str] = set()
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    called.add(fn["name"])
    return called


def _first_doc_id(tool_results: list[tuple[str, str]]) -> str | None:
    for _name, content in tool_results:
        data = _try_json(content)
        if isinstance(data, dict):
            for item in data.get("results") or []:
                if item.get("doc_id"):
                    return str(item["doc_id"])
            if data.get("doc_id"):
                return str(data["doc_id"])
    return None


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def _estimate_usage(messages: list[dict[str, Any]], content: str, tool_calls: int) -> Usage:
    prompt = max(1, len(canonical_json(messages)) // 4)
    completion = max(1, len(content) // 4 + tool_calls * 8)
    return Usage(prompt_tokens=prompt, completion_tokens=completion)
