"""成本核算：按模型单价（美元 / 1M tokens）估算每次 LLM 调用成本。

单价可通过环境变量 ``AGENTTRACE_PRICING_JSON`` 覆盖，例如::

    export AGENTTRACE_PRICING_JSON='{"my-model": [0.5, 1.5]}'

未知模型成本记 0，并在 span 上打 ``pricing_missing`` 标记，便于发现漏配。
"""

from __future__ import annotations

import json
import os
from typing import Iterable

# (prompt, completion) 美元 / 1M tokens
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "qwen-plus": (0.40, 1.20),
    "qwen-turbo": (0.05, 0.20),
    "qwen-max": (1.60, 6.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet": (3.00, 15.00),
}

_pricing: dict[str, tuple[float, float]] = dict(DEFAULT_PRICING)


def _load_env_pricing() -> None:
    raw = os.environ.get("AGENTTRACE_PRICING_JSON")
    if not raw:
        return
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return
    for model, prices in data.items():
        if isinstance(prices, (list, tuple)) and len(prices) == 2:
            _pricing[str(model)] = (float(prices[0]), float(prices[1]))


_load_env_pricing()


def set_pricing(model: str, prompt_per_1m: float, completion_per_1m: float) -> None:
    _pricing[model] = (float(prompt_per_1m), float(completion_per_1m))


def known_models() -> Iterable[str]:
    return sorted(_pricing)


def lookup(model: str | None) -> tuple[float, float] | None:
    """精确匹配优先，其次按最长前缀匹配（处理 ``deepseek-chat-2024`` 这类带后缀的模型名）。"""
    if not model:
        return None
    if model in _pricing:
        return _pricing[model]
    candidates = [key for key in _pricing if model.startswith(key)]
    if not candidates:
        return None
    return _pricing[max(candidates, key=len)]


def estimate_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    prices = lookup(model)
    if prices is None:
        return 0.0
    prompt_price, completion_price = prices
    cost = (prompt_tokens / 1_000_000) * prompt_price + (
        completion_tokens / 1_000_000
    ) * completion_price
    return round(cost, 10)


def has_pricing(model: str | None) -> bool:
    return lookup(model) is not None
