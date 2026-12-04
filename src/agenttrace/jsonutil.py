"""JSON 安全序列化与规范化。

埋点数据来自任意业务对象，必须保证：
1. 永不抛异常（不可序列化对象降级为字符串表示）；
2. 体积可控（长字符串、深度嵌套、超长列表都会被截断并打标记）；
3. 可稳定哈希（canonical_json 用于重放请求指纹）。
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import hashlib
import json
import math
from typing import Any

MAX_DEPTH = 12
MAX_STRING = 20_000
MAX_ITEMS = 500


def to_jsonable(obj: Any, *, max_depth: int = MAX_DEPTH) -> Any:
    """把任意对象转成可 json.dumps 的结构，失败时降级为 repr。"""
    try:
        return _convert(obj, 0, max_depth)
    except Exception:  # pragma: no cover - 兜底，保证埋点不炸业务
        return {"__unserializable__": repr(obj)[:2000]}


def _convert(obj: Any, depth: int, max_depth: int) -> Any:
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= MAX_STRING else obj[:MAX_STRING] + "…[truncated]"
    if isinstance(obj, enum.Enum):
        return _convert(obj.value, depth, max_depth)
    if isinstance(obj, (_dt.datetime, _dt.date, _dt.time)):
        return obj.isoformat()
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes len={len(obj)}>"
    if depth >= max_depth:
        return "<max_depth_exceeded>"
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= MAX_ITEMS:
                out["__truncated_items__"] = len(obj) - MAX_ITEMS
                break
            out[str(k)] = _convert(v, depth + 1, max_depth)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
        out_list = [_convert(v, depth + 1, max_depth) for v in items[:MAX_ITEMS]]
        if len(items) > MAX_ITEMS:
            out_list.append({"__truncated_items__": len(items) - MAX_ITEMS})
        return out_list
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _convert(dataclasses.asdict(obj), depth, max_depth)
    if hasattr(obj, "model_dump"):  # pydantic v2
        try:
            return _convert(obj.model_dump(), depth, max_depth)
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            return _convert(obj.to_dict(), depth, max_depth)
        except Exception:
            pass
    return repr(obj)[:MAX_STRING]


def dumps(obj: Any) -> str:
    """安全 dumps：任何异常都降级。"""
    try:
        return json.dumps(to_jsonable(obj), ensure_ascii=False)
    except Exception:  # pragma: no cover
        return json.dumps({"__unserializable__": repr(obj)[:2000]})


def loads(text: str | None, default: Any = None) -> Any:
    if text is None or text == "":
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def canonical_json(obj: Any) -> str:
    """规范化 JSON：键排序、无空格。用于生成稳定的请求指纹。"""
    return json.dumps(
        to_jsonable(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def fingerprint(obj: Any) -> str:
    """请求指纹：canonical JSON 的 sha256。"""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def limit_size(obj: Any, max_bytes: int) -> Any:
    """整体体积裁剪：超限时替换为带长度提示的摘要。"""
    text = dumps(obj)
    if len(text.encode("utf-8")) <= max_bytes:
        return to_jsonable(obj)
    return {
        "__oversize__": True,
        "bytes": len(text.encode("utf-8")),
        "preview": text[: max(0, max_bytes - 200)],
    }
