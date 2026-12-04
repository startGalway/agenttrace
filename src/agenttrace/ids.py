"""ID 与时间工具。trace_id 采用 16 字节 hex（与 W3C traceparent 长度一致），span_id 为 8 字节 hex。"""

from __future__ import annotations

import os
import time


def new_trace_id() -> str:
    return os.urandom(16).hex()


def new_span_id() -> str:
    return os.urandom(8).hex()


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{os.urandom(8).hex()}"


def now_ms() -> float:
    """当前时间，毫秒浮点（epoch）。"""
    return time.time() * 1000.0
