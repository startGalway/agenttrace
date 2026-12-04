"""AgentTrace —— Agent 可观测性、确定性重放与评测回归平台。

对外入口：

- :class:`agenttrace.sdk.Tracer` —— 埋点 SDK
- :class:`agenttrace.store.TraceStore` —— 存储层
- :func:`agenttrace.server.create_app` —— HTTP 服务
"""

from agenttrace.models import Span, SpanEvent, SpanKind, Status, Trace
from agenttrace.sdk import (
    HttpExporter,
    InMemoryExporter,
    JsonlFileExporter,
    StoreExporter,
    Tracer,
)

__version__ = "0.1.0"

__all__ = [
    "Span",
    "SpanEvent",
    "SpanKind",
    "Status",
    "Trace",
    "Tracer",
    "HttpExporter",
    "InMemoryExporter",
    "JsonlFileExporter",
    "StoreExporter",
    "__version__",
]
