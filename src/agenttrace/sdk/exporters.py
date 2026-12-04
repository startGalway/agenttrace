"""导出器：把 span/trace 送到目的地。

- :class:`InMemoryExporter`  —— 测试与本地调试
- :class:`JsonlFileExporter` —— 落盘 JSONL，可离线导入
- :class:`StoreExporter`     —— 直写本地 SQLite（CLI / 评测用，无需起服务）
- :class:`HttpExporter`      —— 异步批量上报到 AgentTrace 服务（生产路径）
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import httpx

from agenttrace.store import TraceStore


class Exporter(Protocol):
    def export(self, items: list[dict[str, Any]]) -> None: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


class InMemoryExporter:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def export(self, items: list[dict[str, Any]]) -> None:
        with self._lock:
            self.items.extend(items)

    def flush(self) -> None:  # noqa: D102
        return None

    def shutdown(self) -> None:  # noqa: D102
        return None

    # 便捷读取
    def traces(self) -> list[dict[str, Any]]:
        return [i["data"] for i in self.items if i.get("type") == "trace"]

    def spans(self) -> list[dict[str, Any]]:
        return [i["data"] for i in self.items if i.get("type") == "span"]


class JsonlFileExporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, items: list[dict[str, Any]]) -> None:
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def flush(self) -> None:  # noqa: D102
        return None

    def shutdown(self) -> None:  # noqa: D102
        return None


class StoreExporter:
    """直接写入本地 SQLite。"""

    def __init__(self, store: TraceStore) -> None:
        self.store = store

    def export(self, items: list[dict[str, Any]]) -> None:
        self.store.ingest(items)

    def flush(self) -> None:  # noqa: D102
        return None

    def shutdown(self) -> None:  # noqa: D102
        return None


class HttpExporter:
    """后台线程 + 有界队列 + 批量上报 + 指数退避重试。

    队列满时丢弃最旧数据并计数（埋点绝不能阻塞业务线程）。
    """

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str | None = None,
        batch_size: int = 64,
        flush_interval: float = 1.0,
        timeout: float = 5.0,
        max_retries: int = 3,
        max_queue_size: int = 10_000,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self.dropped = 0
        self.sent_batches = 0
        self.failed_batches = 0
        self._queue: "queue.Queue[dict[str, Any] | None]" = queue.Queue(maxsize=max_queue_size)
        self._client = httpx.Client(timeout=timeout)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="agenttrace-exporter", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    def export(self, items: list[dict[str, Any]]) -> None:
        for item in items:
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                try:
                    self._queue.get_nowait()  # 丢最旧
                    self._queue.put_nowait(item)
                except queue.Empty:  # pragma: no cover
                    pass
                self.dropped += 1

    def flush(self) -> None:
        deadline = time.time() + self.timeout + self.flush_interval
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.02)

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=self.timeout + 5)
        self._client.close()

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        buffer: list[dict[str, Any]] = []
        last_flush = time.time()
        while True:
            try:
                item = self._queue.get(timeout=self.flush_interval)
            except queue.Empty:
                item = None
            if item is None and self._stop.is_set() and self._queue.empty():
                break
            if item is not None:
                buffer.append(item)
            due = len(buffer) >= self.batch_size or (
                buffer and time.time() - last_flush >= self.flush_interval
            )
            if due:
                self._send(buffer)
                buffer = []
                last_flush = time.time()
        if buffer:
            self._send(buffer)

    def _send(self, batch: list[dict[str, Any]]) -> None:
        if not batch:
            return
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        delay = 0.2
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(
                    f"{self.endpoint}/api/v1/ingest", json={"items": batch}, headers=headers
                )
                if resp.status_code < 400:
                    self.sent_batches += 1
                    return
                if resp.status_code < 500 and resp.status_code != 429:
                    self.failed_batches += 1
                    return
            except Exception:
                pass
            if attempt == self.max_retries:
                self.failed_batches += 1
                return
            time.sleep(delay)
            delay *= 2
