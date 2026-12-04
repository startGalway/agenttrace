"""存储层：SQLite + WAL 的 Trace/Span/Cassette/Eval 仓库。

并发模型：
- 每个线程一条连接（threading.local），WAL 下读可并发；
- 所有写操作走一把进程内可重入锁，避免 SQLITE_BUSY；
- span 与 events 采用「先删后插」的幂等 upsert，重复上报不会产生脏数据。
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from agenttrace import jsonutil
from agenttrace.ids import now_ms
from agenttrace.models import Span, SpanEvent, SpanKind, Status, Trace, TraceSource, aggregate

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = "1"


class TraceStore:
    def __init__(self, db_path: str | os.PathLike[str] = "data/agenttrace.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            parent = Path(self.db_path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._init_schema()

    # ------------------------------------------------------------------ 连接
    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self.conn
            conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('version', ?)",
                (SCHEMA_VERSION,),
            )
            conn.commit()

    # ------------------------------------------------------------------ 写入
    def upsert_trace(self, trace: Trace) -> None:
        with self._write_lock:
            self.conn.execute(
                """
                INSERT INTO traces (
                    trace_id, name, project, status, start_time, end_time, duration_ms,
                    input, output, error, tags, prompt_tokens, completion_tokens,
                    total_tokens, total_cost, span_count, error_count, source,
                    parent_trace_id, source_trace_id, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    name=excluded.name,
                    project=excluded.project,
                    status=excluded.status,
                    start_time=excluded.start_time,
                    end_time=excluded.end_time,
                    duration_ms=excluded.duration_ms,
                    input=excluded.input,
                    output=excluded.output,
                    error=excluded.error,
                    tags=excluded.tags,
                    prompt_tokens=excluded.prompt_tokens,
                    completion_tokens=excluded.completion_tokens,
                    total_tokens=excluded.total_tokens,
                    total_cost=excluded.total_cost,
                    span_count=excluded.span_count,
                    error_count=excluded.error_count,
                    source=excluded.source,
                    parent_trace_id=excluded.parent_trace_id,
                    source_trace_id=excluded.source_trace_id
                """,
                (
                    trace.trace_id,
                    trace.name,
                    trace.project,
                    _status_value(trace.status),
                    trace.start_time,
                    trace.end_time,
                    trace.duration_ms,
                    jsonutil.dumps(trace.input),
                    jsonutil.dumps(trace.output),
                    trace.error,
                    jsonutil.dumps(trace.tags),
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.total_tokens,
                    trace.total_cost,
                    trace.span_count,
                    trace.error_count,
                    _enum_value(trace.source),
                    trace.parent_trace_id,
                    trace.source_trace_id,
                    now_ms(),
                ),
            )
            self.conn.commit()

    def upsert_spans(self, spans: Iterable[Span]) -> int:
        spans = list(spans)
        if not spans:
            return 0
        with self._write_lock:
            conn = self.conn
            # span 可能先于 trace 到达（流式上报），先补占位行以满足外键
            for trace_id in sorted({s.trace_id for s in spans if s.trace_id}):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO traces
                        (trace_id, name, project, status, start_time, created_at)
                    VALUES (?, 'pending', 'default', 'running', ?, ?)
                    """,
                    (trace_id, now_ms(), now_ms()),
                )
            for span in spans:
                conn.execute(
                    """
                    INSERT INTO spans (
                        span_id, trace_id, parent_span_id, name, kind, status,
                        start_time, end_time, duration_ms, input, output, error, error_type,
                        attributes, model, provider, prompt_tokens, completion_tokens,
                        total_tokens, cost, finish_reason, tool_name, tool_args, seq
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(span_id) DO UPDATE SET
                        parent_span_id=excluded.parent_span_id,
                        name=excluded.name,
                        kind=excluded.kind,
                        status=excluded.status,
                        start_time=excluded.start_time,
                        end_time=excluded.end_time,
                        duration_ms=excluded.duration_ms,
                        input=excluded.input,
                        output=excluded.output,
                        error=excluded.error,
                        error_type=excluded.error_type,
                        attributes=excluded.attributes,
                        model=excluded.model,
                        provider=excluded.provider,
                        prompt_tokens=excluded.prompt_tokens,
                        completion_tokens=excluded.completion_tokens,
                        total_tokens=excluded.total_tokens,
                        cost=excluded.cost,
                        finish_reason=excluded.finish_reason,
                        tool_name=excluded.tool_name,
                        tool_args=excluded.tool_args,
                        seq=excluded.seq
                    """,
                    (
                        span.span_id,
                        span.trace_id,
                        span.parent_span_id,
                        span.name,
                        _enum_value(span.kind),
                        _status_value(span.status),
                        span.start_time,
                        span.end_time,
                        span.duration_ms,
                        jsonutil.dumps(span.input),
                        jsonutil.dumps(span.output),
                        span.error,
                        span.error_type,
                        jsonutil.dumps(span.attributes),
                        span.model,
                        span.provider,
                        span.prompt_tokens,
                        span.completion_tokens,
                        span.total_tokens,
                        span.cost,
                        span.finish_reason,
                        span.tool_name,
                        jsonutil.dumps(span.tool_args),
                        span.seq,
                    ),
                )
                conn.execute("DELETE FROM span_events WHERE span_id = ?", (span.span_id,))
                for ev in span.events:
                    conn.execute(
                        "INSERT INTO span_events (trace_id, span_id, name, timestamp, attributes)"
                        " VALUES (?,?,?,?,?)",
                        (
                            span.trace_id,
                            span.span_id,
                            ev.name,
                            ev.timestamp,
                            jsonutil.dumps(ev.attributes),
                        ),
                    )
            conn.commit()
        return len(spans)

    def ingest(self, items: list[dict[str, Any]]) -> dict[str, int]:
        """批量摄入导出器上报的数据。items 元素形如 {"type": "trace"|"span", "data": {...}}。"""
        traces: list[Trace] = []
        spans: list[Span] = []
        for item in items:
            data = item.get("data") or {}
            if item.get("type") == "trace":
                traces.append(Trace.from_dict(data))
            elif item.get("type") == "span":
                spans.append(Span.from_dict(data))
        for trace in traces:
            self.upsert_trace(trace)
        span_count = self.upsert_spans(spans)
        touched = {s.trace_id for s in spans} | {t.trace_id for t in traces}
        for trace_id in touched:
            self.recompute_aggregates(trace_id)
        return {"traces": len(traces), "spans": span_count}

    def recompute_aggregates(self, trace_id: str) -> None:
        """由 span 明细重算 trace 聚合指标（token/cost/错误数）。"""
        spans = self.get_spans(trace_id)
        if not spans:
            return
        agg = aggregate(spans)
        with self._write_lock:
            self.conn.execute(
                """
                UPDATE traces SET
                    prompt_tokens=?, completion_tokens=?, total_tokens=?,
                    total_cost=?, span_count=?, error_count=?
                WHERE trace_id=?
                """,
                (
                    agg["prompt_tokens"],
                    agg["completion_tokens"],
                    agg["total_tokens"],
                    agg["total_cost"],
                    agg["span_count"],
                    agg["error_count"],
                    trace_id,
                ),
            )
            self.conn.commit()

    def delete_trace(self, trace_id: str) -> bool:
        with self._write_lock:
            cur = self.conn.execute("DELETE FROM traces WHERE trace_id = ?", (trace_id,))
            self.conn.execute("DELETE FROM spans WHERE trace_id = ?", (trace_id,))
            self.conn.execute("DELETE FROM cassettes WHERE trace_id = ?", (trace_id,))
            self.conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ 读取
    def get_trace(self, trace_id: str) -> Trace | None:
        row = self.conn.execute(
            "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
        ).fetchone()
        return _row_to_trace(row) if row else None

    def get_spans(self, trace_id: str) -> list[Span]:
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY seq ASC, start_time ASC",
            (trace_id,),
        ).fetchall()
        if not rows:
            return []
        events_by_span: dict[str, list[SpanEvent]] = {}
        ev_rows = self.conn.execute(
            "SELECT * FROM span_events WHERE trace_id = ? ORDER BY timestamp ASC",
            (trace_id,),
        ).fetchall()
        for er in ev_rows:
            events_by_span.setdefault(er["span_id"], []).append(
                SpanEvent(
                    name=er["name"],
                    timestamp=er["timestamp"],
                    attributes=jsonutil.loads(er["attributes"], {}),
                )
            )
        return [_row_to_span(r, events_by_span.get(r["span_id"], [])) for r in rows]

    def get_trace_detail(self, trace_id: str) -> dict[str, Any] | None:
        trace = self.get_trace(trace_id)
        if trace is None:
            return None
        spans = self.get_spans(trace_id)
        cassettes = self.get_cassettes(trace_id)
        return {
            "trace": trace.to_dict(),
            "spans": [s.to_dict() for s in spans],
            "cassette_count": len(cassettes),
            "cassette_kinds": {
                kind: sum(1 for c in cassettes if c["kind"] == kind)
                for kind in sorted({c["kind"] for c in cassettes})
            },
        }

    def list_traces(
        self,
        *,
        project: str | None = None,
        status: str | None = None,
        source: str | None = None,
        q: str | None = None,
        min_cost: float | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Trace], int]:
        where: list[str] = []
        params: list[Any] = []
        if project:
            where.append("project = ?")
            params.append(project)
        if status:
            where.append("status = ?")
            params.append(status)
        if source:
            where.append("source = ?")
            params.append(source)
        if q:
            where.append("(name LIKE ? OR trace_id LIKE ? OR input LIKE ? OR tags LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like, like])
        if min_cost is not None:
            where.append("total_cost >= ?")
            params.append(min_cost)
        if since is not None:
            where.append("start_time >= ?")
            params.append(since)
        if until is not None:
            where.append("start_time <= ?")
            params.append(until)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        total = self.conn.execute(
            f"SELECT COUNT(*) AS c FROM traces {clause}", params
        ).fetchone()["c"]
        rows = self.conn.execute(
            f"SELECT * FROM traces {clause} ORDER BY start_time DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return [_row_to_trace(r) for r in rows], int(total)

    def projects(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT project FROM traces ORDER BY project"
        ).fetchall()
        return [r["project"] for r in rows]

    def stats(
        self, *, project: str | None = None, since: float | None = None
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if project:
            where.append("project = ?")
            params.append(project)
        if since is not None:
            where.append("start_time >= ?")
            params.append(since)
        clause = f"WHERE {' AND '.join(where)}" if where else ""

        rows = self.conn.execute(
            f"SELECT status, duration_ms, total_cost, total_tokens, start_time FROM traces {clause}",
            params,
        ).fetchall()
        total = len(rows)
        errors = sum(1 for r in rows if r["status"] == Status.ERROR.value)
        durations = sorted(r["duration_ms"] for r in rows if r["duration_ms"] is not None)
        cost = sum(r["total_cost"] or 0.0 for r in rows)
        tokens = sum(r["total_tokens"] or 0 for r in rows)

        span_where: list[str] = []
        span_params: list[Any] = []
        if project:
            span_where.append("t.project = ?")
            span_params.append(project)
        if since is not None:
            span_where.append("t.start_time >= ?")
            span_params.append(since)
        span_clause = f"WHERE {' AND '.join(span_where)}" if span_where else ""
        model_rows = self.conn.execute(
            f"""
            SELECT s.model AS model,
                   COUNT(*) AS calls,
                   SUM(s.total_tokens) AS tokens,
                   SUM(s.cost) AS cost,
                   AVG(s.duration_ms) AS avg_latency_ms
            FROM spans s JOIN traces t ON t.trace_id = s.trace_id
            {span_clause} {'AND' if span_clause else 'WHERE'} s.kind = 'llm' AND s.model IS NOT NULL
            GROUP BY s.model ORDER BY calls DESC
            """,
            span_params,
        ).fetchall()
        tool_rows = self.conn.execute(
            f"""
            SELECT s.tool_name AS tool,
                   COUNT(*) AS calls,
                   SUM(CASE WHEN s.status = 'error' THEN 1 ELSE 0 END) AS errors,
                   AVG(s.duration_ms) AS avg_latency_ms
            FROM spans s JOIN traces t ON t.trace_id = s.trace_id
            {span_clause} {'AND' if span_clause else 'WHERE'} s.kind = 'tool' AND s.tool_name IS NOT NULL
            GROUP BY s.tool_name ORDER BY calls DESC
            """,
            span_params,
        ).fetchall()

        by_day: dict[str, dict[str, float]] = {}
        for r in rows:
            day = _day_key(r["start_time"])
            bucket = by_day.setdefault(day, {"traces": 0, "errors": 0, "cost": 0.0, "tokens": 0})
            bucket["traces"] += 1
            bucket["errors"] += 1 if r["status"] == Status.ERROR.value else 0
            bucket["cost"] += r["total_cost"] or 0.0
            bucket["tokens"] += r["total_tokens"] or 0

        return {
            "traces": total,
            "errors": errors,
            "error_rate": round(errors / total, 4) if total else 0.0,
            "avg_latency_ms": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "p50_latency_ms": _percentile(durations, 0.50),
            "p95_latency_ms": _percentile(durations, 0.95),
            "total_cost": round(cost, 8),
            "total_tokens": int(tokens),
            "by_model": [
                {
                    "model": r["model"],
                    "calls": r["calls"],
                    "tokens": int(r["tokens"] or 0),
                    "cost": round(r["cost"] or 0.0, 8),
                    "avg_latency_ms": round(r["avg_latency_ms"] or 0.0, 2),
                }
                for r in model_rows
            ],
            "by_tool": [
                {
                    "tool": r["tool"],
                    "calls": r["calls"],
                    "errors": int(r["errors"] or 0),
                    "avg_latency_ms": round(r["avg_latency_ms"] or 0.0, 2),
                }
                for r in tool_rows
            ],
            "by_day": [
                {"day": day, **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in bucket.items()}}
                for day, bucket in sorted(by_day.items())
            ],
        }

    # ------------------------------------------------------------------ 录制带
    def add_cassette(
        self,
        *,
        trace_id: str,
        kind: str,
        seq: int,
        request_hash: str,
        request: Any,
        response: Any,
        error: str | None = None,
    ) -> None:
        with self._write_lock:
            self.conn.execute(
                """
                INSERT INTO cassettes
                    (trace_id, kind, seq, request_hash, request_json, response_json, error, created_at)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    trace_id,
                    kind,
                    seq,
                    request_hash,
                    jsonutil.canonical_json(request),
                    jsonutil.canonical_json(response),
                    error,
                    now_ms(),
                ),
            )
            self.conn.commit()

    def find_cassette(self, trace_id: str, kind: str, request_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT * FROM cassettes
            WHERE trace_id = ? AND kind = ? AND request_hash = ?
            ORDER BY seq ASC LIMIT 1
            """,
            (trace_id, kind, request_hash),
        ).fetchone()
        return _row_to_cassette(row) if row else None

    def get_cassettes(self, trace_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM cassettes WHERE trace_id = ? ORDER BY kind, seq", (trace_id,)
        ).fetchall()
        return [_row_to_cassette(r) for r in rows]

    # ------------------------------------------------------------------ 评测
    def create_eval_run(self, run: dict[str, Any]) -> None:
        with self._write_lock:
            self.conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, dataset_name, dataset_path, project, provider, model, status,
                    total_cases, started_at, config_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run["run_id"],
                    run["dataset_name"],
                    run.get("dataset_path"),
                    run.get("project", "default"),
                    run["provider"],
                    run.get("model"),
                    run.get("status", "running"),
                    run.get("total_cases", 0),
                    run.get("started_at", now_ms()),
                    jsonutil.dumps(run.get("config") or {}),
                ),
            )
            self.conn.commit()

    def finalize_eval_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status",
            "passed_cases",
            "failed_cases",
            "total_cost",
            "total_tokens",
            "avg_latency_ms",
            "p95_latency_ms",
            "finished_at",
            "total_cases",
        }
        keys = [k for k in fields if k in allowed]
        if not keys:
            return
        assignments = ", ".join(f"{k} = ?" for k in keys)
        with self._write_lock:
            self.conn.execute(
                f"UPDATE eval_runs SET {assignments} WHERE run_id = ?",
                [*[fields[k] for k in keys], run_id],
            )
            self.conn.commit()

    def add_eval_result(self, run_id: str, result: dict[str, Any]) -> None:
        with self._write_lock:
            self.conn.execute(
                """
                INSERT INTO eval_results (
                    run_id, case_id, trace_id, passed, answer, error,
                    latency_ms, cost, tokens, tool_sequence, assertions
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    result["case_id"],
                    result.get("trace_id"),
                    1 if result.get("passed") else 0,
                    result.get("answer"),
                    result.get("error"),
                    result.get("latency_ms", 0.0),
                    result.get("cost", 0.0),
                    result.get("tokens", 0),
                    jsonutil.dumps(result.get("tool_sequence") or []),
                    jsonutil.dumps(result.get("assertions") or []),
                ),
            )
            self.conn.commit()

    def list_eval_runs(self, *, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
        total = self.conn.execute("SELECT COUNT(*) AS c FROM eval_runs").fetchone()["c"]
        rows = self.conn.execute(
            "SELECT * FROM eval_runs ORDER BY started_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_row_to_eval_run(r) for r in rows], int(total)

    def get_eval_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return _row_to_eval_run(row) if row else None

    def get_eval_results(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM eval_results WHERE run_id = ? ORDER BY id ASC", (run_id,)
        ).fetchall()
        return [
            {
                "case_id": r["case_id"],
                "trace_id": r["trace_id"],
                "passed": bool(r["passed"]),
                "answer": r["answer"],
                "error": r["error"],
                "latency_ms": r["latency_ms"],
                "cost": r["cost"],
                "tokens": r["tokens"],
                "tool_sequence": jsonutil.loads(r["tool_sequence"], []),
                "assertions": jsonutil.loads(r["assertions"], []),
            }
            for r in rows
        ]


# ---------------------------------------------------------------------- 工具
def _enum_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _status_value(value: Any) -> str:
    return _enum_value(value) if value is not None else Status.RUNNING.value


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return round(sorted_values[idx], 2)


def _day_key(epoch_ms: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(epoch_ms / 1000.0).strftime("%Y-%m-%d")


def _row_to_trace(row: sqlite3.Row) -> Trace:
    return Trace(
        trace_id=row["trace_id"],
        name=row["name"],
        project=row["project"],
        status=_coerce(Status, row["status"], Status.OK),
        start_time=row["start_time"],
        end_time=row["end_time"],
        duration_ms=row["duration_ms"],
        input=jsonutil.loads(row["input"]),
        output=jsonutil.loads(row["output"]),
        error=row["error"],
        tags=jsonutil.loads(row["tags"], {}),
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        total_tokens=row["total_tokens"],
        total_cost=row["total_cost"],
        span_count=row["span_count"],
        error_count=row["error_count"],
        source=_coerce(TraceSource, row["source"], TraceSource.LIVE),
        parent_trace_id=row["parent_trace_id"],
        source_trace_id=row["source_trace_id"],
    )


def _coerce(enum_cls: type, value: Any, default: Any) -> Any:
    try:
        return enum_cls(value)
    except (ValueError, TypeError):
        return default


def _row_to_span(row: sqlite3.Row, events: list[SpanEvent]) -> Span:
    return Span(
        span_id=row["span_id"],
        trace_id=row["trace_id"],
        parent_span_id=row["parent_span_id"],
        name=row["name"],
        kind=_coerce(SpanKind, row["kind"], SpanKind.CHAIN),
        status=_coerce(Status, row["status"], Status.OK),
        start_time=row["start_time"],
        end_time=row["end_time"],
        duration_ms=row["duration_ms"],
        input=jsonutil.loads(row["input"]),
        output=jsonutil.loads(row["output"]),
        error=row["error"],
        error_type=row["error_type"],
        attributes=jsonutil.loads(row["attributes"], {}),
        model=row["model"],
        provider=row["provider"],
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        total_tokens=row["total_tokens"],
        cost=row["cost"],
        finish_reason=row["finish_reason"],
        tool_name=row["tool_name"],
        tool_args=jsonutil.loads(row["tool_args"]),
        seq=row["seq"],
        events=events,
    )


def _row_to_cassette(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "trace_id": row["trace_id"],
        "kind": row["kind"],
        "seq": row["seq"],
        "request_hash": row["request_hash"],
        "request": jsonutil.loads(row["request_json"]),
        "response": jsonutil.loads(row["response_json"]),
        "error": row["error"],
        "created_at": row["created_at"],
    }


def _row_to_eval_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "dataset_name": row["dataset_name"],
        "dataset_path": row["dataset_path"],
        "project": row["project"],
        "provider": row["provider"],
        "model": row["model"],
        "status": row["status"],
        "total_cases": row["total_cases"],
        "passed_cases": row["passed_cases"],
        "failed_cases": row["failed_cases"],
        "total_cost": row["total_cost"],
        "total_tokens": row["total_tokens"],
        "avg_latency_ms": row["avg_latency_ms"],
        "p95_latency_ms": row["p95_latency_ms"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "config": jsonutil.loads(row["config_json"], {}),
    }
