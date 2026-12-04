"""FastAPI 服务：数据摄入、查询、重放、评测与看板。"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from agenttrace import __version__
from agenttrace.agent.loop import Agent, AgentConfig, AgentRunError
from agenttrace.agent.tools import default_tools
from agenttrace.eval import EvalRunner, load_dataset
from agenttrace.eval.report import to_markdown
from agenttrace.ids import new_run_id, now_ms
from agenttrace.providers import DeterministicProvider, ScriptedProvider, build_provider
from agenttrace.replay import (
    RecordingProvider,
    RecordingToolRunner,
    ReplayMissError,
    replay_trace,
)
from agenttrace.sdk.exporters import StoreExporter
from agenttrace.sdk.tracer import Tracer
from agenttrace.server.schemas import (
    AgentRunRequest,
    EvalRunRequest,
    IngestRequest,
    ReplayRequest,
)
from agenttrace.store import TraceStore

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
DEFAULT_DB = "data/agenttrace.db"
DEFAULT_DATASETS_DIR = "examples/datasets"

logger = logging.getLogger("agenttrace.server")


def _telemetry_kwargs() -> dict[str, Any]:
    """FastAPI 新版本默认开启原生 OTel 遥测；本项目自带 trace 体系，显式关闭以避免额外依赖。"""
    try:
        from fastapi.telemetry import TelemetryConfig  # noqa: F401
    except Exception:  # pragma: no cover - 旧版本没有该模块
        return {}
    return {"telemetry": {"tracing": False, "metrics": False, "logs": False}}


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    *,
    api_key: str | None = None,
    datasets_dir: str | os.PathLike[str] | None = None,
    project: str = "default",
) -> FastAPI:
    resolved_db = str(db_path or os.environ.get("AGENTTRACE_DB", DEFAULT_DB))
    resolved_key = api_key or os.environ.get("AGENTTRACE_API_KEY") or None
    resolved_datasets = Path(
        datasets_dir or os.environ.get("AGENTTRACE_DATASETS_DIR", DEFAULT_DATASETS_DIR)
    ).expanduser()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TraceStore(resolved_db)
        app.state.store = store
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="AgentTrace",
        version=__version__,
        description="Agent 可观测性、确定性重放与评测回归平台",
        lifespan=lifespan,
        **_telemetry_kwargs(),
    )
    app.state.api_key = resolved_key
    app.state.datasets_dir = resolved_datasets
    app.state.project = project
    app.state.store = None

    # ---------------------------------------------------------------- 鉴权
    def require_key(
        request: Request, x_api_key: str | None = Header(default=None)
    ) -> None:
        expected = request.app.state.api_key
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="无效的 API Key")

    def get_store(request: Request) -> TraceStore:
        store = request.app.state.store
        if store is None:  # pragma: no cover - lifespan 未执行时
            store = TraceStore(resolved_db)
            request.app.state.store = store
        return store

    def make_tracer(store: TraceStore, project_name: str | None = None) -> Tracer:
        return Tracer(
            project=project_name or app.state.project,
            exporter=StoreExporter(store),
            service="agenttrace-server",
        )

    def resolve_dataset(name: str) -> Path:
        base = app.state.datasets_dir.resolve()
        candidate = (base / name).resolve()
        if base not in candidate.parents and candidate != base:
            raise HTTPException(status_code=400, detail="数据集路径越界")
        if candidate.is_dir():
            raise HTTPException(status_code=400, detail="数据集路径是目录")
        if not candidate.exists():
            for suffix in (".yaml", ".yml", ".json"):
                alt = candidate.with_suffix(suffix)
                if alt.exists():
                    return alt
            raise HTTPException(status_code=404, detail=f"数据集不存在: {name}")
        return candidate

    # ---------------------------------------------------------------- 基础
    @app.get("/api/v1/health")
    def health(store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "db": resolved_db,
            "auth": bool(app.state.api_key),
            "traces": store.list_traces(limit=1)[1],
        }

    @app.get("/api/v1/projects", dependencies=[Depends(require_key)])
    def projects(store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        return {"items": store.projects()}

    # ---------------------------------------------------------------- 摄入
    @app.post("/api/v1/ingest", dependencies=[Depends(require_key)])
    def ingest(
        payload: IngestRequest, store: TraceStore = Depends(get_store)
    ) -> dict[str, Any]:
        if len(payload.items) > 5000:
            raise HTTPException(status_code=413, detail="单批上报过大")
        result = store.ingest([item.model_dump() for item in payload.items])
        return {"status": "ok", **result}

    # ---------------------------------------------------------------- 查询
    @app.get("/api/v1/traces", dependencies=[Depends(require_key)])
    def list_traces(
        project: str | None = None,
        status: str | None = None,
        source: str | None = None,
        q: str | None = None,
        min_cost: float | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        store: TraceStore = Depends(get_store),
    ) -> dict[str, Any]:
        traces, total = store.list_traces(
            project=project,
            status=status,
            source=source,
            q=q,
            min_cost=min_cost,
            since=since,
            until=until,
            limit=limit,
            offset=offset,
        )
        return {
            "items": [t.to_dict() for t in traces],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/traces/{trace_id}", dependencies=[Depends(require_key)])
    def get_trace(trace_id: str, store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        detail = store.get_trace_detail(trace_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="trace 不存在")
        return detail

    @app.delete("/api/v1/traces/{trace_id}", dependencies=[Depends(require_key)])
    def delete_trace(trace_id: str, store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        if not store.delete_trace(trace_id):
            raise HTTPException(status_code=404, detail="trace 不存在")
        return {"status": "deleted", "trace_id": trace_id}

    @app.get("/api/v1/traces/{trace_id}/cassettes", dependencies=[Depends(require_key)])
    def get_cassettes(trace_id: str, store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        if store.get_trace(trace_id) is None:
            raise HTTPException(status_code=404, detail="trace 不存在")
        items = store.get_cassettes(trace_id)
        return {"items": items, "total": len(items)}

    @app.get("/api/v1/stats", dependencies=[Depends(require_key)])
    def stats(
        project: str | None = None,
        since: float | None = None,
        store: TraceStore = Depends(get_store),
    ) -> dict[str, Any]:
        return store.stats(project=project, since=since)

    # ---------------------------------------------------------------- 重放
    @app.post("/api/v1/traces/{trace_id}/replay", dependencies=[Depends(require_key)])
    def replay(
        trace_id: str,
        payload: ReplayRequest,
        store: TraceStore = Depends(get_store),
    ) -> dict[str, Any]:
        fallback = None
        if payload.fallback_provider == "deterministic":
            fallback = DeterministicProvider()
        elif payload.fallback_provider == "scripted":
            fallback = ScriptedProvider([])
        try:
            return replay_trace(
                store,
                make_tracer(store),
                trace_id,
                tools=default_tools(),
                strict=payload.strict,
                fallback_provider=fallback,
                max_steps=payload.max_steps,
            )
        except ReplayMissError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"重放失败: {exc}") from exc

    # ---------------------------------------------------------------- 在线运行
    @app.post("/api/v1/agent/run", dependencies=[Depends(require_key)])
    def run_agent(
        payload: AgentRunRequest, store: TraceStore = Depends(get_store)
    ) -> dict[str, Any]:
        try:
            provider = build_provider(payload.provider, model=payload.model)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tools = default_tools()
        if payload.record:
            provider = RecordingProvider(provider, store)
            tools = RecordingToolRunner(tools, store)
        agent = Agent(
            make_tracer(store, payload.project),
            provider,
            tools,
            AgentConfig(
                model=payload.model or "deepseek-chat",
                max_steps=payload.max_steps,
            ),
        )
        try:
            result = agent.run(payload.task, tags={"source": "api"})
        except AgentRunError as exc:
            raise HTTPException(
                status_code=500, detail={"error": str(exc), "trace_id": exc.trace_id}
            ) from exc
        return result.to_dict()

    # ---------------------------------------------------------------- 评测
    @app.get("/api/v1/datasets", dependencies=[Depends(require_key)])
    def datasets() -> dict[str, Any]:
        base = app.state.datasets_dir
        items = []
        if base.exists():
            for path in sorted(base.glob("*")):
                if path.suffix.lower() in {".yaml", ".yml", ".json"}:
                    items.append(
                        {
                            "name": path.stem,
                            "file": path.name,
                            "path": str(path),
                        }
                    )
        return {"items": items, "directory": str(base)}

    @app.post("/api/v1/evals/runs", status_code=202, dependencies=[Depends(require_key)])
    def create_eval_run(
        payload: EvalRunRequest, store: TraceStore = Depends(get_store)
    ) -> dict[str, Any]:
        path = resolve_dataset(payload.dataset)
        try:
            dataset = load_dataset(path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        run_id = new_run_id("eval")
        runner = EvalRunner(store, project=payload.project or app.state.project)

        def _background() -> None:
            try:
                runner.run(
                    dataset,
                    dataset_path=str(path),
                    provider=payload.provider,
                    model=payload.model,
                    case_ids=payload.case_ids,
                    tags=payload.tags,
                    run_id=run_id,
                )
            except Exception:  # noqa: BLE001
                logger.exception("评测运行失败: %s", run_id)
                store.finalize_eval_run(run_id, status="error", finished_at=now_ms())

        threading.Thread(target=_background, name=f"eval-{run_id}", daemon=True).start()
        return {
            "run_id": run_id,
            "status": "running",
            "dataset": dataset.name,
            "total_cases": len(dataset.cases),
        }

    @app.get("/api/v1/evals/runs", dependencies=[Depends(require_key)])
    def list_eval_runs(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        store: TraceStore = Depends(get_store),
    ) -> dict[str, Any]:
        runs, total = store.list_eval_runs(limit=limit, offset=offset)
        return {"items": runs, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/v1/evals/runs/{run_id}", dependencies=[Depends(require_key)])
    def get_eval_run(run_id: str, store: TraceStore = Depends(get_store)) -> dict[str, Any]:
        run = store.get_eval_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="评测运行不存在")
        results = store.get_eval_results(run_id)
        total = run["total_cases"] or len(results)
        run["pass_rate"] = round(run["passed_cases"] / total, 4) if total else 0.0
        run["results"] = results
        return run

    @app.get(
        "/api/v1/evals/runs/{run_id}/report",
        dependencies=[Depends(require_key)],
        response_class=PlainTextResponse,
    )
    def eval_report(run_id: str, store: TraceStore = Depends(get_store)) -> str:
        run = store.get_eval_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="评测运行不存在")
        results = store.get_eval_results(run_id)
        from agenttrace.eval.runner import CaseResult, EvalRunResult

        model = EvalRunResult(
            run_id=run["run_id"],
            dataset_name=run["dataset_name"],
            dataset_path=run["dataset_path"],
            project=run["project"],
            provider=run["provider"],
            model=run["model"],
            status=run["status"],
            total_cases=run["total_cases"],
            passed_cases=run["passed_cases"],
            failed_cases=run["failed_cases"],
            total_cost=run["total_cost"],
            total_tokens=run["total_tokens"],
            avg_latency_ms=run["avg_latency_ms"],
            p95_latency_ms=run["p95_latency_ms"],
            started_at=run["started_at"],
            finished_at=run["finished_at"],
            results=[
                CaseResult(
                    case_id=r["case_id"],
                    trace_id=r["trace_id"],
                    passed=r["passed"],
                    answer=r["answer"] or "",
                    error=r["error"],
                    latency_ms=r["latency_ms"],
                    cost=r["cost"],
                    tokens=r["tokens"],
                    tool_sequence=r["tool_sequence"],
                    assertions=r["assertions"],
                )
                for r in results
            ],
        )
        return to_markdown(model)

    # ---------------------------------------------------------------- 看板
    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    return app


app = create_app()
