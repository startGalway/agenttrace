"""评测执行器：逐用例跑 agent → 落 trace → 断言 → 汇总入库。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agenttrace.agent.loop import Agent, AgentConfig, AgentRunError
from agenttrace.agent.tools import ToolRunner, default_tools
from agenttrace.eval.assertions import EvalContext, evaluate
from agenttrace.eval.dataset import EvalCase, EvalDataset
from agenttrace.ids import new_run_id, now_ms
from agenttrace.models import SpanKind, TraceSource
from agenttrace.providers import (
    DeterministicProvider,
    LLMProvider,
    OpenAICompatProvider,
    ScriptedProvider,
)
from agenttrace.replay import RecordingProvider, RecordingToolRunner
from agenttrace.sdk.exporters import StoreExporter
from agenttrace.sdk.tracer import Tracer
from agenttrace.store import TraceStore

DEFAULT_MODEL = "deepseek-chat"


@dataclass
class CaseResult:
    case_id: str
    trace_id: str | None = None
    passed: bool = False
    answer: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    cost: float = 0.0
    tokens: int = 0
    tool_sequence: list[str] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "trace_id": self.trace_id,
            "passed": self.passed,
            "answer": self.answer,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "cost": self.cost,
            "tokens": self.tokens,
            "tool_sequence": self.tool_sequence,
            "assertions": self.assertions,
            "tags": self.tags,
        }


@dataclass
class EvalRunResult:
    run_id: str
    dataset_name: str
    dataset_path: str | None = None
    project: str = "default"
    provider: str = "deterministic"
    model: str | None = None
    status: str = "running"
    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    total_cost: float = 0.0
    total_tokens: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    started_at: float = 0.0
    finished_at: float | None = None
    results: list[CaseResult] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return round(self.passed_cases / self.total_cases, 4) if self.total_cases else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_name": self.dataset_name,
            "dataset_path": self.dataset_path,
            "project": self.project,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "pass_rate": self.pass_rate,
            "total_cost": self.total_cost,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": self.avg_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "config": self.config,
            "results": [r.to_dict() for r in self.results],
        }


class EvalRunner:
    def __init__(
        self,
        store: TraceStore,
        *,
        project: str = "default",
        tools: ToolRunner | None = None,
        record: bool = True,
        tracer: Tracer | None = None,
    ) -> None:
        self.store = store
        self.project = project
        self.record = record
        self.tracer = tracer or Tracer(
            project=project, exporter=StoreExporter(store), service="agenttrace-eval"
        )
        base_tools = tools if tools is not None else default_tools()
        self.tools: ToolRunner = (
            RecordingToolRunner(base_tools, store) if record else base_tools
        )

    # ------------------------------------------------------------------
    def run(
        self,
        dataset: EvalDataset,
        *,
        dataset_path: str | None = None,
        provider: str = "deterministic",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        case_ids: list[str] | None = None,
        tags: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> EvalRunResult:
        cases = self._select_cases(dataset, case_ids)
        run_id = run_id or new_run_id("eval")
        run = EvalRunResult(
            run_id=run_id,
            dataset_name=dataset.name,
            dataset_path=dataset_path,
            project=self.project,
            provider=provider,
            model=model or DEFAULT_MODEL,
            total_cases=len(cases),
            started_at=now_ms(),
            config={
                "record": self.record,
                "case_ids": case_ids,
                "tags": tags or {},
                "base_url": base_url,
            },
        )
        self.store.create_eval_run(
            {
                "run_id": run_id,
                "dataset_name": dataset.name,
                "dataset_path": dataset_path,
                "project": self.project,
                "provider": provider,
                "model": run.model,
                "status": "running",
                "total_cases": len(cases),
                "started_at": run.started_at,
                "config": run.config,
            }
        )

        live_provider = self._build_live_provider(provider, model, base_url, api_key)

        for case in cases:
            result = self._run_case(
                case,
                dataset=dataset,
                run_id=run_id,
                provider_name=provider,
                model=run.model or DEFAULT_MODEL,
                live_provider=live_provider,
                tags=tags,
            )
            run.results.append(result)
            self.store.add_eval_result(run_id, result.to_dict())

        latencies = sorted(r.latency_ms for r in run.results)
        run.passed_cases = sum(1 for r in run.results if r.passed)
        run.failed_cases = len(run.results) - run.passed_cases
        run.total_cost = round(sum(r.cost for r in run.results), 10)
        run.total_tokens = sum(r.tokens for r in run.results)
        run.avg_latency_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
        run.p95_latency_ms = _percentile(latencies, 0.95)
        run.finished_at = now_ms()
        run.status = "completed" if run.failed_cases == 0 else "failed"

        self.store.finalize_eval_run(
            run_id,
            status=run.status,
            passed_cases=run.passed_cases,
            failed_cases=run.failed_cases,
            total_cost=run.total_cost,
            total_tokens=run.total_tokens,
            avg_latency_ms=run.avg_latency_ms,
            p95_latency_ms=run.p95_latency_ms,
            finished_at=run.finished_at,
        )
        return run

    # ------------------------------------------------------------------
    def _select_cases(
        self, dataset: EvalDataset, case_ids: list[str] | None
    ) -> list[EvalCase]:
        if not case_ids:
            return list(dataset.cases)
        wanted = set(case_ids)
        selected = [c for c in dataset.cases if c.id in wanted]
        missing = wanted - {c.id for c in selected}
        if missing:
            raise ValueError(f"数据集 {dataset.name} 中不存在用例: {sorted(missing)}")
        return selected

    def _build_live_provider(
        self,
        provider: str,
        model: str | None,
        base_url: str | None,
        api_key: str | None,
    ) -> LLMProvider | None:
        if provider.lower() not in {"live", "openai", "openai_compat", "deepseek", "qwen"}:
            return None
        if base_url and api_key:
            return OpenAICompatProvider(base_url=base_url, api_key=api_key, default_model=model)
        return OpenAICompatProvider.from_env()

    def _case_provider(
        self,
        case: EvalCase,
        provider_name: str,
        model: str,
        live_provider: LLMProvider | None,
    ) -> LLMProvider:
        key = provider_name.lower()
        if key in {"scripted", "auto"} and case.mock_script:
            provider: LLMProvider = ScriptedProvider(case.mock_script, model=model)
        elif key in {"live", "openai", "openai_compat", "deepseek", "qwen"}:
            if live_provider is None:  # pragma: no cover
                raise ValueError("live provider 未初始化")
            provider = live_provider
        elif key == "scripted":
            provider = ScriptedProvider([], model=model)
        else:
            provider = DeterministicProvider(model=model)
        if self.record:
            provider = RecordingProvider(provider, self.store)
        return provider

    def _run_case(
        self,
        case: EvalCase,
        *,
        dataset: EvalDataset,
        run_id: str,
        provider_name: str,
        model: str,
        live_provider: LLMProvider | None,
        tags: dict[str, Any] | None,
    ) -> CaseResult:
        provider = self._case_provider(case, provider_name, model, live_provider)
        agent = Agent(
            self.tracer,
            provider,
            self.tools,
            AgentConfig(model=model, max_steps=case.max_steps or 6),
        )
        expected = dataset.expected_for(case)
        try:
            result = agent.run(
                case.task,
                source=TraceSource.EVAL,
                tags={
                    "eval.run_id": run_id,
                    "eval.dataset": dataset.name,
                    "eval.case_id": case.id,
                    **(tags or {}),
                },
                trace_name="agent.eval",
            )
        except AgentRunError as exc:
            ctx = EvalContext(error=str(exc))
            assertions = [a.to_dict() for a in evaluate(expected, ctx)]
            return CaseResult(
                case_id=case.id,
                trace_id=exc.trace_id,
                passed=False,
                error=str(exc),
                assertions=assertions,
                tags=case.tags,
            )

        ctx = EvalContext(
            answer=result.answer,
            tool_sequence=result.tool_sequence,
            tool_calls=self._tool_calls(result.trace_id),
            cost=result.cost,
            latency_ms=result.latency_ms,
            tokens=result.total_tokens,
            steps=result.steps,
            error=None,
        )
        assertions = [a.to_dict() for a in evaluate(expected, ctx)]
        return CaseResult(
            case_id=case.id,
            trace_id=result.trace_id,
            passed=all(a["passed"] for a in assertions),
            answer=result.answer,
            latency_ms=result.latency_ms,
            cost=result.cost,
            tokens=result.total_tokens,
            tool_sequence=result.tool_sequence,
            assertions=assertions,
            tags=case.tags,
        )

    def _tool_calls(self, trace_id: str) -> list[dict[str, Any]]:
        spans = self.store.get_spans(trace_id)
        return [
            {"name": s.tool_name, "args": s.tool_args}
            for s in spans
            if s.kind == SpanKind.TOOL
        ]


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return round(sorted_values[idx], 3)
