"""AgentTrace 命令行入口。

    agenttrace serve                     启动服务与看板
    agenttrace demo                      离线跑一遍：埋点 → 录制 → 重放 → 比对
    agenttrace eval run <dataset>        跑评测集并输出报告（CI 友好，失败返回非 0）
    agenttrace traces                    列出 trace
    agenttrace trace <trace_id>          查看单条 trace 详情
    agenttrace replay <trace_id>         确定性重放并输出差异
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agenttrace.agent.loop import Agent, AgentConfig
from agenttrace.agent.tools import default_tools
from agenttrace.eval import EvalRunner, load_dataset
from agenttrace.eval.report import summary_dict, to_json, to_markdown
from agenttrace.providers import build_provider
from agenttrace.replay import (
    RecordingProvider,
    RecordingToolRunner,
    ReplayMissError,
    replay_trace,
)
from agenttrace.sdk.exporters import StoreExporter
from agenttrace.sdk.tracer import Tracer
from agenttrace.store import TraceStore

DEMO_TASKS = [
    "差旅报销标准是多少？另外帮我算一下 1250*3+99",
    "把 12 公斤换算成磅",
    "请给出 DOC-005 的详细内容",
    "费用报销流程是什么？需要在几天内提交？",
    "A100 的额定功率是多少？",
]


def _store(args: argparse.Namespace) -> TraceStore:
    return TraceStore(args.db)


def _tracer(store: TraceStore, project: str) -> Tracer:
    return Tracer(project=project, exporter=StoreExporter(store), service="agenttrace-cli")


# ---------------------------------------------------------------------- serve
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from agenttrace.server import create_app

    app = create_app(
        args.db,
        api_key=args.api_key,
        datasets_dir=args.datasets_dir,
        project=args.project,
    )
    print(f"AgentTrace 服务启动: http://{args.host}:{args.port}  (db={args.db})")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload, log_level=args.log_level)
    return 0


# ---------------------------------------------------------------------- demo
def cmd_demo(args: argparse.Namespace) -> int:
    store = _store(args)
    tracer = _tracer(store, args.project)
    provider = build_provider(args.provider, model=args.model)
    tools = default_tools()
    if args.record:
        provider = RecordingProvider(provider, store)
        tools = RecordingToolRunner(tools, store)
    agent = Agent(tracer, provider, tools, AgentConfig(model=args.model or "deepseek-chat"))

    tasks = DEMO_TASKS
    if args.tasks_file:
        tasks = [
            line.strip()
            for line in Path(args.tasks_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    results = []
    print(f"▶ 运行 {len(tasks)} 个任务（provider={args.provider}, record={args.record}）\n")
    for task in tasks:
        result = agent.run(task, tags={"source": "demo"})
        results.append(result)
        print(f"任务: {task}")
        print(f"  答案: {result.answer[:120]}")
        print(
            f"  工具: {' → '.join(result.tool_sequence) or '-'} | "
            f"steps={result.steps} tokens={result.total_tokens} "
            f"cost=${result.cost:.6f} latency={result.latency_ms:.1f}ms"
        )
        print(f"  trace: {result.trace_id}\n")

    if args.record and results:
        print("▶ 确定性重放校验\n")
        for result in results:
            try:
                report = replay_trace(store, tracer, result.trace_id, tools=default_tools())
            except ReplayMissError as exc:
                print(f"  ✗ {result.trace_id[:12]} 重放失败: {exc}")
                continue
            diff = report["diff"]
            mark = "✓ 一致" if diff["identical"] else "⚠ 差异"
            print(
                f"  {mark} {result.trace_id[:12]} → {report['replay_trace_id'][:12]} "
                f"(llm {report['provider']['hits']}/{report['provider']['misses']}, "
                f"tool {report['tools']['hits']}/{report['tools']['misses']}, "
                f"token Δ={diff['metrics']['tokens_delta']})"
            )

    stats = store.stats(project=args.project)
    print(
        f"\n▶ 汇总: traces={stats['traces']} errors={stats['errors']} "
        f"cost=${stats['total_cost']:.6f} tokens={stats['total_tokens']} "
        f"p95={stats['p95_latency_ms']}ms"
    )
    print(f"数据库: {args.db}")
    print("启动看板查看: agenttrace serve --db " + args.db)
    return 0


# ---------------------------------------------------------------------- eval
def cmd_eval_run(args: argparse.Namespace) -> int:
    store = _store(args)
    dataset = load_dataset(args.dataset)
    runner = EvalRunner(store, project=args.project)
    run = runner.run(
        dataset,
        dataset_path=str(args.dataset),
        provider=args.provider,
        model=args.model,
        case_ids=args.case or None,
        run_id=args.run_id,
    )

    report = to_markdown(run)
    print(report)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"Markdown 报告: {args.report}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(to_json(run), encoding="utf-8")
        print(f"JSON 报告: {args.json}")
    if args.summary:
        print(json.dumps(summary_dict(run), ensure_ascii=False))

    return 1 if (run.failed_cases and not args.no_fail) else 0


# ---------------------------------------------------------------------- traces
def cmd_traces(args: argparse.Namespace) -> int:
    store = _store(args)
    traces, total = store.list_traces(
        project=args.project,
        status=args.status,
        source=args.source,
        q=args.q,
        limit=args.limit,
    )
    if not traces:
        print("没有 trace")
        return 0
    header = f"{'TRACE_ID':<34}{'时间':<20}{'状态':<9}{'来源':<8}{'耗时(ms)':>10}{'token':>8}{'成本($)':>12}  名称"
    print(header)
    print("-" * len(header))
    for t in traces:
        print(
            f"{t.trace_id:<34}{_fmt_time(t.start_time):<20}{_status(t.status):<9}"
            f"{_enum(t.source):<8}{(t.duration_ms or 0):>10.1f}{t.total_tokens:>8}"
            f"{t.total_cost:>12.6f}  {t.name}"
        )
    print(f"\n共 {total} 条（显示 {len(traces)}）")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    store = _store(args)
    detail = store.get_trace_detail(args.trace_id)
    if detail is None:
        print(f"trace 不存在: {args.trace_id}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(detail, ensure_ascii=False, indent=2))
        return 0

    trace = detail["trace"]
    print(f"trace_id : {trace['trace_id']}")
    print(f"name     : {trace['name']}  [{trace['status']}] source={trace['source']}")
    print(f"project  : {trace['project']}")
    print(f"duration : {trace['duration_ms']} ms")
    print(
        f"tokens   : {trace['total_tokens']} "
        f"(prompt {trace['prompt_tokens']} / completion {trace['completion_tokens']})"
    )
    print(f"cost     : ${trace['total_cost']:.8f}")
    print(f"spans    : {trace['span_count']}（错误 {trace['error_count']}）")
    print(f"cassettes: {detail['cassette_count']}")
    print(f"input    : {json.dumps(trace['input'], ensure_ascii=False)[:200]}")
    print(f"output   : {json.dumps(trace['output'], ensure_ascii=False)[:300]}")
    print("\nspans:")
    for span in detail["spans"]:
        indent = "  " * _depth(span, detail["spans"])
        extra = ""
        if span.get("model"):
            extra = f" model={span['model']} tokens={span['total_tokens']} cost=${span['cost']:.8f}"
        if span.get("tool_name"):
            extra = f" tool={span['tool_name']}"
        print(
            f"{indent}- [{span['kind']:<9}] {span['name']:<20} "
            f"{span['status']:<6} {(span['duration_ms'] or 0):>8.2f}ms{extra}"
        )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    store = _store(args)
    tracer = _tracer(store, args.project)
    try:
        report = replay_trace(
            store,
            tracer,
            args.trace_id,
            tools=default_tools(),
            strict=not args.loose,
            fallback_provider=build_provider("deterministic") if args.loose else None,
        )
    except ReplayMissError as exc:
        print(f"重放失败: {exc}", file=sys.stderr)
        return 1

    diff = report["diff"]
    print(f"原 trace   : {report['source_trace_id']}")
    print(f"重放 trace : {report['replay_trace_id']}")
    print(f"LLM 命中   : {report['provider']['hits']} / 未命中 {report['provider']['misses']}")
    print(f"工具命中   : {report['tools']['hits']} / 未命中 {report['tools']['misses']}")
    print(f"行为一致   : {'是' if diff['identical'] else '否'}")
    print(f"指标差异   : {json.dumps(diff['metrics'], ensure_ascii=False)}")
    if diff["differences"]:
        print("\n差异明细:")
        for item in diff["differences"]:
            print(f"  - {item['field']}:")
            print(f"      原  : {json.dumps(item['source'], ensure_ascii=False)[:200]}")
            print(f"      重放: {json.dumps(item['replay'], ensure_ascii=False)[:200]}")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if diff["identical"] else 2


# ---------------------------------------------------------------------- 辅助
def _enum(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _status(value: Any) -> str:
    return _enum(value)


def _fmt_time(epoch_ms: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(epoch_ms / 1000).strftime("%m-%d %H:%M:%S")


def _depth(span: dict[str, Any], spans: list[dict[str, Any]]) -> int:
    by_id = {s["span_id"]: s for s in spans}
    depth = 0
    current = span
    while current.get("parent_span_id") in by_id:
        current = by_id[current["parent_span_id"]]
        depth += 1
        if depth > 20:  # 防御环
            break
    return depth


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default="data/agenttrace.db", help="SQLite 数据库路径")
    common.add_argument("--project", default="default", help="项目名")

    parser = argparse.ArgumentParser(
        prog="agenttrace", description="AgentTrace —— Agent 可观测、确定性重放与评测回归平台"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", parents=[common], help="启动 HTTP 服务与看板")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--api-key", default=None, help="启用鉴权（也可设置 AGENTTRACE_API_KEY）")
    p_serve.add_argument("--datasets-dir", default=None)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument("--log-level", default="info")
    p_serve.set_defaults(func=cmd_serve)

    p_demo = sub.add_parser("demo", parents=[common], help="离线跑一遍埋点/录制/重放/比对")
    p_demo.add_argument("--provider", default="deterministic", choices=["deterministic", "live"])
    p_demo.add_argument("--model", default=None)
    p_demo.add_argument("--tasks-file", default=None, help="每行一个任务")
    p_demo.add_argument("--no-record", dest="record", action="store_false")
    p_demo.set_defaults(func=cmd_demo, record=True)

    p_eval = sub.add_parser("eval", help="评测")
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)
    p_run = eval_sub.add_parser("run", parents=[common], help="运行评测集")
    p_run.add_argument("dataset", help="数据集文件（yaml/json）")
    p_run.add_argument("--provider", default="deterministic", choices=["deterministic", "scripted", "live"])
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--case", action="append", help="只跑指定用例（可重复）")
    p_run.add_argument("--report", default=None, help="输出 Markdown 报告路径")
    p_run.add_argument("--json", default=None, help="输出 JSON 报告路径")
    p_run.add_argument("--summary", action="store_true", help="打印精简 JSON 摘要")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--no-fail", action="store_true", help="有失败用例时也返回 0")
    p_run.set_defaults(func=cmd_eval_run)

    p_traces = sub.add_parser("traces", parents=[common], help="列出 trace")
    p_traces.add_argument("--status", default=None)
    p_traces.add_argument("--source", default=None)
    p_traces.add_argument("--q", default=None)
    p_traces.add_argument("--limit", type=int, default=20)
    p_traces.set_defaults(func=cmd_traces)

    p_trace = sub.add_parser("trace", parents=[common], help="查看单条 trace")
    p_trace.add_argument("trace_id")
    p_trace.add_argument("--json", action="store_true")
    p_trace.set_defaults(func=cmd_trace)

    p_replay = sub.add_parser("replay", parents=[common], help="确定性重放")
    p_replay.add_argument("trace_id")
    p_replay.add_argument("--loose", action="store_true", help="未命中时回落到 deterministic provider")
    p_replay.add_argument("--json", action="store_true")
    p_replay.set_defaults(func=cmd_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
