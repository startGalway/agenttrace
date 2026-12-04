# AgentTrace

**Agent 可观测性 · 确定性重放 · 评测回归平台**

一句话：给 Agent 装上「分布式追踪 + 时间机器 + 回归测试」。跑一次任务就能看到每一步 span、花了多少钱、调了哪些工具；任何一次线上运行都能零成本、零网络地重放复现；改动 prompt / 模型 / 工具后用数据集跑回归，防止能力退化。

```
┌──────────────┐   埋点 SDK    ┌───────────────┐   HTTP / 直写   ┌──────────────┐
│  你的 Agent   │ ────────────▶ │ Trace / Span  │ ─────────────▶ │  SQLite(WAL) │
│ (LLM + 工具)  │               │  + 录制带      │                │  traces/spans│
└──────┬───────┘               └───────────────┘                │  cassettes   │
       │                                                        │  eval_runs   │
       │  重放（读录制带，不调模型/工具）                          └──────┬───────┘
       ▼                                                               │
┌──────────────┐   断言     ┌───────────────┐   报告    ┌────────────────┴───┐
│ 评测 Runner   │ ─────────▶ │ 通过率/预算    │ ────────▶ │ 看板（瀑布图/重放） │
└──────────────┘            └───────────────┘           └────────────────────┘
```

---

## 1. 快速开始

```bash
# 安装
make install            # 等价于 python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 离线跑一遍全链路：埋点 → 录制 → 重放 → 比对（无需任何 API Key）
make demo

# 跑回归评测集，生成 Markdown/JSON 报告
make eval

# 启动服务与看板
make serve             # http://127.0.0.1:8000
```

`make demo` 的输出形如：

```
任务: 差旅报销标准是多少？另外帮我算一下 1250*3+99
  答案: 计算结果为 3849.0；根据《差旅报销标准》：一线城市住宿标准每晚不超过 600 元…
  工具: calculator → kb_search | steps=2 tokens=370 cost=$0.000132 latency=2.1ms
  trace: 8d0c34882efc...

▶ 确定性重放校验
  ✓ 一致 8d0c34882efc → 4f1c9ab0d2e1 (llm 2/0, tool 2/0, token Δ=0)
```

真实模型（OpenAI 兼容接口，DeepSeek / Qwen / vLLM / OpenAI 均可）：

```bash
export AGENTTRACE_LLM_BASE_URL=https://api.deepseek.com/v1
export AGENTTRACE_LLM_API_KEY=sk-xxx
export AGENTTRACE_LLM_MODEL=deepseek-chat

agenttrace demo --provider live
agenttrace eval run examples/datasets/regression.yaml --provider live
```

Docker：

```bash
docker compose up --build      # 看板 http://localhost:8000
```

---

## 2. 三个核心能力

### 2.1 可观测：Agent 版的分布式追踪

- OpenTelemetry 风格的 `trace → span` 树，span 类型覆盖 `agent / step / llm / tool / retriever / guardrail / evaluator`。
- LLM span 直接记录 `model / usage / cost / finish_reason`；工具 span 记录 `tool_name / args / result / 错误`。
- 成本按模型单价实时估算（内置常见模型价格，可用 `AGENTTRACE_PRICING_JSON` 覆盖；未知模型打 `pricing_missing` 标记）。
- 看板：概览统计（错误率、P95、成本、按模型/工具/天聚合）、trace 列表筛选、**span 瀑布图**、span 输入输出与事件明细。
- 埋点 SDK 通过 contextvars 做父子关系传播，天然支持多线程与 asyncio；导出器后台批量上报 + 指数退避重试 + 队列满丢最旧，**埋点永不阻塞业务**。

### 2.2 确定性重放：给 Agent 一次「时间机器」

Agent 难调试的根源是**外部交互不可控**：模型有随机性、工具会查数据库/调外部 API。重放的思路是把这些交互录下来，回放时原样喂回去。

- 录制：包装 Provider 与工具执行器，把每次「请求指纹 → 响应」写入录制带（cassette）。
- 指纹：`sha256(canonical_json(请求))`，覆盖所有影响输出的参数（模型、消息、tools schema、temperature、max_tokens、seed）。canonical JSON 键排序，保证跨进程、跨语言稳定。
- 回放：agent 循环真实重跑，但 LLM 与工具结果全部来自录制带 → **零成本、零网络、可无限次重复**。
- 校验：自动比对原 trace 与重放 trace 的答案、工具序列、状态、LLM 调用次数，并给出 token / 成本 / 耗时差异。
- 两种模式：`strict`（指纹未命中即报错，用于发现链路漂移）、宽松（未命中回落真实/Mock provider，用于「改了 prompt 之后看行为怎么变」）。

重放能做到什么、不能做到什么：

| | 保证 |
| --- | --- |
| 相同输入 + 相同录制带 | 答案、工具序列、token 与成本**逐位一致**（实测 Δ=0） |
| 改了 prompt / 工具 schema | 指纹变化 → 严格模式立即暴露「哪些调用不再命中」，正是回归信号 |
| 依赖系统时间 / 随机数 / 外部状态 | 不保证一致（应通过工具封装进录制带） |

### 2.3 评测回归：把「感觉变差了」变成可度量的门禁

- 数据集（YAML/JSON）：每个用例给 `task` + `expected`，数据集级 `defaults` 可被用例覆盖。
- 断言分三类：
  - **答案质量**：`answer_contains` / `answer_not_contains` / `answer_regex` / `exact_answer` / `json_schema`
  - **行为正确性**：`tool_sequence`（exact 或 subsequence）/ `tool_args_contain` / `must_call` / `must_not_call` / `min_tool_calls` / `max_tool_calls`
  - **资源预算**：`max_cost_usd` / `max_latency_ms` / `max_tokens` / `max_steps`
- 每次评测的每个用例都会落一条 `source=eval` 的 trace —— 失败用例可以一键点进瀑布图看「到底哪一步错了」，且**天然可重放**。
- CLI 返回码：有用例失败返回 `1`，可直接作为 CI 门禁（见 `.github/workflows/ci.yml`）。

数据集示例：

```yaml
name: agent-regression
defaults:
  max_latency_ms: 5000
cases:
  - id: travel-policy
    task: 差旅报销标准是多少？
    expected:
      answer_contains: ["600", "住宿"]
      must_call: [kb_search]
      max_cost_usd: 0.001
  - id: no-tool-smalltalk
    task: 你好
    expected:
      max_tool_calls: 0
      must_not_call: [calculator, kb_search]
```

---

## 3. 埋点 SDK 用法

```python
from agenttrace import Tracer, HttpExporter
from agenttrace.models import SpanKind
from agenttrace.sdk.instrument import trace_llm_call, trace_tool_call, traced

tracer = Tracer(project="my-agent", exporter=HttpExporter("http://localhost:8000"))

with tracer.trace("agent.run", input={"task": task}) as trace_ctx:
    with tracer.span("retrieve", kind=SpanKind.RETRIEVER) as span:
        span.set_output(vector_search(task))

    response = trace_llm_call(tracer, provider, request)      # 自动记录 usage / cost

    result = trace_tool_call(tracer, tools, "calculator", {"expression": "1+1"})

    trace_ctx.set_output({"answer": response.content})

tracer.shutdown()   # 或依赖 atexit / 进程退出前 flush
```

- 导出器：`HttpExporter`（生产）、`StoreExporter`（直写本地 SQLite，CLI/评测用）、`JsonlFileExporter`（离线归档）、`InMemoryExporter`（测试）。
- 没有活跃 trace 时 `tracer.span()` 会自动开一条隐式 trace，埋点不丢。
- 大 payload 自动裁剪并打 `__oversize__` / `__truncated_items__` 标记，避免撑爆存储。

接入已有 Agent 时，通常只需三步：把 provider 包一层 `RecordingProvider`、把工具执行器包一层 `RecordingToolRunner`、把 LLM/工具调用换成 `trace_llm_call` / `trace_tool_call`。

---

## 4. HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/health` | 健康检查（免鉴权） |
| POST | `/api/v1/ingest` | 批量上报 trace/span（SDK 的上报端点） |
| GET | `/api/v1/traces` | 列表：`project/status/source/q/min_cost/since/until/limit/offset` |
| GET | `/api/v1/traces/{id}` | 详情：trace + spans + 录制带统计 |
| DELETE | `/api/v1/traces/{id}` | 删除 |
| GET | `/api/v1/traces/{id}/cassettes` | 查看录制带 |
| POST | `/api/v1/traces/{id}/replay` | 确定性重放，返回新 trace 与差异报告 |
| GET | `/api/v1/stats` | 聚合统计（错误率、P50/P95、按模型/工具/天） |
| GET | `/api/v1/projects` | 项目列表 |
| POST | `/api/v1/agent/run` | 在线运行内置 Agent（Playground） |
| GET | `/api/v1/datasets` | 可用评测集 |
| POST | `/api/v1/evals/runs` | 异步发起评测（202 + run_id） |
| GET | `/api/v1/evals/runs` / `/{id}` | 评测列表 / 详情 |
| GET | `/api/v1/evals/runs/{id}/report` | Markdown 报告 |

鉴权：设置 `AGENTTRACE_API_KEY` 后，除 `/api/v1/health` 外都需要 `X-API-Key` 请求头。

---

## 5. 项目结构

```
agenttrace/
├── src/agenttrace/
│   ├── models.py            # Trace / Span / SpanEvent / 枚举 / 聚合
│   ├── ids.py  jsonutil.py  # ID、时钟、安全序列化与 canonical JSON
│   ├── store/               # SQLite schema + 仓库（幂等 upsert、统计、录制带、评测）
│   ├── sdk/                 # Tracer、上下文传播、导出器、成本单价、埋点封装
│   ├── providers/           # Provider 抽象、OpenAI 兼容、确定性 Mock、脚本 Mock
│   ├── agent/               # 参考 Agent：工具注册表 + 工具调用循环（全链路埋点）
│   ├── replay.py            # 录制带、重放编排、差异比对
│   ├── eval/                # 数据集、断言、执行器、报告
│   ├── server/              # FastAPI 应用与请求/响应模型
│   ├── ui/                  # 看板（原生 HTML/CSS/JS，无构建链）
│   └── cli.py               # 命令行
├── examples/datasets/       # 回归集、预算回归集
├── tests/                   # 79 个单测：SDK / 存储 / Agent / 重放 / 评测 / API / CLI
├── Dockerfile  docker-compose.yml  Makefile  .github/workflows/ci.yml
└── pyproject.toml
```

---

## 6. 设计取舍

- **为什么请求指纹用 canonical JSON 而不是「按顺序匹配」**：顺序匹配在 agent 逻辑微调（多一次重试、多一次追问）后整条带子失效；按内容指纹匹配则能精确指出「哪一次调用不再命中」，这本身就是最有价值的回归信号。
- **为什么消息与工具结果统一走 canonical JSON**：录制与重放两次构造出的消息必须逐字节一致，否则指纹漂移。`assistant_message` 的 tool_calls 参数与 `to_json_text` 都做了键排序。
- **为什么 span 要有 trace 内单调 `seq`**：数据库的物理顺序不可靠，`seq` 让瀑布图、重放比对、事件顺序在并发与重报场景下都稳定。
- **为什么 span 允许先于 trace 到达**：远程 SDK 是流式批量上报，trace 结束得比 span 晚；存储层用占位行 + 幂等 upsert 解决乱序与重复上报，聚合指标始终由 span 明细重算，不信任客户端上报的汇总值。
- **为什么默认 SQLite**：单文件、零运维、WAL 下读写并发足够支撑单机万级 trace；`TraceStore` 的接口按 Repository 隔离，换 Postgres 只需替换实现。
- **为什么埋点不能抛异常**：SDK 内部对序列化、导出、裁剪全部兜底（降级 + 告警），保证「观测系统故障不影响业务」。

---

## 7. 与生产级平台的差距（Roadmap）

| 现状 | 生产化方向 |
| --- | --- |
| SQLite 单机存储 | Postgres + 分区表 + 冷热分层 |
| 全量采集 | 按比例采样 + 错误/高成本 trace 强制全采 |
| 自有 span 模型 | 兼容 OpenTelemetry GenAI Semantic Conventions，双写导出 |
| 进程内队列导出 | 独立 collector 进程，避免与业务争抢资源 |
| 评测串行执行 | 用例级并发 + 结果缓存 + 分布式 worker |
| 无多租户 | project 级配额、RBAC、审计 |

---

## 8. 测试

```bash
make test        # 79 passed
```

覆盖重点：span 树与上下文隔离（多线程）、异常标记、成本核算、幂等写入与乱序到达、统计正确性、重放确定性（含未命中与错误回放）、断言引擎、评测 Runner（含预算回归拦截）、HTTP API 全链路、CLI 端到端。

---

## 9. License

MIT
