-- AgentTrace 存储 schema（SQLite，开启 WAL）
-- 设计：trace 存聚合指标用于列表/统计，span 存明细，cassette 存可重放的外部交互。

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    trace_id          TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    project           TEXT NOT NULL DEFAULT 'default',
    status            TEXT NOT NULL DEFAULT 'running',
    start_time        REAL NOT NULL,
    end_time          REAL,
    duration_ms       REAL,
    input             TEXT,
    output            TEXT,
    error             TEXT,
    tags              TEXT NOT NULL DEFAULT '{}',
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    total_cost        REAL NOT NULL DEFAULT 0,
    span_count        INTEGER NOT NULL DEFAULT 0,
    error_count       INTEGER NOT NULL DEFAULT 0,
    source            TEXT NOT NULL DEFAULT 'live',
    parent_trace_id   TEXT,
    source_trace_id   TEXT,
    created_at        REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_project_start ON traces (project, start_time DESC);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces (status);
CREATE INDEX IF NOT EXISTS idx_traces_source ON traces (source);
CREATE INDEX IF NOT EXISTS idx_traces_source_trace ON traces (source_trace_id);

CREATE TABLE IF NOT EXISTS spans (
    span_id           TEXT PRIMARY KEY,
    trace_id          TEXT NOT NULL,
    parent_span_id    TEXT,
    name              TEXT NOT NULL,
    kind              TEXT NOT NULL,
    status            TEXT NOT NULL,
    start_time        REAL NOT NULL,
    end_time          REAL,
    duration_ms       REAL,
    input             TEXT,
    output            TEXT,
    error             TEXT,
    error_type        TEXT,
    attributes        TEXT NOT NULL DEFAULT '{}',
    model             TEXT,
    provider          TEXT,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    cost              REAL NOT NULL DEFAULT 0,
    finish_reason     TEXT,
    tool_name         TEXT,
    tool_args         TEXT,
    seq               INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (trace_id) REFERENCES traces (trace_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans (trace_id, seq);
CREATE INDEX IF NOT EXISTS idx_spans_kind ON spans (kind);
CREATE INDEX IF NOT EXISTS idx_spans_model ON spans (model);
CREATE INDEX IF NOT EXISTS idx_spans_tool ON spans (tool_name);

CREATE TABLE IF NOT EXISTS span_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id    TEXT NOT NULL,
    span_id     TEXT NOT NULL,
    name        TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    attributes  TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (span_id) REFERENCES spans (span_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_span ON span_events (span_id, timestamp);

-- 录制带：一次外部交互（LLM 调用或工具调用）的请求指纹与响应
CREATE TABLE IF NOT EXISTS cassettes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id      TEXT NOT NULL,
    kind          TEXT NOT NULL,           -- llm | tool
    seq           INTEGER NOT NULL,
    request_hash  TEXT NOT NULL,
    request_json  TEXT NOT NULL,
    response_json TEXT NOT NULL,
    error         TEXT,
    created_at    REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cassettes_lookup
    ON cassettes (trace_id, kind, request_hash);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id        TEXT PRIMARY KEY,
    dataset_name  TEXT NOT NULL,
    dataset_path  TEXT,
    project       TEXT NOT NULL DEFAULT 'default',
    provider      TEXT NOT NULL,
    model         TEXT,
    status        TEXT NOT NULL DEFAULT 'running',
    total_cases   INTEGER NOT NULL DEFAULT 0,
    passed_cases  INTEGER NOT NULL DEFAULT 0,
    failed_cases  INTEGER NOT NULL DEFAULT 0,
    total_cost    REAL NOT NULL DEFAULT 0,
    total_tokens  INTEGER NOT NULL DEFAULT 0,
    avg_latency_ms REAL NOT NULL DEFAULT 0,
    p95_latency_ms REAL NOT NULL DEFAULT 0,
    started_at    REAL NOT NULL,
    finished_at   REAL,
    config_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_started ON eval_runs (started_at DESC);

CREATE TABLE IF NOT EXISTS eval_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL,
    case_id       TEXT NOT NULL,
    trace_id      TEXT,
    passed        INTEGER NOT NULL,
    answer        TEXT,
    error         TEXT,
    latency_ms    REAL NOT NULL DEFAULT 0,
    cost          REAL NOT NULL DEFAULT 0,
    tokens        INTEGER NOT NULL DEFAULT 0,
    tool_sequence TEXT NOT NULL DEFAULT '[]',
    assertions    TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (run_id) REFERENCES eval_runs (run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results (run_id);
