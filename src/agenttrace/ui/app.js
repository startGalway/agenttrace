/* AgentTrace 看板前端（无构建链，原生 JS） */
const API = "/api/v1";

const state = {
  project: localStorage.getItem("agenttrace_project") || "",
  key: localStorage.getItem("agenttrace_key") || "",
  projects: [],
  traceFilters: { q: "", status: "", source: "", limit: 25, offset: 0 },
  selectedSpanId: null,
  replayResult: null,
  evalPollTimer: null,
};

/* ---------------------------------------------------------------- 基础工具 */
function esc(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "-";
  if (ms < 1) return ms.toFixed(3) + " ms";
  if (ms < 1000) return ms.toFixed(1) + " ms";
  return (ms / 1000).toFixed(2) + " s";
}

function fmtCost(cost) {
  const value = Number(cost || 0);
  if (value === 0) return "$0";
  if (value < 0.01) return "$" + value.toFixed(6);
  return "$" + value.toFixed(4);
}

function fmtInt(n) {
  return Number(n || 0).toLocaleString();
}

function fmtTime(ms) {
  if (!ms) return "-";
  const d = new Date(ms);
  const pad = (x) => String(x).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(
    d.getMinutes()
  )}:${pad(d.getSeconds())}`;
}

function toast(message, isError = false) {
  const node = document.getElementById("toast");
  node.textContent = message;
  node.className = "toast" + (isError ? " error" : "");
  node.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => (node.hidden = true), 4200);
}

async function api(path, options = {}) {
  const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
  if (state.key) headers["X-API-Key"] = state.key;
  const resp = await fetch(API + path, Object.assign({}, options, { headers }));
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch (_) {}
    throw new Error(`${resp.status} ${detail}`);
  }
  const contentType = resp.headers.get("content-type") || "";
  return contentType.includes("application/json") ? resp.json() : resp.text();
}

function qs(params) {
  const parts = Object.entries(params)
    .filter(([, v]) => v !== "" && v !== null && v !== undefined)
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`);
  return parts.length ? "?" + parts.join("&") : "";
}

function pretty(value) {
  if (value === null || value === undefined) return "null";
  try {
    return JSON.stringify(value, null, 2);
  } catch (_) {
    return String(value);
  }
}

function statusBadge(status) {
  const cls = status === "ok" || status === "completed" ? "ok" : status === "error" || status === "failed" ? "error" : "running";
  return `<span class="badge ${cls}">${esc(status)}</span>`;
}

function sourceBadge(source) {
  return `<span class="badge ${esc(source)}">${esc(source)}</span>`;
}

/* ---------------------------------------------------------------- 路由 */
function showView(name) {
  document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== "view-" + name));
  document.querySelectorAll(".tabs a").forEach((a) => {
    const tab = a.dataset.tab;
    const active =
      tab === name || (tab === "traces" && name === "trace") || (tab === "evals" && name === "eval");
    a.classList.toggle("active", active);
  });
}

async function route() {
  const hash = location.hash.replace(/^#\/?/, "") || "overview";
  const [head, arg] = hash.split("/");
  try {
    if (head === "overview") {
      showView("overview");
      await renderOverview();
    } else if (head === "traces") {
      showView("traces");
      await renderTraces();
    } else if (head === "trace") {
      showView("trace");
      await renderTrace(arg);
    } else if (head === "evals") {
      showView("evals");
      await renderEvals();
    } else if (head === "eval") {
      showView("eval");
      await renderEval(arg);
    } else if (head === "playground") {
      showView("playground");
      renderPlayground();
    } else {
      location.hash = "#/overview";
    }
  } catch (err) {
    toast(err.message, true);
  }
}

/* ---------------------------------------------------------------- 顶部项目 */
async function loadProjects() {
  try {
    const data = await api("/projects");
    state.projects = data.items || [];
  } catch (_) {
    state.projects = [];
  }
  const select = document.getElementById("project-select");
  const options = ['<option value="">全部项目</option>']
    .concat(state.projects.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`))
    .join("");
  select.innerHTML = options;
  select.value = state.project;
}

function bindTopbar() {
  document.getElementById("project-select").addEventListener("change", (e) => {
    state.project = e.target.value;
    localStorage.setItem("agenttrace_project", state.project);
    route();
  });
  document.getElementById("key-btn").addEventListener("click", () => {
    const value = prompt("API Key（留空表示无需鉴权）", state.key);
    if (value === null) return;
    state.key = value.trim();
    localStorage.setItem("agenttrace_key", state.key);
    toast(state.key ? "已保存 API Key" : "已清除 API Key");
    route();
  });
}

/* ---------------------------------------------------------------- 概览 */
async function renderOverview() {
  const view = document.getElementById("view-overview");
  view.innerHTML = `<div class="empty">加载中…</div>`;
  const stats = await api("/stats" + qs({ project: state.project }));
  const recent = await api("/traces" + qs({ project: state.project, limit: 8 }));

  const byDay = stats.by_day || [];
  const maxTraces = Math.max(1, ...byDay.map((d) => d.traces));
  const bars = byDay
    .slice(-14)
    .map((d) => {
      const h = Math.max(2, Math.round((d.traces / maxTraces) * 110));
      return `<div class="bar-col" title="${esc(d.day)} · ${d.traces} traces · ${fmtCost(d.cost)}">
        <div class="bar-value">${d.traces}</div>
        <div class="bar" style="height:${h}px"></div>
        <div class="bar-label">${esc(d.day.slice(5))}</div>
      </div>`;
    })
    .join("");

  const modelRows = (stats.by_model || [])
    .map(
      (m) => `<tr>
        <td class="mono">${esc(m.model)}</td>
        <td class="num">${fmtInt(m.calls)}</td>
        <td class="num">${fmtInt(m.tokens)}</td>
        <td class="num">${fmtCost(m.cost)}</td>
        <td class="num">${fmtMs(m.avg_latency_ms)}</td>
      </tr>`
    )
    .join("");

  const toolRows = (stats.by_tool || [])
    .map(
      (t) => `<tr>
        <td class="mono">${esc(t.tool)}</td>
        <td class="num">${fmtInt(t.calls)}</td>
        <td class="num">${fmtInt(t.errors)}</td>
        <td class="num">${fmtMs(t.avg_latency_ms)}</td>
      </tr>`
    )
    .join("");

  const recentRows = (recent.items || [])
    .map(
      (t) => `<tr class="row-link" data-trace="${esc(t.trace_id)}">
        <td>${fmtTime(t.start_time)}</td>
        <td>${esc(t.name)}</td>
        <td>${statusBadge(t.status)}</td>
        <td>${sourceBadge(t.source)}</td>
        <td class="num">${fmtMs(t.duration_ms)}</td>
        <td class="num">${fmtInt(t.total_tokens)}</td>
        <td class="num">${fmtCost(t.total_cost)}</td>
      </tr>`
    )
    .join("");

  view.innerHTML = `
    <h2>概览</h2>
    <div class="cards">
      <div class="card"><div class="label">Trace 总数</div><div class="value">${fmtInt(stats.traces)}</div><div class="hint">错误 ${fmtInt(stats.errors)}</div></div>
      <div class="card"><div class="label">错误率</div><div class="value">${(stats.error_rate * 100).toFixed(1)}%</div><div class="hint">含工具异常</div></div>
      <div class="card"><div class="label">P95 延迟</div><div class="value">${fmtMs(stats.p95_latency_ms)}</div><div class="hint">平均 ${fmtMs(stats.avg_latency_ms)}</div></div>
      <div class="card"><div class="label">总成本</div><div class="value">${fmtCost(stats.total_cost)}</div><div class="hint">按模型单价估算</div></div>
      <div class="card"><div class="label">总 Token</div><div class="value">${fmtInt(stats.total_tokens)}</div><div class="hint">prompt + completion</div></div>
    </div>

    <div class="grid-3">
      <div class="panel">
        <h3>每日 Trace 量</h3>
        ${bars ? `<div class="bar-chart">${bars}</div>` : '<div class="empty">暂无数据</div>'}
      </div>
      <div class="panel">
        <h3>工具调用</h3>
        ${toolRows ? `<table><thead><tr><th>工具</th><th class="num">调用</th><th class="num">错误</th><th class="num">平均耗时</th></tr></thead><tbody>${toolRows}</tbody></table>` : '<div class="empty">暂无数据</div>'}
      </div>
    </div>

    <div class="panel">
      <h3>模型用量</h3>
      ${modelRows ? `<table><thead><tr><th>模型</th><th class="num">调用</th><th class="num">Token</th><th class="num">成本</th><th class="num">平均耗时</th></tr></thead><tbody>${modelRows}</tbody></table>` : '<div class="empty">暂无数据</div>'}
    </div>

    <div class="panel">
      <h3>最近 Trace</h3>
      ${recentRows ? `<table><thead><tr><th>时间</th><th>名称</th><th>状态</th><th>来源</th><th class="num">耗时</th><th class="num">Token</th><th class="num">成本</th></tr></thead><tbody>${recentRows}</tbody></table>` : '<div class="empty">暂无数据，可到 Playground 跑一次或执行 <span class="mono">agenttrace demo</span></div>'}
    </div>
  `;

  view.querySelectorAll("[data-trace]").forEach((row) =>
    row.addEventListener("click", () => (location.hash = "#/trace/" + row.dataset.trace))
  );
}

/* ---------------------------------------------------------------- Trace 列表 */
async function renderTraces() {
  const view = document.getElementById("view-traces");
  const f = state.traceFilters;
  const data = await api("/traces" + qs({ project: state.project, ...f }));

  const rows = (data.items || [])
    .map(
      (t) => `<tr class="row-link" data-trace="${esc(t.trace_id)}">
        <td>${fmtTime(t.start_time)}</td>
        <td>${esc(t.name)}</td>
        <td class="truncate" title="${esc(pretty(t.input))}">${esc((t.input && t.input.task) || "")}</td>
        <td>${statusBadge(t.status)}</td>
        <td>${sourceBadge(t.source)}</td>
        <td class="num">${fmtMs(t.duration_ms)}</td>
        <td class="num">${fmtInt(t.span_count)}</td>
        <td class="num">${fmtInt(t.total_tokens)}</td>
        <td class="num">${fmtCost(t.total_cost)}</td>
        <td class="mono">${esc(t.trace_id.slice(0, 10))}</td>
      </tr>`
    )
    .join("");

  const page = Math.floor(f.offset / f.limit) + 1;
  const pages = Math.max(1, Math.ceil((data.total || 0) / f.limit));

  view.innerHTML = `
    <h2>Traces <span class="section-sub">共 ${fmtInt(data.total)} 条</span></h2>
    <div class="filters">
      <input id="f-q" placeholder="搜索名称 / task / trace_id" value="${esc(f.q)}" />
      <select id="f-status">
        <option value="">全部状态</option>
        <option value="ok" ${f.status === "ok" ? "selected" : ""}>ok</option>
        <option value="error" ${f.status === "error" ? "selected" : ""}>error</option>
        <option value="running" ${f.status === "running" ? "selected" : ""}>running</option>
      </select>
      <select id="f-source">
        <option value="">全部来源</option>
        <option value="live" ${f.source === "live" ? "selected" : ""}>live</option>
        <option value="replay" ${f.source === "replay" ? "selected" : ""}>replay</option>
        <option value="eval" ${f.source === "eval" ? "selected" : ""}>eval</option>
      </select>
      <button id="f-apply" class="primary">筛选</button>
      <button id="f-reset" class="ghost">重置</button>
      <div class="spacer"></div>
      <button id="f-prev" class="ghost" ${f.offset <= 0 ? "disabled" : ""}>上一页</button>
      <span class="section-sub" style="margin:0">${page} / ${pages}</span>
      <button id="f-next" class="ghost" ${f.offset + f.limit >= data.total ? "disabled" : ""}>下一页</button>
    </div>
    <div class="panel">
      ${
        rows
          ? `<table><thead><tr>
              <th>时间</th><th>名称</th><th>任务</th><th>状态</th><th>来源</th>
              <th class="num">耗时</th><th class="num">Span</th><th class="num">Token</th><th class="num">成本</th><th>ID</th>
            </tr></thead><tbody>${rows}</tbody></table>`
          : '<div class="empty">没有匹配的 trace</div>'
      }
    </div>
  `;

  const apply = () => {
    f.q = document.getElementById("f-q").value.trim();
    f.status = document.getElementById("f-status").value;
    f.source = document.getElementById("f-source").value;
    f.offset = 0;
    renderTraces();
  };
  document.getElementById("f-apply").addEventListener("click", apply);
  document.getElementById("f-q").addEventListener("keydown", (e) => e.key === "Enter" && apply());
  document.getElementById("f-reset").addEventListener("click", () => {
    state.traceFilters = { q: "", status: "", source: "", limit: 25, offset: 0 };
    renderTraces();
  });
  document.getElementById("f-prev").addEventListener("click", () => {
    f.offset = Math.max(0, f.offset - f.limit);
    renderTraces();
  });
  document.getElementById("f-next").addEventListener("click", () => {
    f.offset += f.limit;
    renderTraces();
  });
  view.querySelectorAll("[data-trace]").forEach((row) =>
    row.addEventListener("click", () => (location.hash = "#/trace/" + row.dataset.trace))
  );
}

/* ---------------------------------------------------------------- Trace 详情 */
function buildTree(spans) {
  const byId = new Map(spans.map((s) => [s.span_id, s]));
  const children = new Map();
  const roots = [];
  spans.forEach((s) => {
    const parent = s.parent_span_id && byId.has(s.parent_span_id) ? s.parent_span_id : null;
    if (!parent) roots.push(s);
    else {
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(s);
    }
  });
  const ordered = [];
  const walk = (span, depth) => {
    ordered.push({ span, depth });
    (children.get(span.span_id) || []).forEach((child) => walk(child, depth + 1));
  };
  roots.forEach((root) => walk(root, 0));
  return ordered;
}

async function renderTrace(traceId) {
  const view = document.getElementById("view-trace");
  state.replayResult = null;
  state.selectedSpanId = null;
  view.innerHTML = `<div class="empty">加载中…</div>`;

  let detail;
  try {
    detail = await api("/traces/" + traceId);
  } catch (err) {
    view.innerHTML = `<div class="empty">加载失败：${esc(err.message)}</div>`;
    return;
  }
  const trace = detail.trace;
  const spans = detail.spans || [];
  const ordered = buildTree(spans);
  const start = trace.start_time;
  const end = Math.max(
    trace.end_time || start,
    ...spans.map((s) => s.end_time || s.start_time)
  );
  const total = Math.max(1, end - start);

  const rows = ordered
    .map(({ span, depth }) => {
      const offset = Math.max(0, ((span.start_time - start) / total) * 100);
      const width = Math.max(0.5, ((span.duration_ms || 0) / total) * 100);
      const isErr = span.status === "error";
      return `<div class="wf-row" data-span="${esc(span.span_id)}">
        <div class="wf-name" style="padding-left:${depth * 14}px" title="${esc(span.name)}">
          <span class="kind ${esc(span.kind)}"></span>${esc(span.name)}
        </div>
        <div class="wf-track">
          <div class="wf-bar ${esc(span.kind)} ${isErr ? "error" : ""}"
               style="left:${offset.toFixed(2)}%;width:${Math.min(100 - offset, width).toFixed(2)}%"></div>
        </div>
        <div class="num">${fmtMs(span.duration_ms)}</div>
        <div class="num">${span.total_tokens ? fmtInt(span.total_tokens) : "-"}</div>
        <div class="num">${span.cost ? fmtCost(span.cost) : "-"}</div>
      </div>`;
    })
    .join("");

  const tags = Object.entries(trace.tags || {})
    .map(([k, v]) => `<span class="badge">${esc(k)}=${esc(typeof v === "string" ? v : JSON.stringify(v))}</span>`)
    .join("");

  view.innerHTML = `
    <div class="form-row">
      <a href="#/traces">← 返回列表</a>
      <div class="spacer"></div>
      <button id="btn-replay" class="primary">确定性重放</button>
      <button id="btn-replay-loose" class="ghost" title="未命中时回落到 deterministic provider">宽松重放</button>
      <button id="btn-delete" class="ghost">删除</button>
    </div>
    <h2>${esc(trace.name)} ${statusBadge(trace.status)} ${sourceBadge(trace.source)}</h2>
    <div class="panel">
      <dl class="kv">
        <dt>Trace ID</dt><dd class="mono">${esc(trace.trace_id)}</dd>
        <dt>项目</dt><dd>${esc(trace.project)}</dd>
        <dt>开始时间</dt><dd>${fmtTime(trace.start_time)}</dd>
        <dt>总耗时</dt><dd>${fmtMs(trace.duration_ms)}</dd>
        <dt>Token</dt><dd>${fmtInt(trace.total_tokens)}（prompt ${fmtInt(trace.prompt_tokens)} / completion ${fmtInt(trace.completion_tokens)}）</dd>
        <dt>成本</dt><dd>${fmtCost(trace.total_cost)}</dd>
        <dt>Span / 错误</dt><dd>${fmtInt(trace.span_count)} / ${fmtInt(trace.error_count)}</dd>
        <dt>录制带</dt><dd>${fmtInt(detail.cassette_count)} 条 ${detail.cassette_kinds ? `(${esc(JSON.stringify(detail.cassette_kinds))})` : ""}</dd>
        ${
          trace.source_trace_id
            ? `<dt>重放自</dt><dd><a href="#/trace/${esc(trace.source_trace_id)}" class="mono">${esc(trace.source_trace_id)}</a></dd>`
            : ""
        }
        ${trace.error ? `<dt>错误</dt><dd style="color:var(--err)">${esc(trace.error)}</dd>` : ""}
      </dl>
      ${tags ? `<div class="pill-row" style="margin-top:10px">${tags}</div>` : ""}
    </div>

    <div id="replay-panel"></div>

    <div class="grid-3">
      <div class="panel">
        <h3>Span 瀑布图</h3>
        <div class="wf-head wf-row" style="cursor:default">
          <div>Span</div><div>时间轴</div><div class="num">耗时</div><div class="num">Token</div><div class="num">成本</div>
        </div>
        <div class="waterfall">${rows || '<div class="empty">无 span</div>'}</div>
      </div>
      <div class="panel" id="span-detail">
        <h3>Span 详情</h3>
        <div class="empty">点击左侧任意 span 查看输入输出与属性</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel"><h3>Trace 输入</h3><pre class="json">${esc(pretty(trace.input))}</pre></div>
      <div class="panel"><h3>Trace 输出</h3><pre class="json">${esc(pretty(trace.output))}</pre></div>
    </div>
  `;

  const spanMap = new Map(spans.map((s) => [s.span_id, s]));
  view.querySelectorAll("[data-span]").forEach((row) =>
    row.addEventListener("click", () => {
      state.selectedSpanId = row.dataset.span;
      view.querySelectorAll(".wf-row").forEach((r) => r.classList.remove("selected"));
      row.classList.add("selected");
      renderSpanDetail(spanMap.get(row.dataset.span));
    })
  );

  document.getElementById("btn-replay").addEventListener("click", () => doReplay(traceId, true));
  document
    .getElementById("btn-replay-loose")
    .addEventListener("click", () => doReplay(traceId, false));
  document.getElementById("btn-delete").addEventListener("click", async () => {
    if (!confirm("确认删除该 trace？")) return;
    try {
      await api("/traces/" + traceId, { method: "DELETE" });
      toast("已删除");
      location.hash = "#/traces";
    } catch (err) {
      toast(err.message, true);
    }
  });
}

function renderSpanDetail(span) {
  const panel = document.getElementById("span-detail");
  if (!span) return;
  const events = (span.events || [])
    .map(
      (e) =>
        `<div class="assertion"><span class="mono">${esc(e.name)}</span> <span class="section-sub" style="margin:0">${fmtTime(
          e.timestamp
        )}</span><pre class="json" style="margin-top:6px">${esc(pretty(e.attributes))}</pre></div>`
    )
    .join("");

  panel.innerHTML = `
    <h3>${esc(span.name)} ${statusBadge(span.status)}</h3>
    <dl class="kv">
      <dt>Span ID</dt><dd class="mono">${esc(span.span_id)}</dd>
      <dt>类型</dt><dd><span class="kind ${esc(span.kind)}"></span>${esc(span.kind)}</dd>
      <dt>父 Span</dt><dd class="mono">${esc(span.parent_span_id || "-")}</dd>
      <dt>耗时</dt><dd>${fmtMs(span.duration_ms)}</dd>
      ${span.model ? `<dt>模型</dt><dd class="mono">${esc(span.model)}</dd>` : ""}
      ${span.provider ? `<dt>Provider</dt><dd>${esc(span.provider)}</dd>` : ""}
      ${span.total_tokens ? `<dt>Token</dt><dd>${fmtInt(span.total_tokens)}（${fmtInt(span.prompt_tokens)} / ${fmtInt(span.completion_tokens)}）</dd>` : ""}
      ${span.cost ? `<dt>成本</dt><dd>${fmtCost(span.cost)}</dd>` : ""}
      ${span.finish_reason ? `<dt>finish_reason</dt><dd>${esc(span.finish_reason)}</dd>` : ""}
      ${span.tool_name ? `<dt>工具</dt><dd class="mono">${esc(span.tool_name)}</dd>` : ""}
      ${span.error ? `<dt>错误</dt><dd style="color:var(--err)">${esc(span.error)}</dd>` : ""}
    </dl>
    <h3 style="margin-top:12px">属性</h3>
    <pre class="json">${esc(pretty(span.attributes))}</pre>
    <h3 style="margin-top:12px">输入</h3>
    <pre class="json">${esc(pretty(span.input))}</pre>
    <h3 style="margin-top:12px">输出</h3>
    <pre class="json">${esc(pretty(span.output))}</pre>
    ${events ? `<h3 style="margin-top:12px">事件</h3>${events}` : ""}
  `;
}

async function doReplay(traceId, strict) {
  const panel = document.getElementById("replay-panel");
  panel.innerHTML = `<div class="panel"><div class="empty">重放中…</div></div>`;
  try {
    const result = await api("/traces/" + traceId + "/replay", {
      method: "POST",
      body: JSON.stringify({
        strict,
        fallback_provider: strict ? null : "deterministic",
      }),
    });
    state.replayResult = result;
    const diff = result.diff;
    const diffRows = (diff.differences || [])
      .map(
        (d) => `<tr>
          <td class="mono">${esc(d.field)}</td>
          <td><pre class="json" style="max-height:140px">${esc(pretty(d.source))}</pre></td>
          <td><pre class="json" style="max-height:140px">${esc(pretty(d.replay))}</pre></td>
        </tr>`
      )
      .join("");
    panel.innerHTML = `
      <div class="panel">
        <h3>重放结果 <a class="mono" href="#/trace/${esc(result.replay_trace_id)}">${esc(
      result.replay_trace_id
    )}</a></h3>
        <div class="diff-box">
          <div class="${diff.identical ? "diff-identical" : "diff-changed"}">
            ${diff.identical ? "✓ 行为完全一致（答案、工具序列、状态均相同）" : "⚠ 行为存在差异"}
          </div>
          <dl class="kv" style="margin-top:8px">
            <dt>LLM 命中/未命中</dt><dd>${result.provider.hits} / ${result.provider.misses}</dd>
            <dt>工具命中/未命中</dt><dd>${result.tools.hits} / ${result.tools.misses}</dd>
            <dt>Token 差异</dt><dd>${diff.metrics.tokens_delta}</dd>
            <dt>成本差异</dt><dd>${fmtCost(diff.metrics.cost_delta)}</dd>
            <dt>耗时差异</dt><dd>${fmtMs(diff.metrics.duration_delta_ms)}</dd>
          </dl>
        </div>
        ${
          diffRows
            ? `<table style="margin-top:10px"><thead><tr><th>字段</th><th>原 Trace</th><th>重放 Trace</th></tr></thead><tbody>${diffRows}</tbody></table>`
            : ""
        }
      </div>`;
    toast(diff.identical ? "重放完成：行为一致" : "重放完成：存在差异");
  } catch (err) {
    panel.innerHTML = `<div class="panel"><div class="empty">重放失败：${esc(err.message)}</div></div>`;
    toast(err.message, true);
  }
}

/* ---------------------------------------------------------------- 评测 */
async function renderEvals() {
  const view = document.getElementById("view-evals");
  const datasets = await api("/datasets");
  const runs = await api("/evals/runs" + qs({ limit: 30 }));

  const options = (datasets.items || [])
    .map((d) => `<option value="${esc(d.name)}">${esc(d.name)}</option>`)
    .join("");

  const rows = (runs.items || [])
    .map((r) => {
      const total = r.total_cases || 0;
      const rate = total ? ((r.passed_cases / total) * 100).toFixed(1) + "%" : "-";
      return `<tr class="row-link" data-run="${esc(r.run_id)}">
        <td>${fmtTime(r.started_at)}</td>
        <td>${esc(r.dataset_name)}</td>
        <td class="mono">${esc(r.provider)}</td>
        <td>${statusBadge(r.status)}</td>
        <td class="num">${esc(rate)}</td>
        <td class="num">${fmtInt(r.passed_cases)}/${fmtInt(total)}</td>
        <td class="num">${fmtCost(r.total_cost)}</td>
        <td class="num">${fmtMs(r.p95_latency_ms)}</td>
        <td class="mono">${esc(r.run_id.slice(0, 14))}</td>
      </tr>`;
    })
    .join("");

  view.innerHTML = `
    <h2>评测回归</h2>
    <div class="panel">
      <h3>发起评测</h3>
      <div class="form-row">
        <select id="ev-dataset">${options || '<option value="">未找到数据集</option>'}</select>
        <select id="ev-provider">
          <option value="deterministic">deterministic（离线 Mock）</option>
          <option value="scripted">scripted（用例脚本）</option>
          <option value="live">live（真实模型）</option>
        </select>
        <input id="ev-model" placeholder="模型（默认 deepseek-chat）" />
        <button id="ev-run" class="primary">运行评测</button>
      </div>
      <div class="section-sub">数据集目录：<span class="mono">${esc(datasets.directory || "-")}</span></div>
    </div>
    <div class="panel">
      <h3>评测记录</h3>
      ${
        rows
          ? `<table><thead><tr><th>时间</th><th>数据集</th><th>Provider</th><th>状态</th><th class="num">通过率</th><th class="num">通过/总数</th><th class="num">成本</th><th class="num">P95</th><th>Run</th></tr></thead><tbody>${rows}</tbody></table>`
          : '<div class="empty">还没有评测记录</div>'
      }
    </div>
  `;

  document.getElementById("ev-run").addEventListener("click", async () => {
    const dataset = document.getElementById("ev-dataset").value;
    if (!dataset) return toast("请先选择数据集", true);
    const provider = document.getElementById("ev-provider").value;
    const model = document.getElementById("ev-model").value.trim() || null;
    try {
      const res = await api("/evals/runs", {
        method: "POST",
        body: JSON.stringify({ dataset, provider, model }),
      });
      toast(`评测已启动：${res.run_id}`);
      location.hash = "#/eval/" + res.run_id;
    } catch (err) {
      toast(err.message, true);
    }
  });

  view.querySelectorAll("[data-run]").forEach((row) =>
    row.addEventListener("click", () => (location.hash = "#/eval/" + row.dataset.run))
  );
}

async function renderEval(runId) {
  const view = document.getElementById("view-eval");
  clearTimeout(state.evalPollTimer);

  let run;
  try {
    run = await api("/evals/runs/" + runId);
  } catch (err) {
    view.innerHTML = `<div class="empty">加载失败：${esc(err.message)}</div>`;
    return;
  }

  const total = run.total_cases || 0;
  const rate = total ? ((run.passed_cases / total) * 100).toFixed(1) + "%" : "-";

  const caseRows = (run.results || [])
    .map((c) => {
      const assertions = (c.assertions || [])
        .map(
          (a) => `<div class="assertion ${a.passed ? "pass" : "fail"}">
            <span class="mark">${a.passed ? "✓" : "✗"}</span>
            <span class="mono">${esc(a.name)}</span> — ${esc(a.message)}
          </div>`
        )
        .join("");
      return `<tr>
        <td><span class="badge ${c.passed ? "ok" : "error"}">${c.passed ? "PASS" : "FAIL"}</span></td>
        <td class="mono">${esc(c.case_id)}</td>
        <td class="truncate" title="${esc(c.answer || "")}">${esc(c.answer || c.error || "")}</td>
        <td class="mono">${esc((c.tool_sequence || []).join(" → ") || "-")}</td>
        <td class="num">${fmtCost(c.cost)}</td>
        <td class="num">${fmtMs(c.latency_ms)}</td>
        <td>${c.trace_id ? `<a class="mono" href="#/trace/${esc(c.trace_id)}">trace</a>` : "-"}</td>
      </tr>
      <tr><td colspan="7">${assertions}</td></tr>`;
    })
    .join("");

  view.innerHTML = `
    <div class="form-row">
      <a href="#/evals">← 返回评测列表</a>
      <div class="spacer"></div>
      <a class="mono" href="${API}/evals/runs/${esc(run.run_id)}/report" target="_blank">查看 Markdown 报告</a>
    </div>
    <h2>${esc(run.dataset_name)} ${statusBadge(run.status)}</h2>
    <div class="cards">
      <div class="card"><div class="label">通过率</div><div class="value">${esc(rate)}</div><div class="hint">${fmtInt(run.passed_cases)} / ${fmtInt(total)}</div></div>
      <div class="card"><div class="label">Provider</div><div class="value" style="font-size:16px">${esc(run.provider)}</div><div class="hint">${esc(run.model || "")}</div></div>
      <div class="card"><div class="label">总成本</div><div class="value">${fmtCost(run.total_cost)}</div><div class="hint">${fmtInt(run.total_tokens)} tokens</div></div>
      <div class="card"><div class="label">P95 延迟</div><div class="value">${fmtMs(run.p95_latency_ms)}</div><div class="hint">平均 ${fmtMs(run.avg_latency_ms)}</div></div>
    </div>
    <div class="panel">
      <h3>用例明细</h3>
      ${
        caseRows
          ? `<table><thead><tr><th>结果</th><th>用例</th><th>答案</th><th>工具序列</th><th class="num">成本</th><th class="num">延迟</th><th>Trace</th></tr></thead><tbody>${caseRows}</tbody></table>`
          : '<div class="empty">运行中…</div>'
      }
    </div>
  `;

  if (run.status === "running") {
    state.evalPollTimer = setTimeout(() => renderEval(runId), 1000);
  }
}

/* ---------------------------------------------------------------- Playground */
function renderPlayground() {
  const view = document.getElementById("view-playground");
  view.innerHTML = `
    <h2>Playground</h2>
    <div class="panel">
      <div class="section-sub">直接在线运行内置 Agent（会自动埋点并落库，可随后重放与评测）。</div>
      <textarea id="pg-task" placeholder="例如：差旅报销标准是多少？另外帮我算一下 1250*3+99">差旅报销标准是多少？另外帮我算一下 1250*3+99</textarea>
      <div class="form-row" style="margin-top:10px">
        <select id="pg-provider">
          <option value="deterministic">deterministic（离线 Mock）</option>
          <option value="live">live（真实模型，需配置 API Key）</option>
        </select>
        <input id="pg-model" placeholder="模型（默认 deepseek-chat）" />
        <label class="inline"><input type="checkbox" id="pg-record" checked /> 录制（可重放）</label>
        <button id="pg-run" class="primary">运行</button>
      </div>
    </div>
    <div id="pg-result"></div>
  `;

  document.getElementById("pg-run").addEventListener("click", async () => {
    const task = document.getElementById("pg-task").value.trim();
    if (!task) return toast("请输入任务", true);
    const button = document.getElementById("pg-run");
    button.disabled = true;
    const panel = document.getElementById("pg-result");
    panel.innerHTML = `<div class="panel"><div class="empty">运行中…</div></div>`;
    try {
      const result = await api("/agent/run", {
        method: "POST",
        body: JSON.stringify({
          task,
          provider: document.getElementById("pg-provider").value,
          model: document.getElementById("pg-model").value.trim() || null,
          record: document.getElementById("pg-record").checked,
          project: state.project || null,
        }),
      });
      panel.innerHTML = `
        <div class="panel">
          <h3>运行结果 <a class="mono" href="#/trace/${esc(result.trace_id)}">查看 trace</a></h3>
          <dl class="kv">
            <dt>答案</dt><dd>${esc(result.answer)}</dd>
            <dt>工具序列</dt><dd class="mono">${esc((result.tool_sequence || []).join(" → ") || "-")}</dd>
            <dt>步数 / 结束原因</dt><dd>${fmtInt(result.steps)} / ${esc(result.stopped_reason)}</dd>
            <dt>Token</dt><dd>${fmtInt(result.total_tokens)}</dd>
            <dt>成本</dt><dd>${fmtCost(result.cost)}</dd>
            <dt>耗时</dt><dd>${fmtMs(result.latency_ms)}</dd>
          </dl>
        </div>`;
    } catch (err) {
      panel.innerHTML = `<div class="panel"><div class="empty">运行失败：${esc(err.message)}</div></div>`;
      toast(err.message, true);
    } finally {
      button.disabled = false;
    }
  });
}

/* ---------------------------------------------------------------- 启动 */
window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", async () => {
  bindTopbar();
  await loadProjects();
  await route();
});
