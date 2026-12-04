"""工具注册表与内置工具。

工具统一实现 :class:`ToolRunner` 协议（``call(name, args)``），
这样录制/重放包装器可以无侵入地替换真实执行。
"""

from __future__ import annotations

import ast
import json
import math
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class ToolError(RuntimeError):
    """工具执行失败（参数错误、业务错误等）。"""


class ToolRunner(Protocol):
    def call(self, name: str, args: dict[str, Any]) -> Any: ...

    def list_schemas(self) -> list[dict[str, Any]]: ...


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    tags: list[str] = field(default_factory=list)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表：负责 schema 导出与调用分发。"""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def list_schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema() for name in sorted(self._tools)]

    def call(self, name: str, args: dict[str, Any]) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"未注册的工具: {name}")
        try:
            return tool.fn(**(args or {}))
        except ToolError:
            raise
        except TypeError as exc:
            raise ToolError(f"参数错误: {exc}") from exc
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc


# ---------------------------------------------------------------- 内置工具
_ALLOWED_OPS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_ALLOWED_UNARY: dict[type[ast.AST], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": math.pow,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _ALLOWED_FUNCS.get(node.func.id)
        if fn is None:
            raise ToolError(f"不支持的函数: {node.func.id}")
        return float(fn(*[_eval_node(a) for a in node.args]))
    raise ToolError("表达式包含不允许的语法")


def calculator(expression: str) -> dict[str, Any]:
    """安全四则运算（AST 白名单求值，不执行任意代码）。"""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression 不能为空")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"表达式语法错误: {exc.msg}") from exc
    value = _eval_node(tree)
    return {"expression": expression, "result": round(value, 10)}


KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "doc_id": "DOC-001",
        "title": "差旅报销标准",
        "content": "一线城市住宿标准每晚不超过 600 元，其他城市不超过 400 元；"
        "市内交通凭票报销，每日不超过 80 元；出差需提前在 OA 提交申请。",
        "tags": "差旅 报销 住宿 交通 标准",
    },
    {
        "doc_id": "DOC-002",
        "title": "费用报销流程",
        "content": "报销需在费用发生后 30 天内提交，附发票与审批单；"
        "单笔超过 5000 元需部门负责人二级审批；财务每周五集中打款。",
        "tags": "报销 流程 发票 审批 财务",
    },
    {
        "doc_id": "DOC-003",
        "title": "工业物料型号核验规范",
        "content": "型号核验需同时满足三项：厂商官网型号页可查、标准号与规格一致、"
        "供应商提供的规格书参数与标准一致。任一不满足则标记为待复核。",
        "tags": "型号 核验 标准 规格 供应商 物料",
    },
    {
        "doc_id": "DOC-004",
        "title": "Agent 平台上线检查清单",
        "content": "上线前需完成：评测集回归通过率不低于 95%、单次任务成本低于预算阈值、"
        "沙箱隔离策略生效、关键链路 trace 可追溯、失败告警已配置。",
        "tags": "agent 上线 检查 评测 成本 沙箱 trace",
    },
    {
        "doc_id": "DOC-005",
        "title": "产品 A100 技术规格",
        "content": "A100 工作电压 24V，额定功率 120W，工作温度 -20℃ 至 60℃，"
        "防护等级 IP65，通信接口 RS485。",
        "tags": "A100 型号 规格 电压 功率 温度 防护",
    },
]


def _score(query: str, doc: dict[str, str]) -> float:
    terms = {t for t in _tokenize(query) if t}
    haystack = _tokenize(doc["title"] + " " + doc["tags"] + " " + doc["content"])
    if not terms:
        return 0.0
    hit = sum(1 for term in terms if any(term in token for token in haystack))
    return round(hit / len(terms), 4)


def _tokenize(text: str) -> list[str]:
    """极简中文切词：按标点切分 + 二元切分，保证离线可用且结果稳定。"""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    tokens: list[str] = []
    for chunk in cleaned.split():
        tokens.append(chunk)
        if len(chunk) >= 2:
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


def kb_search(query: str, top_k: int = 3) -> dict[str, Any]:
    """本地知识库检索（关键词打分，离线可用）。"""
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query 不能为空")
    top_k = max(1, min(int(top_k or 3), 10))
    scored = []
    for doc in KNOWLEDGE_BASE:
        score = _score(query, doc)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: (-item[0], item[1]["doc_id"]))
    results = [
        {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "snippet": doc["content"][:120],
            "score": score,
        }
        for score, doc in scored[:top_k]
    ]
    return {"query": query, "results": results, "total": len(results)}


def get_doc(doc_id: str) -> dict[str, Any]:
    """按文档 ID 读取全文。"""
    for doc in KNOWLEDGE_BASE:
        if doc["doc_id"].upper() == str(doc_id).upper():
            return {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "content": doc["content"],
                "tags": doc["tags"],
            }
    raise ToolError(f"文档不存在: {doc_id}")


UNIT_ALIASES: dict[str, str] = {
    "kg": "kg",
    "公斤": "kg",
    "千克": "kg",
    "g": "g",
    "克": "g",
    "lb": "lb",
    "磅": "lb",
    "m": "m",
    "米": "m",
    "cm": "cm",
    "厘米": "cm",
    "km": "km",
    "公里": "km",
    "ft": "ft",
    "英尺": "ft",
    "c": "c",
    "℃": "c",
    "摄氏度": "c",
    "f": "f",
    "华氏度": "f",
}
# 统一换算到基准单位
_TO_BASE: dict[str, tuple[str, float]] = {
    "kg": ("mass", 1.0),
    "g": ("mass", 0.001),
    "lb": ("mass", 0.45359237),
    "m": ("length", 1.0),
    "cm": ("length", 0.01),
    "km": ("length", 1000.0),
    "ft": ("length", 0.3048),
}


def unit_convert(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """单位换算（质量/长度/温度）。"""
    src = UNIT_ALIASES.get(str(from_unit).lower())
    dst = UNIT_ALIASES.get(str(to_unit).lower())
    if src is None or dst is None:
        raise ToolError(f"不支持的单位: {from_unit} -> {to_unit}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"value 必须是数字: {value}") from exc

    if src in {"c", "f"} or dst in {"c", "f"}:
        if src == dst:
            result = numeric
        elif src == "c" and dst == "f":
            result = numeric * 9 / 5 + 32
        elif src == "f" and dst == "c":
            result = (numeric - 32) * 5 / 9
        else:
            raise ToolError("温度只能与温度单位换算")
    else:
        src_dim, src_factor = _TO_BASE[src]
        dst_dim, dst_factor = _TO_BASE[dst]
        if src_dim != dst_dim:
            raise ToolError(f"量纲不一致: {from_unit} -> {to_unit}")
        result = numeric * src_factor / dst_factor

    return {
        "value": numeric,
        "from_unit": src,
        "to_unit": dst,
        "result": round(result, 6),
    }


def default_tools() -> ToolRegistry:
    """内置工具集（离线可用，无副作用）。"""
    return ToolRegistry(
        [
            Tool(
                name="calculator",
                description="计算数学表达式，支持 + - * / % ** 与 sqrt/abs/round/min/max",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "数学表达式"}
                    },
                    "required": ["expression"],
                },
                fn=calculator,
                tags=["math"],
            ),
            Tool(
                name="kb_search",
                description="检索企业知识库，返回相关文档片段",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索关键词"},
                        "top_k": {"type": "integer", "description": "返回条数，默认 3"},
                    },
                    "required": ["query"],
                },
                fn=kb_search,
                tags=["retrieval"],
            ),
            Tool(
                name="get_doc",
                description="按文档 ID 读取知识库文档全文",
                parameters={
                    "type": "object",
                    "properties": {"doc_id": {"type": "string", "description": "如 DOC-001"}},
                    "required": ["doc_id"],
                },
                fn=get_doc,
                tags=["retrieval"],
            ),
            Tool(
                name="unit_convert",
                description="单位换算：质量(kg/g/lb)、长度(m/cm/km/ft)、温度(℃/℉)",
                parameters={
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "from_unit": {"type": "string"},
                        "to_unit": {"type": "string"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
                fn=unit_convert,
                tags=["math"],
            ),
        ]
    )


def to_json_text(result: Any) -> str:
    """工具结果序列化为写入 tool message 的文本。

    使用 canonical JSON（键排序），保证重放时由录制带还原出的文本与原始一致。
    """
    if isinstance(result, str):
        return result
    from agenttrace.jsonutil import canonical_json

    return canonical_json(result)
