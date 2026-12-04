"""评测数据集定义与加载（YAML / JSON）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Expected(BaseModel):
    """断言集合。字段全部可选，只校验填写了的项。"""

    model_config = ConfigDict(extra="forbid")

    # 答案维度
    answer_contains: list[str] | None = None
    answer_not_contains: list[str] | None = None
    answer_regex: str | None = None
    exact_answer: str | None = None
    json_schema: dict[str, Any] | None = None

    # 行为维度
    tool_sequence: list[str] | None = None
    tool_sequence_mode: Literal["exact", "subsequence"] = "exact"
    tool_args_contain: dict[str, dict[str, Any]] | None = None
    must_call: list[str] | None = None
    must_not_call: list[str] | None = None
    min_tool_calls: int | None = None
    max_tool_calls: int | None = None

    # 预算维度
    max_cost_usd: float | None = None
    max_latency_ms: float | None = None
    max_tokens: int | None = None
    max_steps: int | None = None

    def merged(self, override: "Expected") -> "Expected":
        """用例级断言覆盖数据集级默认值（按字段覆盖）。"""
        base = self.model_dump(exclude_none=True)
        over = override.model_dump(exclude_none=True)
        base.update(over)
        return Expected(**base)


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    task: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    expected: Expected = Field(default_factory=Expected)
    max_steps: int | None = None
    # 仅在 provider=scripted 时使用：逐条返回的模型响应
    mock_script: list[dict[str, Any]] | None = None

    @field_validator("id")
    @classmethod
    def _id_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("case id 不能为空")
        return value.strip()


class EvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    defaults: Expected = Field(default_factory=Expected)
    cases: list[EvalCase]

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases: list[EvalCase]) -> list[EvalCase]:
        seen: set[str] = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"重复的 case id: {case.id}")
            seen.add(case.id)
        return cases

    def expected_for(self, case: EvalCase) -> Expected:
        return self.defaults.merged(case.expected)


class DatasetError(ValueError):
    """数据集格式错误。"""


def load_dataset(path: str | Path) -> EvalDataset:
    file_path = Path(path)
    if not file_path.exists():
        raise DatasetError(f"数据集不存在: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    try:
        if file_path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except Exception as exc:
        raise DatasetError(f"数据集解析失败: {exc}") from exc
    return parse_dataset(data)


def parse_dataset(data: Any) -> EvalDataset:
    if not isinstance(data, dict):
        raise DatasetError("数据集顶层必须是对象")
    try:
        return EvalDataset(**data)
    except Exception as exc:
        raise DatasetError(f"数据集校验失败: {exc}") from exc
