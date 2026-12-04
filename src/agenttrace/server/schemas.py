"""HTTP 请求/响应模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class IngestItem(BaseModel):
    type: Literal["trace", "span"]
    data: dict[str, Any]


class IngestRequest(BaseModel):
    items: list[IngestItem] = Field(default_factory=list)


class ReplayRequest(BaseModel):
    strict: bool = True
    fallback_provider: Literal["deterministic", "scripted"] | None = None
    max_steps: int | None = None


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    provider: Literal["deterministic", "scripted", "live"] = "deterministic"
    model: str | None = None
    max_steps: int = Field(default=6, ge=1, le=20)
    record: bool = True
    project: str | None = None
    tags: dict[str, Any] = Field(default_factory=dict)


class EvalRunRequest(BaseModel):
    dataset: str = Field(description="数据集名称（不含扩展名）或 datasets 目录下的相对路径")
    provider: Literal["deterministic", "scripted", "live"] = "deterministic"
    model: str | None = None
    case_ids: list[str] | None = None
    project: str | None = None
    tags: dict[str, Any] = Field(default_factory=dict)


class TraceListResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
