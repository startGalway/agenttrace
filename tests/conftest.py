"""pytest 公共夹具。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:  # 允许未安装直接跑测试
    sys.path.insert(0, str(SRC))

from agenttrace.agent import Agent, default_tools  # noqa: E402
from agenttrace.providers import DeterministicProvider  # noqa: E402
from agenttrace.replay import RecordingProvider, RecordingToolRunner  # noqa: E402
from agenttrace.sdk import InMemoryExporter, StoreExporter, Tracer  # noqa: E402
from agenttrace.store import TraceStore  # noqa: E402


@pytest.fixture()
def store(tmp_path: Path) -> TraceStore:
    return TraceStore(tmp_path / "test.db")


@pytest.fixture()
def tracer(store: TraceStore) -> Tracer:
    return Tracer(project="test", exporter=StoreExporter(store), service="pytest")


@pytest.fixture()
def memory_tracer() -> Tracer:
    return Tracer(project="test", exporter=InMemoryExporter())


@pytest.fixture()
def recorded_agent(store: TraceStore, tracer: Tracer) -> Agent:
    """带录制带的离线 Agent。"""
    provider = RecordingProvider(DeterministicProvider(), store)
    tools = RecordingToolRunner(default_tools(), store)
    return Agent(tracer, provider, tools)
