"""CLI 冒烟：demo / eval / traces / trace / replay。"""

from __future__ import annotations

import json
from pathlib import Path

from agenttrace.cli import main


def test_demo_end_to_end(tmp_path: Path, capsys) -> None:
    db = str(tmp_path / "demo.db")
    code = main(["demo", "--db", db, "--project", "cli"])
    assert code == 0
    out = capsys.readouterr().out
    assert "确定性重放校验" in out
    assert "汇总" in out
    assert "✓ 一致" in out


def test_eval_cli_pass_and_report(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "ds.yaml"
    dataset.write_text(
        """
name: cli-ds
cases:
  - id: calc
    task: 帮我计算 1250*3+99
    expected:
      answer_contains: ["3849"]
""",
        encoding="utf-8",
    )
    db = str(tmp_path / "eval.db")
    report = tmp_path / "report.md"
    code = main(
        [
            "eval",
            "run",
            str(dataset),
            "--db",
            db,
            "--report",
            str(report),
            "--summary",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "通过率" in out
    assert report.exists()
    summary = json.loads(out.strip().splitlines()[-1])
    assert summary["pass_rate"] == 1.0


def test_eval_cli_fails_on_regression(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "bad.yaml"
    dataset.write_text(
        """
name: bad
cases:
  - id: cost
    task: 差旅报销标准是多少？
    expected:
      max_cost_usd: 0.0
""",
        encoding="utf-8",
    )
    code = main(["eval", "run", str(dataset), "--db", str(tmp_path / "bad.db")])
    assert code == 1
    assert "失败详情" in capsys.readouterr().out

    code_ok = main(
        ["eval", "run", str(dataset), "--db", str(tmp_path / "bad2.db"), "--no-fail"]
    )
    assert code_ok == 0


def test_traces_and_trace_and_replay(tmp_path: Path, capsys) -> None:
    db = str(tmp_path / "cli.db")
    main(["demo", "--db", db, "--project", "cli"])
    capsys.readouterr()

    assert main(["traces", "--db", db, "--project", "cli", "--limit", "5"]) == 0
    listing = capsys.readouterr().out
    assert "TRACE_ID" in listing

    from agenttrace.store import TraceStore

    store = TraceStore(db)
    traces, _ = store.list_traces(source="live", limit=1)
    trace_id = traces[0].trace_id

    assert main(["trace", trace_id, "--db", db]) == 0
    assert "spans:" in capsys.readouterr().out

    assert main(["replay", trace_id, "--db", db, "--project", "cli"]) == 0
    assert "行为一致   : 是" in capsys.readouterr().out

    assert main(["replay", "nonexistent", "--db", db]) == 1
