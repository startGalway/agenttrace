"""评测框架：数据集 + 断言 + 执行器 + 报告。"""

from agenttrace.eval.assertions import (
    AssertionResult,
    EvalContext,
    evaluate,
    validate_json_schema,
)
from agenttrace.eval.dataset import (
    DatasetError,
    EvalCase,
    EvalDataset,
    Expected,
    load_dataset,
    parse_dataset,
)
from agenttrace.eval.report import summary_dict, to_json, to_markdown
from agenttrace.eval.runner import CaseResult, EvalRunner, EvalRunResult

__all__ = [
    "AssertionResult",
    "EvalContext",
    "evaluate",
    "validate_json_schema",
    "DatasetError",
    "EvalCase",
    "EvalDataset",
    "Expected",
    "load_dataset",
    "parse_dataset",
    "EvalRunner",
    "EvalRunResult",
    "CaseResult",
    "to_markdown",
    "to_json",
    "summary_dict",
]
