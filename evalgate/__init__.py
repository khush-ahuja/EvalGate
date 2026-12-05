"""EvalGate: statistically honest comparisons and regression gates for LLM systems."""

from .gate import GateConfig, GateResult, compare
from .results import Record, SystemResults, group, load_jsonl, write_jsonl
from .runner import run_suite
from .stats import detectable_diff, questions_needed

__all__ = [
    "GateConfig", "GateResult", "Record", "SystemResults", "compare", "detectable_diff", "group",
    "load_jsonl", "questions_needed", "run_suite", "write_jsonl",
]
__version__ = "0.1.0"
