"""Run any system several times over a question set and record graded results.

    from evalgate.runner import run_suite

    records = run_suite(
        system="my-rag",
        answer=lambda q: my_rag.ask(q["question"]),           # your system
        grade=lambda q, answer: answer.strip() == q["gold"],  # your grader (exact match, LLM judge, ...)
        questions=[{"id": "q1", "question": "...", "gold": "...", "category": "answerable"}, ...],
        runs=5,
    )
    write_jsonl(records, "results/my-rag.jsonl")

Exceptions from the system or the grader are recorded as failures (with the error), so one flaky
call can't crash a long run or silently drop a question.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

from .results import Record


def run_suite(system: str, answer: Callable[[dict], object], grade: Callable[[dict, object], bool],
              questions: Iterable[dict], runs: int = 5, cost: Callable[[dict, object], float] | None = None,
              on_result: Callable[[Record], None] | None = None) -> list[Record]:
    questions = list(questions)
    ids = [str(q["id"]) for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("question ids must be unique")
    records = []
    for run in range(runs):
        for q in questions:
            start = time.perf_counter()
            extra = {}
            try:
                out = answer(q)
                ok = bool(grade(q, out))
            except Exception as e:  # noqa: BLE001 - a failed call is a failed answer, not a crashed eval
                out, ok = None, False
                extra["error"] = f"{type(e).__name__}: {e}"
            rec = Record(system=system, run=run, question_id=str(q["id"]), correct=ok,
                         category=q.get("category"), latency_s=round(time.perf_counter() - start, 4),
                         cost_usd=cost(q, out) if cost and out is not None else None, extra=extra)
            records.append(rec)
            if on_result:
                on_result(rec)
    return records
