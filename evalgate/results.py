"""Loading eval results.

One record per (system, run, question):

    {"system": "docpilot", "run": 0, "question_id": "q17", "correct": true,
     "category": "unanswerable", "latency_s": 2.1, "cost_usd": 0.0004}

Only system, run, question_id and correct are required.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("system", "run", "question_id", "correct")


@dataclass
class Record:
    system: str
    run: int
    question_id: str
    correct: bool
    category: str | None = None
    latency_s: float | None = None
    cost_usd: float | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> Record:
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"record is missing {missing}: {d}")
        known = {"system", "run", "question_id", "correct", "category", "latency_s", "cost_usd"}
        return cls(
            system=str(d["system"]),
            run=int(d["run"]),
            question_id=str(d["question_id"]),
            correct=_as_bool(d["correct"]),
            category=d.get("category"),
            latency_s=_as_float(d.get("latency_s")),
            cost_usd=_as_float(d.get("cost_usd")),
            extra={k: v for k, v in d.items() if k not in known},
        )


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
        return v.strip().lower() in ("true", "1", "yes")
    raise ValueError(f"cannot read {v!r} as correct/incorrect")


def _as_float(v) -> float | None:
    return None if v is None else float(v)


def load_jsonl(path: str | Path) -> list[Record]:
    records = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(Record.from_dict(json.loads(line)))
            except (ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from None
    return records


def write_jsonl(records: list[Record], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            d = {"system": r.system, "run": r.run, "question_id": r.question_id, "correct": r.correct}
            for k in ("category", "latency_s", "cost_usd"):
                if getattr(r, k) is not None:
                    d[k] = getattr(r, k)
            d.update(r.extra)
            f.write(json.dumps(d) + "\n")


@dataclass
class SystemResults:
    """Results of one system: outcome[question_id][run] -> correct."""

    name: str
    outcome: dict[str, dict[int, bool]]
    category: dict[str, str | None]
    latency: list[float]
    cost: list[float]

    @property
    def questions(self) -> list[str]:
        return sorted(self.outcome)

    @property
    def runs(self) -> list[int]:
        return sorted({r for per_q in self.outcome.values() for r in per_q})

    def pass_count(self, qid: str) -> int:
        return sum(self.outcome[qid].values())

    def pass_rate(self, qid: str) -> float:
        runs = self.outcome[qid]
        return sum(runs.values()) / len(runs)


def group(records: list[Record]) -> dict[str, SystemResults]:
    """Group records by system and check every question has the same set of runs."""
    by_sys: dict[str, SystemResults] = {}
    for r in records:
        s = by_sys.setdefault(r.system, SystemResults(r.system, defaultdict(dict), {}, [], []))
        if r.run in s.outcome[r.question_id]:
            raise ValueError(f"duplicate result for {r.system} run {r.run} question {r.question_id}")
        s.outcome[r.question_id][r.run] = r.correct
        s.category.setdefault(r.question_id, r.category)
        if r.latency_s is not None:
            s.latency.append(r.latency_s)
        if r.cost_usd is not None:
            s.cost.append(r.cost_usd)
    for s in by_sys.values():
        s.outcome = dict(s.outcome)
        expected = set(s.runs)
        ragged = [q for q, per in s.outcome.items() if set(per) != expected]
        if ragged:
            raise ValueError(f"{s.name}: questions {ragged[:5]} are missing some runs "
                             f"(expected runs {sorted(expected)})")
    return by_sys
