"""Synthetic demo for `evalgate explain`, modelled on a real harness bug.

A coding agent adds a self-review step. When the model answers the review with prose ("The code is
already correct.") instead of a code block, a buggy harness runs the prose as code, so working
solutions fail with a SyntaxError. The gate sees dozens of regressed questions; `explain` should
trace most of them to one signature.

Everything here is simulated (seeded): 80 questions x 5 runs per system.

    python examples/explain_demo.py
    evalgate explain examples/results/explain_demo.jsonl --baseline base --candidate review
"""

from __future__ import annotations

import json
import random
from pathlib import Path

N_QUESTIONS, N_RUNS, SEED = 80, 5, 7
PROSE_RATE = 0.55  # share of questions where the model tends to answer the review in prose
CATEGORIES = ["strings", "lists", "math", "dicts"]
MODEL = "qwen2.5-coder-1.5b"
TYPE_ERROR = "TypeError: unsupported operand type(s) for +: 'int' and 'str'"


def main() -> None:
    rng = random.Random(SEED)
    rows = []
    for i in range(N_QUESTIONS):
        q = f"q{i:02d}"
        cat = CATEGORIES[i % len(CATEGORIES)]
        skill = rng.uniform(0.55, 0.98)  # how often the first answer is right
        prose_prone = rng.random() < PROSE_RATE
        code = f"def solve_{i}(x):\n    return transform(x)"
        for run in range(N_RUNS):
            ok = rng.random() < skill
            err = "" if ok else rng.choice(["AssertionError", TYPE_ERROR])
            rows.append({"system": "base", "run": run, "question_id": q, "category": cat, "correct": ok,
                         "output": code, "error": err, "completion_tokens": rng.randint(90, 160),
                         "model": MODEL, "prompt_version": "solve-v3"})
            # review: same first answer, then a review reply; prose replaces the code in the buggy harness
            prose = prose_prone and rng.random() < 0.8
            if prose:
                out, ok2 = "The code is already correct.", False
                err2 = "  File \"/tmp/tmp81x2/solution.py\", line 1\nSyntaxError: invalid syntax"
            else:
                out, ok2, err2 = code, ok, err
            rows.append({"system": "review", "run": run, "question_id": q, "category": cat, "correct": ok2,
                         "output": out, "error": err2, "completion_tokens": rng.randint(170, 260),
                         "model": MODEL, "prompt_version": "solve-v3+review"})
    path = Path(__file__).parent / "results" / "explain_demo.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} records -> {path}")


if __name__ == "__main__":
    main()
