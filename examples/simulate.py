"""Synthetic demo: why one eval run can lie.

Builds three simulated systems over 60 questions. Every number here comes from a seeded
simulation, not from a real model:

  baseline   - per-question success probabilities: most questions are stable (always right or
               always wrong), some are "flaky" (right 50-80% of the time), like a real LLM at
               temperature > 0 or with a borderline grader.
  same       - IDENTICAL probabilities to the baseline. Any gap you see is pure noise.
  regressed  - the baseline, except 3 questions that used to pass now mostly fail.

Run:  python examples/simulate.py   (writes examples/results/*.jsonl)
Then: evalgate compare examples/results/*.jsonl --baseline baseline --candidate same
      evalgate compare examples/results/*.jsonl --baseline baseline --candidate regressed --html report.html
"""

import random
from pathlib import Path

from evalgate import Record, write_jsonl

N_QUESTIONS, RUNS, SEED = 60, 5, 7
OUT = Path(__file__).parent / "results"


def probabilities(rng: random.Random) -> dict[str, float]:
    probs = {}
    for i in range(N_QUESTIONS):
        u = rng.random()
        probs[f"q{i:02d}"] = 1.0 if u < 0.65 else 0.0 if u < 0.80 else rng.uniform(0.5, 0.8)
    return probs


def simulate(name: str, probs: dict[str, float], rng: random.Random) -> list[Record]:
    cats = {q: ("unanswerable" if int(q[1:]) % 5 == 0 else "answerable") for q in probs}
    return [Record(name, run, q, rng.random() < p, category=cats[q]) for run in range(RUNS) for q, p in probs.items()]


def main():
    rng = random.Random(SEED)
    base = probabilities(rng)
    stable_pass = [q for q, p in base.items() if p == 1.0]
    regressed = dict(base)
    for q in stable_pass[:3]:
        regressed[q] = 0.2

    OUT.mkdir(exist_ok=True)
    for name, probs in (("baseline", base), ("same", base), ("regressed", regressed)):
        write_jsonl(simulate(name, probs, random.Random(f"{SEED}-{name}")), OUT / f"{name}.jsonl")
    print(f"wrote {N_QUESTIONS} questions x {RUNS} runs for baseline, same, regressed to {OUT}")


if __name__ == "__main__":
    main()
