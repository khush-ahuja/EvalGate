"""How often does a regression gate cry wolf? A seeded simulation, not real model data.

Each trial draws 60 questions (65% always right, 15% always wrong, 20% flaky at 50-80%),
then simulates 5 runs of:
  - an identical copy of the baseline (any alarm is a false alarm), and
  - a broken copy where 3 always-right questions drop to 20% (an alarm is a correct catch).

It compares the plain rule ("any question fails 2+ more runs of 5") with EvalGate's default,
which also requires the drop to be beyond run-to-run noise (one-sided Fisher exact, p < 0.05).
Both rules also include the overall-accuracy check.

Run: python examples/false_alarms.py
"""

import random

from evalgate import GateConfig, Record, compare, group

TRIALS, N_Q, RUNS = 1000, 60, 5


def draw_probs(rng):
    out = {}
    for i in range(N_Q):
        u = rng.random()
        out[f"q{i}"] = 1.0 if u < 0.65 else 0.0 if u < 0.80 else rng.uniform(0.5, 0.8)
    return out


def sim(name, probs, rng):
    return [Record(name, r, q, rng.random() < p) for r in range(RUNS) for q, p in probs.items()]


def main():
    rng = random.Random(2026)
    plain = GateConfig(alpha=None, n_boot=300)
    default = GateConfig(alpha=0.05, n_boot=300)
    counts = {k: 0 for k in ("plain_false", "evalgate_false", "plain_caught", "evalgate_caught")}
    for _ in range(TRIALS):
        probs = draw_probs(rng)
        broken = dict(probs)
        for q in [q for q, p in probs.items() if p == 1.0][:3]:
            broken[q] = 0.2
        ss = group(sim("base", probs, rng) + sim("same", probs, rng) + sim("broken", broken, rng))
        counts["plain_false"] += not compare(ss["base"], ss["same"], plain).passed
        counts["evalgate_false"] += not compare(ss["base"], ss["same"], default).passed
        counts["plain_caught"] += not compare(ss["base"], ss["broken"], plain).passed
        counts["evalgate_caught"] += not compare(ss["base"], ss["broken"], default).passed
    pct = {k: v / TRIALS for k, v in counts.items()}
    print(f"{TRIALS} simulated trials, {N_Q} questions x {RUNS} runs")
    print(f"{'rule':<34}{'false alarms (no change)':>26}{'caught (3 real regressions)':>30}")
    print(f"{'plain: any question drops 2+/5':<34}{pct['plain_false']:>26.1%}{pct['plain_caught']:>30.1%}")
    print(f"{'EvalGate default (Fisher p<0.05)':<34}{pct['evalgate_false']:>26.1%}{pct['evalgate_caught']:>30.1%}")


if __name__ == "__main__":
    main()
