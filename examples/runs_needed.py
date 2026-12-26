"""How many runs per question does the regression gate need? A seeded simulation.

Same setup as false_alarms.py (60 questions: 65% always right, 15% always wrong, 20% flaky), but the
number of runs varies. For each run count it reports how often the gate fails an unchanged copy (false
alarm) and how often it fails a copy with 3 broken questions (always right -> 20%), first with the
default per-question test and then with --fdr (Benjamini-Hochberg across the questions).

Run: python examples/runs_needed.py
"""

import random

from evalgate import GateConfig, Record, compare, group

TRIALS, N_Q = 1000, 60


def draw_probs(rng):
    out = {}
    for i in range(N_Q):
        u = rng.random()
        out[f"q{i}"] = 1.0 if u < 0.65 else 0.0 if u < 0.80 else rng.uniform(0.5, 0.8)
    return out


def sim(name, probs, runs, rng):
    return [Record(name, r, q, rng.random() < p) for r in range(runs) for q, p in probs.items()]


def main():
    cfgs = [GateConfig(n_boot=100), GateConfig(n_boot=100, fdr=True)]
    print(f"{TRIALS} simulated trials per row, {N_Q} questions")
    print(f"{'runs':<6}{'false alarms':>14}{'caught':>9}{'false alarms --fdr':>21}{'caught --fdr':>14}")
    for runs in (3, 4, 5, 7, 10):
        rng = random.Random(2026)
        false, caught = [0, 0], [0, 0]
        for _ in range(TRIALS):
            probs = draw_probs(rng)
            broken = dict(probs)
            for q in [q for q, p in probs.items() if p == 1.0][:3]:
                broken[q] = 0.2
            ss = group(sim("base", probs, runs, rng) + sim("same", probs, runs, rng) + sim("broken", broken, runs, rng))
            for i, cfg in enumerate(cfgs):
                false[i] += compare(ss["base"], ss["same"], cfg).verdict == "FAIL"
                caught[i] += compare(ss["base"], ss["broken"], cfg).verdict == "FAIL"
        print(f"{runs:<6}{false[0] / TRIALS:>14.1%}{caught[0] / TRIALS:>9.1%}"
              f"{false[1] / TRIALS:>21.1%}{caught[1] / TRIALS:>14.1%}")


if __name__ == "__main__":
    main()
