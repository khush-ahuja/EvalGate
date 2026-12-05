"""Statistics for small LLM eval sets: accuracy with confidence intervals, paired tests,
run-to-run stability and sample-size planning. Standard library only."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist

from .results import SystemResults


def accuracy(s: SystemResults, questions: list[str] | None = None) -> float:
    """Mean pass rate over questions (each question weighted equally, averaged over its runs)."""
    qs = questions if questions is not None else s.questions
    return sum(s.pass_rate(q) for q in qs) / len(qs)


def bootstrap_ci(s: SystemResults, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for accuracy, resampling questions (runs stay with their question)."""
    rates = [s.pass_rate(q) for q in s.questions]
    return _percentile_ci(_boot_means(rates, n_boot, seed), level)


def paired_diff_ci(a: SystemResults, b: SystemResults, n_boot: int = 2000, level: float = 0.95,
                   seed: int = 0) -> tuple[float, float, float]:
    """Accuracy of b minus accuracy of a on their shared questions, with a paired bootstrap CI.

    Returns (diff, low, high)."""
    shared = shared_questions(a, b)
    diffs = [b.pass_rate(q) - a.pass_rate(q) for q in shared]
    low, high = _percentile_ci(_boot_means(diffs, n_boot, seed), level)
    return sum(diffs) / len(diffs), low, high


def shared_questions(a: SystemResults, b: SystemResults) -> list[str]:
    shared = sorted(set(a.questions) & set(b.questions))
    if not shared:
        raise ValueError(f"{a.name} and {b.name} have no questions in common")
    return shared


@dataclass
class SignTest:
    b_better: int  # questions where b's pass rate is higher
    a_better: int
    ties: int
    p_value: float  # two-sided exact binomial


def sign_test(a: SystemResults, b: SystemResults) -> SignTest:
    """Paired sign test on per-question pass rates. With one run per system it is McNemar's exact test."""
    b_better = a_better = ties = 0
    for q in shared_questions(a, b):
        d = b.pass_rate(q) - a.pass_rate(q)
        if d > 1e-12:
            b_better += 1
        elif d < -1e-12:
            a_better += 1
        else:
            ties += 1
    return SignTest(b_better, a_better, ties, _binom_two_sided(b_better, b_better + a_better))


def flip_rate(s: SystemResults) -> float:
    """Share of questions whose verdict is not the same in every run (0 with a single run)."""
    if len(s.runs) < 2:
        return 0.0
    flips = sum(1 for q in s.questions if 0 < s.pass_count(q) < len(s.outcome[q]))
    return flips / len(s.questions)


def questions_needed(diff: float, discordant: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Questions needed for a paired comparison (McNemar) to detect an accuracy difference `diff`,
    when a fraction `discordant` of questions get different verdicts from the two systems.

    Connor (1987): n = (z_a * sqrt(pd) + z_b * sqrt(pd - d^2))^2 / d^2."""
    if not 0 < diff <= discordant <= 1:
        raise ValueError("need 0 < diff <= discordant <= 1 (the gap can't exceed the share of disagreements)")
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    n = (za * math.sqrt(discordant) + zb * math.sqrt(discordant - diff ** 2)) ** 2 / diff ** 2
    return math.ceil(n)


def detectable_diff(n: int, discordant: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest accuracy difference a paired test on n questions can detect (inverse of questions_needed)."""
    lo, hi = 1e-6, discordant
    if questions_needed(hi, discordant, alpha, power) > n:
        return float("nan")  # not detectable even if every disagreement goes one way
    for _ in range(60):
        mid = (lo + hi) / 2
        if questions_needed(mid, discordant, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi


def _boot_means(values: list[float], n_boot: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    k = len(values)
    return [sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot)]


def _percentile_ci(samples: list[float], level: float) -> tuple[float, float]:
    xs = sorted(samples)
    lo_i = int(round((1 - level) / 2 * (len(xs) - 1)))
    hi_i = int(round((1 + level) / 2 * (len(xs) - 1)))
    return xs[lo_i], xs[hi_i]


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test of k successes in n trials at p = 0.5."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    observed = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= observed * (1 + 1e-9)))


def fisher_one_sided(base_pass: int, base_n: int, cand_pass: int, cand_n: int) -> float:
    """Exact one-sided p-value that the candidate's pass rate is lower than the baseline's
    (Fisher's exact test on the 2x2 table of passes and failures)."""
    total_pass, n = base_pass + cand_pass, base_n + cand_n
    denom = math.comb(n, total_pass)
    # P(candidate gets <= cand_pass of the total passes)
    return sum(math.comb(cand_n, k) * math.comb(base_n, total_pass - k)
               for k in range(0, cand_pass + 1) if 0 <= total_pass - k <= base_n) / denom
