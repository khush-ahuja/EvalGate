"""Compare a candidate system against a baseline and decide whether it may ship."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import stats
from .results import SystemResults


@dataclass
class QuestionChange:
    question_id: str
    category: str | None
    baseline_pass: int
    baseline_runs: int
    candidate_pass: int
    candidate_runs: int

    @property
    def p_value(self) -> float:
        """One-sided Fisher exact p-value that the candidate passes this question less often."""
        return stats.fisher_one_sided(self.baseline_pass, self.baseline_runs, self.candidate_pass, self.candidate_runs)

    @property
    def drop(self) -> float:
        """Drop in pass rate, in units of candidate runs (2.0 means two more failures out of N)."""
        before = self.baseline_pass / self.baseline_runs
        after = self.candidate_pass / self.candidate_runs
        return (before - after) * self.candidate_runs


@dataclass
class GateConfig:
    min_drop: int = 2  # a question regresses if it fails this many more runs than before
    alpha: float | None = 0.05  # a drop also needs one-sided Fisher p < alpha, so flaky questions
    # moving by chance don't fail the gate; None = plain rule (any drop of min_drop runs fails)
    allow_overall_drop: float = 0.0  # fail if accuracy is significantly lower by more than this
    level: float = 0.95
    n_boot: int = 2000
    seed: int = 0


@dataclass
class GateResult:
    baseline: str
    candidate: str
    n_questions: int
    baseline_runs: int
    candidate_runs: int
    baseline_acc: float
    candidate_acc: float
    baseline_ci: tuple[float, float]
    candidate_ci: tuple[float, float]
    diff: float
    diff_ci: tuple[float, float]
    sign: stats.SignTest
    baseline_flip_rate: float
    candidate_flip_rate: float
    regressions: list[QuestionChange]
    noisy_drops: list[QuestionChange]
    improvements: list[QuestionChange]
    by_category: dict[str, tuple[int, float, float]]  # category -> (n, baseline acc, candidate acc)
    detectable: float  # smallest accuracy gap this question set can reliably detect
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.reasons


def compare(baseline: SystemResults, candidate: SystemResults, cfg: GateConfig | None = None) -> GateResult:
    cfg = cfg or GateConfig()
    qs = stats.shared_questions(baseline, candidate)
    nb, nc = len(baseline.runs), len(candidate.runs)

    changes = [
        QuestionChange(q, candidate.category.get(q) or baseline.category.get(q),
                       baseline.pass_count(q), nb, candidate.pass_count(q), nc)
        for q in qs
    ]
    drops = sorted([c for c in changes if c.drop >= cfg.min_drop - 1e-9], key=lambda c: -c.drop)
    regressions = drops if cfg.alpha is None else [c for c in drops if c.p_value < cfg.alpha]
    noisy = [c for c in drops if c not in regressions]
    improvements = sorted([c for c in changes if -c.drop >= cfg.min_drop - 1e-9], key=lambda c: c.drop)

    diff, lo, hi = stats.paired_diff_ci(baseline, candidate, cfg.n_boot, cfg.level, cfg.seed)
    sign = stats.sign_test(baseline, candidate)
    disagree = (sign.a_better + sign.b_better) / len(qs)

    cats: dict[str, list[str]] = {}
    for c in changes:
        cats.setdefault(c.category or "all", []).append(c.question_id)
    by_category = {
        cat: (len(q_ids), stats.accuracy(baseline, q_ids), stats.accuracy(candidate, q_ids))
        for cat, q_ids in sorted(cats.items())
    }

    result = GateResult(
        baseline=baseline.name, candidate=candidate.name, n_questions=len(qs),
        baseline_runs=nb, candidate_runs=nc,
        baseline_acc=stats.accuracy(baseline, qs), candidate_acc=stats.accuracy(candidate, qs),
        baseline_ci=stats.bootstrap_ci(_restrict(baseline, qs), cfg.n_boot, cfg.level, cfg.seed),
        candidate_ci=stats.bootstrap_ci(_restrict(candidate, qs), cfg.n_boot, cfg.level, cfg.seed),
        diff=diff, diff_ci=(lo, hi), sign=sign,
        baseline_flip_rate=stats.flip_rate(baseline), candidate_flip_rate=stats.flip_rate(candidate),
        regressions=regressions, noisy_drops=noisy, improvements=improvements, by_category=by_category,
        detectable=stats.detectable_diff(len(qs), max(disagree, 0.05)),
    )

    if regressions:
        result.reasons.append(
            f"{len(regressions)} question(s) fail {cfg.min_drop}+ more run(s), beyond run-to-run noise: "
            + ", ".join(c.question_id for c in regressions[:10]))
    if hi < -cfg.allow_overall_drop:
        result.reasons.append(
            f"accuracy is significantly lower: {diff:+.1%} ({cfg.level:.0%} CI {lo:+.1%} to {hi:+.1%})")
    return result


def _restrict(s: SystemResults, qs: list[str]) -> SystemResults:
    keep = set(qs)
    return SystemResults(s.name, {q: r for q, r in s.outcome.items() if q in keep},
                         {q: c for q, c in s.category.items() if q in keep}, s.latency, s.cost)
