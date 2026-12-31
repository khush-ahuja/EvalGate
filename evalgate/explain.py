"""Why did it regress? Turn the gate's list of broken questions into causes.

`compare` says *which* questions got worse. `explain` reads the same result files and says *why*,
using whatever optional fields the records carry:

    {"system": "review", "run": 2, "question_id": "mbpp/11", "correct": false,
     "output": "The code is already correct.", "error": "SyntaxError: invalid syntax",
     "completion_tokens": 41}

It reports three things:

1. Failure signatures: error messages normalised (numbers, quoted values and paths removed) and
   counted across the regressed questions, with the ones that never appear in the baseline marked
   as new. One signature covering many questions usually means one cause, not many bugs.
2. Where the regressions concentrate: regressed share per category, with a one-sided Fisher test
   against the other categories.
3. What else changed: numeric fields (tokens, latency, tool calls, ...) compared between the two
   systems on the regressed questions, largest relative change first.

Then, per regressed question, one passing baseline output next to one failing candidate output.
Only the standard library is used.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import stats
from .gate import GateConfig, QuestionChange, compare
from .results import Record, group

OUTPUT_KEYS = ("output", "answer", "response", "completion", "prediction", "code")
ERROR_KEYS = ("error", "failure", "assertion", "message", "stderr", "reason")
NOT_METRICS = {"run", "seed"}

_NUM = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?:e-?\d+)?")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_PATH = re.compile(r"(?:/[\w.\-]+){2,}|[A-Za-z]:\\[\w\\.\-]+")
_HEX = re.compile(r"0x[0-9a-fA-F]+")


def signature(message: str | None, limit: int = 100) -> str | None:
    """Normalise an error so the same cause gives the same text: the last non-empty line,
    with paths, hex ids, quoted values and numbers replaced."""
    if not message:
        return None
    lines = [ln.strip() for ln in str(message).splitlines() if ln.strip()]
    if not lines:
        return None
    s = lines[-1]
    s = _PATH.sub("<path>", s)
    s = _HEX.sub("<hex>", s)
    s = _QUOTED.sub("'…'", s)
    s = _NUM.sub("N", s)
    s = re.sub(r"\s+", " ", s)
    return s[:limit]


def _first(extra: dict, keys: tuple[str, ...]) -> str | None:
    for k in keys:
        v = extra.get(k)
        if v not in (None, ""):
            return str(v)
    return None


@dataclass
class Signature:
    text: str
    questions: int  # regressed questions where a failing candidate run shows it
    runs: int  # failing candidate runs that show it, on regressed questions
    in_baseline: bool  # seen anywhere in the baseline's failures


@dataclass
class CategoryShare:
    category: str
    regressed: int
    total: int
    p_value: float  # one-sided Fisher: regressions are more common here than in the other categories


@dataclass
class MetricShift:
    name: str
    baseline_mean: float
    candidate_mean: float

    @property
    def ratio(self) -> float:
        if self.baseline_mean == 0:
            return float("inf") if self.candidate_mean else 1.0
        return self.candidate_mean / self.baseline_mean


@dataclass
class QuestionExplanation:
    change: QuestionChange
    signature: str | None
    baseline_output: str | None
    candidate_output: str | None
    diff: list[str] = field(default_factory=list)


@dataclass
class Explanation:
    baseline: str
    candidate: str
    verdict: str
    n_questions: int
    regressions: list[QuestionExplanation]
    signatures: list[Signature]
    categories: list[CategoryShare]
    shifts: list[MetricShift]
    has_outputs: bool
    has_errors: bool


def explain(records: list[Record], baseline: str, candidate: str, cfg: GateConfig | None = None,
            diff_lines: int = 24) -> Explanation:
    systems = group(records)
    for name in (baseline, candidate):
        if name not in systems:
            raise ValueError(f"system {name!r} not found; have: {', '.join(sorted(systems))}")
    result = compare(systems[baseline], systems[candidate], cfg)
    regressed = {c.question_id for c in result.regressions}

    by = defaultdict(list)  # (system, question) -> records
    for r in records:
        if r.system in (baseline, candidate):
            by[(r.system, r.question_id)].append(r)
    has_outputs = any(_first(r.extra, OUTPUT_KEYS) for rs in by.values() for r in rs)
    has_errors = any(_first(r.extra, ERROR_KEYS) for rs in by.values() for r in rs)

    base_sigs = {signature(_first(r.extra, ERROR_KEYS)) for (s, _), rs in by.items() if s == baseline
                 for r in rs if not r.correct}
    sig_q: dict[str, set[str]] = defaultdict(set)
    sig_runs: Counter = Counter()
    questions = []
    for change in result.regressions:
        q = change.question_id
        base = sorted(by[(baseline, q)], key=lambda r: r.run)
        cand = sorted(by[(candidate, q)], key=lambda r: r.run)
        failing = [r for r in cand if not r.correct]
        sigs = Counter(s for s in (signature(_first(r.extra, ERROR_KEYS)) for r in failing) if s)
        for s, n in sigs.items():
            sig_q[s].add(q)
            sig_runs[s] += n
        good = next((r for r in base if r.correct), None)
        bad = failing[0] if failing else None
        b_out = _first(good.extra, OUTPUT_KEYS) if good else None
        c_out = _first(bad.extra, OUTPUT_KEYS) if bad else None
        diff = []
        if b_out is not None and c_out is not None:
            diff = list(difflib.unified_diff(b_out.splitlines(), c_out.splitlines(), f"{baseline} (pass)",
                                             f"{candidate} (fail)", lineterm="", n=1))[:diff_lines]
        questions.append(QuestionExplanation(change, sigs.most_common(1)[0][0] if sigs else None, b_out, c_out, diff))

    signatures = sorted((Signature(s, len(qs), sig_runs[s], s in base_sigs) for s, qs in sig_q.items()),
                        key=lambda x: (-x.questions, -x.runs, x.text))

    cats: dict[str, list[str]] = defaultdict(list)
    for q in stats.shared_questions(systems[baseline], systems[candidate]):
        cats[systems[baseline].category.get(q) or "uncategorised"].append(q)
    categories = []
    if len(cats) > 1 and regressed:
        n_all = sum(len(v) for v in cats.values())
        k_all = sum(q in regressed for v in cats.values() for q in v)
        for c, qs in cats.items():
            k = sum(q in regressed for q in qs)
            n_rest, k_rest = n_all - len(qs), k_all - k
            # "pass" here means "did not regress": is the non-regression rate lower in this category?
            p = stats.fisher_one_sided(n_rest - k_rest, n_rest, len(qs) - k, len(qs)) if n_rest else 1.0
            categories.append(CategoryShare(c, k, len(qs), p))
        categories.sort(key=lambda x: (x.p_value, -x.regressed))

    shifts = []
    if regressed:
        sums: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (s, q), rs in by.items():
            if q in regressed:
                for r in rs:
                    for k, v in r.extra.items():
                        if k not in NOT_METRICS and isinstance(v, (int, float)) and not isinstance(v, bool):
                            sums[(s, k)].append(float(v))
                    for k, v in (("latency_s", r.latency_s), ("cost_usd", r.cost_usd)):
                        if v is not None:
                            sums[(s, k)].append(v)
        names = {k for (_, k) in sums}
        for k in names:
            b, c = sums.get((baseline, k)), sums.get((candidate, k))
            if b and c:
                shifts.append(MetricShift(k, sum(b) / len(b), sum(c) / len(c)))
        shifts.sort(key=lambda m: -abs(_log_ratio(m.ratio)))

    return Explanation(baseline, candidate, result.verdict, result.n_questions, questions, signatures,
                       categories, shifts, has_outputs, has_errors)


def _log_ratio(x: float) -> float:
    import math
    if x in (0, float("inf")):
        return 50.0
    return math.log(x)


def _clip(s: str | None, n: int = 300) -> str:
    if s is None:
        return "(not recorded)"
    s = s.strip()
    return s if len(s) <= n else s[:n] + " …"


def markdown(e: Explanation, max_questions: int = 5) -> str:
    out = [f"## Why `{e.candidate}` regressed against `{e.baseline}`", ""]
    if not e.regressions:
        out += [f"No question regressed beyond noise ({e.n_questions} questions; gate verdict {e.verdict}). "
                "Nothing to explain.", ""]
        return "\n".join(out)
    out += [f"{len(e.regressions)} of {e.n_questions} questions regressed beyond run-to-run noise "
            f"(gate verdict {e.verdict}).", ""]

    out += ["### Failure signatures", ""]
    if e.signatures:
        out += ["| Signature | Regressed questions | Failing runs | New in candidate |", "|---|---|---|---|"]
        for s in e.signatures[:10]:
            out.append(f"| `{s.text}` | {s.questions} | {s.runs} | {'yes' if not s.in_baseline else 'no'} |")
        top = e.signatures[0]
        share = top.questions / len(e.regressions)
        if share >= 0.5 and top.questions >= 3:
            out += ["", f"One signature covers {top.questions} of {len(e.regressions)} regressed questions "
                    f"({share:.0%}): likely one cause, not {top.questions} separate ones."]
    elif not e.has_errors:
        out.append("No error field in the records. Add `error` (or `failure`, `assertion`, `stderr`) to each "
                   "record to get signatures.")
    else:
        out.append("The failing runs carry no error text.")
    out.append("")

    if e.categories:
        out += ["### Where the regressions concentrate", "",
                "| Category | Regressed | Questions | Share | p (more than elsewhere) |", "|---|---|---|---|---|"]
        for c in e.categories:
            out.append(f"| {c.category} | {c.regressed} | {c.total} | {c.regressed / c.total:.0%} | {c.p_value:.3g} |")
        out.append("")

    if e.shifts:
        out += ["### What else changed on the regressed questions", "",
                "| Field | Baseline mean | Candidate mean | Ratio |", "|---|---|---|---|"]
        for m in e.shifts[:8]:
            ratio = "new" if m.ratio == float("inf") else f"{m.ratio:.2f}x"
            out.append(f"| {m.name} | {m.baseline_mean:,.3g} | {m.candidate_mean:,.3g} | {ratio} |")
        out.append("")

    worst = sorted(e.regressions, key=lambda x: (x.change.p_value, -x.change.drop))[:max_questions]
    out += [f"### Examples ({len(worst)} most significant)", ""]
    for q in worst:
        c = q.change
        out.append(f"**{c.question_id}**" + (f" ({c.category})" if c.category else "") +
                   f": passed {c.baseline_pass}/{c.baseline_runs} in {e.baseline}, "
                   f"{c.candidate_pass}/{c.candidate_runs} in {e.candidate} (p = {c.p_value:.3g})")
        if q.signature:
            out.append(f"- signature: `{q.signature}`")
        if q.diff:
            out += ["", "```diff", *q.diff, "```"]
        elif e.has_outputs:
            out += [f"- {e.baseline} (pass): {_clip(q.baseline_output)}",
                    f"- {e.candidate} (fail): {_clip(q.candidate_output)}"]
        out.append("")
    if not e.has_outputs:
        out += ["Add `output` (or `answer`, `response`, `code`) to each record to see the outputs side by side.", ""]
    return "\n".join(out)
