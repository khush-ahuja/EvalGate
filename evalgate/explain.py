"""Why did it regress? Turn the gate's list of broken questions into causes.

`compare` says *which* questions got worse. `explain` reads the same result files and says *why*,
using whatever optional fields the records carry:

    {"system": "review", "run": 2, "question_id": "mbpp/11", "correct": false,
     "output": "The code is already correct.", "error": "SyntaxError: invalid syntax",
     "completion_tokens": 41}

It reports four things:

0. What changed: fields that describe the setup (prompt version, model, temperature, dataset, commit)
   compared between the two systems, and test data (expected answers, inputs) that differ between
   them on the same question. A changed expected answer is not a model regression.
1. Failure signatures: error messages normalised (numbers, quoted values and paths removed) and
   counted across the regressed questions, with the ones that never appear in the baseline marked
   as new. One signature covering many questions usually means one cause, not many bugs.
2. Where the regressions concentrate: regressed share per category, with a one-sided Fisher test
   against the other categories.
3. What else changed: numeric fields (tokens, latency, tool calls, ...) compared between the two
   systems on the regressed questions, largest relative change first.

Then, per regressed question, every run of both systems (pass or fail, signature, output), and a
diff of a passing baseline output against the candidate's most typical failure, so one unlucky run
is not mistaken for the cause. Only the standard library is used.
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
CONFIG_KEYS = ("prompt_version", "prompt_id", "prompt_hash", "system_prompt", "model", "model_version",
               "provider", "temperature", "top_p", "max_tokens", "dataset", "dataset_version", "data_version",
               "harness", "config", "commit", "git_sha")
DATA_KEYS = ("expected", "reference", "label", "target", "gold", "input", "question", "prompt")
NOT_METRICS = {"run", "seed", *CONFIG_KEYS}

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
class RunView:
    run: int
    correct: bool
    signature: str | None
    output: str | None


@dataclass
class ConfigChange:
    name: str
    baseline: list[str]  # distinct values, sorted
    candidate: list[str]

    @property
    def changed(self) -> bool:
        return self.baseline != self.candidate


@dataclass
class DataChange:
    name: str
    questions: int  # shared questions where the field differs between the two systems
    examples: list[str] = field(default_factory=list)


@dataclass
class QuestionExplanation:
    change: QuestionChange
    signature: str | None
    baseline_output: str | None
    candidate_output: str | None
    diff: list[str] = field(default_factory=list)
    baseline_runs: list[RunView] = field(default_factory=list)
    candidate_runs: list[RunView] = field(default_factory=list)
    typical_runs: int = 0  # failing candidate runs that share the signature of the output shown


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
    config: list[ConfigChange] = field(default_factory=list)
    data_changes: list[DataChange] = field(default_factory=list)

    @property
    def config_changes(self) -> list[ConfigChange]:
        return [c for c in self.config if c.changed]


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
        top = sigs.most_common(1)[0][0] if sigs else None
        good = next((r for r in base if r.correct), None)
        # show the most typical failure, not whichever failing run came first
        bad = next((r for r in failing if signature(_first(r.extra, ERROR_KEYS)) == top), None) if top else None
        if bad is None and failing:
            outs = Counter(_first(r.extra, OUTPUT_KEYS) for r in failing)
            common = outs.most_common(1)[0][0]
            bad = next(r for r in failing if _first(r.extra, OUTPUT_KEYS) == common)
        typical = sigs[top] if top else (outs.most_common(1)[0][1] if failing else 0)
        b_out = _first(good.extra, OUTPUT_KEYS) if good else None
        c_out = _first(bad.extra, OUTPUT_KEYS) if bad else None
        diff = []
        if b_out is not None and c_out is not None:
            diff = list(difflib.unified_diff(b_out.splitlines(), c_out.splitlines(), f"{baseline} (pass)",
                                             f"{candidate} (typical fail)", lineterm="", n=1))[:diff_lines]

        def view(rs: list[Record]) -> list[RunView]:
            return [RunView(r.run, r.correct, None if r.correct else signature(_first(r.extra, ERROR_KEYS)),
                            _first(r.extra, OUTPUT_KEYS)) for r in rs]
        questions.append(QuestionExplanation(change, top, b_out, c_out, diff, view(base), view(cand), typical))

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

    config = []
    for k in CONFIG_KEYS:
        vals = {name: sorted({str(r.extra[k]) for (s_, _), rs in by.items() if s_ == name for r in rs
                              if r.extra.get(k) not in (None, "")}) for name in (baseline, candidate)}
        if vals[baseline] or vals[candidate]:
            config.append(ConfigChange(k, vals[baseline], vals[candidate]))

    data_changes = []
    shared = stats.shared_questions(systems[baseline], systems[candidate])
    for k in DATA_KEYS:
        diff_q = []
        for q in shared:
            b = {str(r.extra[k]) for r in by[(baseline, q)] if r.extra.get(k) not in (None, "")}
            c = {str(r.extra[k]) for r in by[(candidate, q)] if r.extra.get(k) not in (None, "")}
            if b and c and b != c:
                diff_q.append(q)
        if diff_q:
            data_changes.append(DataChange(k, len(diff_q), sorted(diff_q)[:5]))

    return Explanation(baseline, candidate, result.verdict, result.n_questions, questions, signatures,
                       categories, shifts, has_outputs, has_errors, config, data_changes)


def _log_ratio(x: float) -> float:
    import math
    if x in (0, float("inf")):
        return 50.0
    return math.log(x)


def _vals(v: list[str]) -> str:
    return ", ".join(f"`{_clip(x, 60)}`" for x in v) if v else "(not recorded)"


def _cell(r: RunView | None) -> str:
    if r is None:
        return "–"
    if r.correct:
        return "pass"
    text = r.signature or (_clip(r.output, 50) if r.output else "")
    return "fail" + (f": `{text.replace('|', '/')}`" if text else "")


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

    out += ["### What changed", ""]
    if e.config_changes or e.data_changes:
        if e.config_changes:
            out += ["| Setting | Baseline | Candidate |", "|---|---|---|"]
            for c in e.config_changes:
                out.append(f"| {c.name} | {_vals(c.baseline)} | {_vals(c.candidate)} |")
        same = [c.name for c in e.config if not c.changed]
        if same:
            out += ["", "Unchanged: " + ", ".join(same) + "."]
        for d in e.data_changes:
            out += ["", f"**Test data changed:** `{d.name}` differs between the two systems on {d.questions} "
                    f"question(s) (e.g. {', '.join(d.examples)}). Those are not like-for-like; check them "
                    "before blaming the model."]
    elif e.config:
        out.append("No setting differs between the two systems (" + ", ".join(c.name for c in e.config) + ").")
    else:
        out.append("No setup fields in the records. Add `prompt_version`, `model` (or `temperature`, `dataset`, "
                   "`commit`) to each record to see what changed.")
    out.append("")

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
            n_fail = sum(not r.correct for r in q.candidate_runs)
            out.append(f"- signature: `{q.signature}` ({q.typical_runs} of {n_fail} failing runs)")
        if q.baseline_runs or q.candidate_runs:
            out += ["", f"| Run | {e.baseline} | {e.candidate} |", "|---|---|---|"]
            bmap = {r.run: r for r in q.baseline_runs}
            cmap = {r.run: r for r in q.candidate_runs}
            for run in sorted(set(bmap) | set(cmap)):
                out.append(f"| {run} | {_cell(bmap.get(run))} | {_cell(cmap.get(run))} |")
        if q.diff:
            out += ["", "```diff", *q.diff, "```"]
        elif e.has_outputs:
            out += [f"- {e.baseline} (pass): {_clip(q.baseline_output)}",
                    f"- {e.candidate} (fail): {_clip(q.candidate_output)}"]
        out.append("")
    if not e.has_outputs:
        out += ["Add `output` (or `answer`, `response`, `code`) to each record to see the outputs side by side.", ""]
    return "\n".join(out)
