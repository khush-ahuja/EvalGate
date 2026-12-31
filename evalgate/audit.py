"""A full eval audit: one report a team can act on.

    evalgate audit results/*.jsonl --baseline main --candidate pr --title "Acme support bot" --html audit.html

It reads the same result files as `compare` and covers, in order:

1. Findings and recommendations, written as plain sentences.
2. Systems: accuracy with a bootstrap interval, flip rate, latency, cost.
3. Eval set health: questions every system always fails (often a label or data problem), questions every
   system always passes (little information), flaky questions, and the smallest gap the set can detect.
4. The comparison, if --baseline and --candidate are given: paired difference, sign test, gate verdict,
   questions lost and gained, where the losses concentrate, and the `explain` signatures when the
   records carry error text.

Only the standard library is used.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from datetime import date

from . import stats
from .explain import Explanation, explain
from .gate import GateConfig, GateResult, compare
from .results import Record, SystemResults, group


@dataclass
class SystemRow:
    name: str
    questions: int
    runs: int
    accuracy: float
    ci: tuple[float, float]
    flip_rate: float
    latency_p50: float | None
    latency_p95: float | None
    cost_per_run: float | None


@dataclass
class Health:
    questions: int
    always_fail: list[str]
    always_pass: int
    flaky: dict[str, int]  # system -> questions with mixed outcomes across runs
    detectable: float | None  # smallest gap the set can detect between the compared systems (or the top two)
    discordant: float | None
    needed_for_2pts: int | None


@dataclass
class Comparison:
    gate: GateResult
    lost: list[str]  # questions the candidate passes less often by half the runs or more
    gained: list[str]
    concentration: list[tuple[str, int, int, float]]  # category, lost, total, p
    explanation: Explanation | None


@dataclass
class Audit:
    title: str
    systems: list[SystemRow]
    health: Health
    comparison: Comparison | None
    findings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


def _pctl(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _row(s: SystemResults, seed: int) -> SystemRow:
    runs = len(s.runs)
    return SystemRow(s.name, len(s.questions), runs, stats.accuracy(s), stats.bootstrap_ci(s, seed=seed),
                     stats.flip_rate(s), _pctl(s.latency, 0.5), _pctl(s.latency, 0.95),
                     (sum(s.cost) / (len(s.questions) * runs)) if s.cost else None)


def _concentration(lost: set[str], cats: dict[str, list[str]]) -> list[tuple[str, int, int, float]]:
    if len(cats) < 2 or not lost:
        return []
    n_all = sum(len(v) for v in cats.values())
    k_all = sum(q in lost for v in cats.values() for q in v)
    out = []
    for c, qs in cats.items():
        k = sum(q in lost for q in qs)
        n_rest, k_rest = n_all - len(qs), k_all - k
        p = stats.fisher_one_sided(n_rest - k_rest, n_rest, len(qs) - k, len(qs)) if n_rest else 1.0
        out.append((c, k, len(qs), p))
    return sorted(out, key=lambda x: (x[3], -x[1]))


def audit(records: list[Record], baseline: str | None = None, candidate: str | None = None,
          title: str = "LLM eval audit", cfg: GateConfig | None = None, seed: int = 0) -> Audit:
    cfg = cfg or GateConfig(seed=seed)
    systems = group(records)
    if (baseline is None) != (candidate is None):
        raise ValueError("give both --baseline and --candidate, or neither")
    for name in (baseline, candidate):
        if name is not None and name not in systems:
            raise ValueError(f"system {name!r} not found; have: {', '.join(sorted(systems))}")
    rows = sorted((_row(s, seed) for s in systems.values()), key=lambda r: -r.accuracy)

    shared = set.intersection(*(set(s.questions) for s in systems.values()))
    always_fail = sorted(q for q in shared if all(s.pass_count(q) == 0 for s in systems.values()))
    always_pass = sum(all(s.pass_count(q) == len(s.runs) for s in systems.values()) for q in shared)
    flaky = {s.name: sum(0 < s.pass_count(q) < len(s.runs) for q in s.questions)
             for s in systems.values() if len(s.runs) > 1}

    pair = (systems[baseline], systems[candidate]) if baseline else (
        (systems[rows[0].name], systems[rows[1].name]) if len(rows) > 1 else None)
    detectable = discordant = needed = None
    if pair:
        sign = stats.sign_test(*pair)
        n = len(stats.shared_questions(*pair))
        discordant = (sign.a_better + sign.b_better) / n
        d = stats.detectable_diff(n, max(discordant, 0.01))
        detectable = None if math.isnan(d) else d
        needed = stats.questions_needed(0.02, max(discordant, 0.01))
    health = Health(len(shared), always_fail, always_pass, flaky, detectable, discordant, needed)

    comparison = None
    if baseline:
        b, c = systems[baseline], systems[candidate]
        gate = compare(b, c, cfg)
        qs = stats.shared_questions(b, c)
        lost = [q for q in qs if b.pass_rate(q) - c.pass_rate(q) >= 0.5]
        gained = [q for q in qs if c.pass_rate(q) - b.pass_rate(q) >= 0.5]
        cats: dict[str, list[str]] = {}
        for q in qs:
            cats.setdefault(b.category.get(q) or "uncategorised", []).append(q)
        expl = None
        if gate.regressions:
            expl = explain([r for r in records if r.system in (baseline, candidate)], baseline, candidate, cfg)
        comparison = Comparison(gate, lost, gained, _concentration(set(lost), cats), expl)

    a = Audit(title, rows, health, comparison)
    _write_findings(a)
    return a


def _write_findings(a: Audit) -> None:
    f, r, h = a.findings, a.recommendations, a.health
    runs = {s.runs for s in a.systems}
    if a.comparison:
        g = a.comparison.gate
        lo, hi = g.diff_ci
        verdict = ("significantly worse" if hi < 0 else "significantly better" if lo > 0 else
                   "not distinguishable from the baseline at this sample size")
        f.append(f"`{g.candidate}` scores {g.candidate_acc:.1%} against {g.baseline_acc:.1%} for `{g.baseline}`: "
                 f"{g.diff:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}), {verdict}.")
        lost, gained = len(a.comparison.lost), len(a.comparison.gained)
        if lost or gained:
            f.append(f"The average hides churn: the candidate loses {lost} question(s) and gains {gained} "
                     f"(sign test p = {g.sign.p_value:.3g}).")
        conc = a.comparison.concentration
        cut = 0.05 / max(1, len(conc))  # Bonferroni across the categories tested
        top = [c for c in conc if c[3] < cut]
        if top:
            names = ", ".join(f"`{c[0]}` ({c[1]} of {c[2]} lost, p = {c[3]:.2g})" for c in top[:3])
            f.append(f"Losses concentrate in {names}, significant after correcting for {len(conc)} categories.")
        if a.comparison.explanation and a.comparison.explanation.signatures:
            s = a.comparison.explanation.signatures[0]
            f.append(f"The most common new failure is `{s.text}`, on {s.questions} regressed question(s).")
        if g.blind and max(runs) < 4:
            f.append("With fewer than 4 runs per question, no single question can be flagged as a regression; "
                     "the overall paired test is the only check that can fire.")
    if h.always_fail:
        share = len(h.always_fail) / h.questions
        f.append(f"{len(h.always_fail)} question(s) ({share:.0%}) are failed by every system on every run.")
        r.append(f"Review the {len(h.always_fail)} always-failed question(s) first: when every system misses a "
                 "question, the reference answer, the grader or the retrieval corpus is often the problem.")
    if h.questions and h.always_pass / h.questions > 0.6:
        r.append(f"{h.always_pass / h.questions:.0%} of questions are passed by every system every time; they carry no "
                 "information about differences. Add harder cases from real traffic.")
    for name, n in h.flaky.items():
        if n / h.questions > 0.10:
            r.append(f"`{name}` gives different verdicts across runs on {n} questions ({n / h.questions:.0%}). "
                     "Keep 5 runs per question in CI, or lower the temperature where the product allows it.")
    if max(runs) < 4:
        r.append("Run each question at least 5 times before gating releases on it (or confirm the system is "
                 "deterministic, in which case one run is enough).")
    if h.detectable is not None:
        f.append(f"With {h.questions} questions, the smallest gap this eval set can reliably detect between the "
                 f"compared systems is about {h.detectable:.1%}.")
        if h.detectable > 0.03 and h.needed_for_2pts:
            r.append(f"To detect a 2-point change at the current disagreement rate ({h.discordant:.0%}), the eval set "
                     f"needs about {h.needed_for_2pts:,} questions.")
    r.append("Gate every prompt or model change with `evalgate compare` in CI, and run `evalgate explain` on any "
             "failure before changing the prompt again.")


def _p(x: float | None) -> str:
    return "–" if x is None else f"{x:.1%}"


def _flip(s: SystemRow) -> str:
    return "– (1 run)" if s.runs < 2 else f"{s.flip_rate:.1%}"


def _ms(x: float | None) -> str:
    return "–" if x is None else f"{x * 1000:,.0f} ms"


def markdown(a: Audit) -> str:
    out = [f"# {a.title}", "", f"*EvalGate audit, {date.today().isoformat()}*", "", "## Findings", ""]
    out += [f"- {x}" for x in a.findings] + ["", "## Recommendations", ""]
    out += [f"{i}. {x}" for i, x in enumerate(a.recommendations, 1)] + ["", "## Systems", "",
            "| System | Questions | Runs | Accuracy | 95% CI | Flip rate | Latency p50 | p95 |",
            "|---|---|---|---|---|---|---|---|"]
    for s in a.systems:
        out.append(f"| {s.name} | {s.questions} | {s.runs} | {s.accuracy:.1%} | {s.ci[0]:.1%} – {s.ci[1]:.1%} | "
                   f"{_flip(s)} | {_ms(s.latency_p50)} | {_ms(s.latency_p95)} |")
    h = a.health
    out += ["", "## Eval set health", "",
            f"- Questions shared by all systems: {h.questions}",
            f"- Failed by every system on every run: {len(h.always_fail)}"
            + (f" (e.g. {', '.join(h.always_fail[:5])})" if h.always_fail else ""),
            f"- Passed by every system on every run: {h.always_pass}"]
    out += [f"- Flaky in `{k}`: {v}" for k, v in h.flaky.items()]
    if h.detectable is not None:
        out.append(f"- Smallest detectable gap: {h.detectable:.1%} (disagreement {h.discordant:.0%}, 80% power)")
    c = a.comparison
    if c:
        g = c.gate
        out += ["", f"## `{g.candidate}` vs `{g.baseline}`", "",
                f"- Difference {g.diff:+.1%} (95% CI {g.diff_ci[0]:+.1%} to {g.diff_ci[1]:+.1%}); candidate better on "
                f"{g.sign.b_better}, worse on {g.sign.a_better}, tied on {g.sign.ties}; "
                f"sign test p = {g.sign.p_value:.3g}",
                f"- Gate verdict: {g.verdict}", f"- Questions lost: {len(c.lost)}; gained: {len(c.gained)}"]
        if c.concentration:
            out += ["", "| Category | Lost | Questions | p (more than elsewhere) |", "|---|---|---|---|"]
            out += [f"| {cat} | {k} | {n} | {p:.3g} |" for cat, k, n, p in c.concentration[:8]]
        if c.explanation and c.explanation.signatures:
            out += ["", "| Failure signature | Regressed questions | New |", "|---|---|---|"]
            out += [f"| `{s.text}` | {s.questions} | {'yes' if not s.in_baseline else 'no'} |"
                    for s in c.explanation.signatures[:6]]
    return "\n".join(out) + "\n"


def html_report(a: Audit) -> str:
    e = html.escape

    def md_inline(s: str) -> str:
        parts = e(s).split("`")
        return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))

    sys_rows = "".join(
        f"<tr><td><b>{e(s.name)}</b></td><td>{s.questions}</td><td>{s.runs}</td><td>{s.accuracy:.1%}</td>"
        f"<td>{s.ci[0]:.1%} – {s.ci[1]:.1%}<div class='bar'><div class='ci' style='left:{s.ci[0]*100:.1f}%;"
        f"width:{max(0.4,(s.ci[1]-s.ci[0])*100):.1f}%'></div></div></td><td>{_flip(s)}</td>"
        f"<td>{_ms(s.latency_p50)}</td><td>{_ms(s.latency_p95)}</td></tr>" for s in a.systems)
    h = a.health
    health = (f"<div class='kpis'><div><b>{h.questions}</b><span>questions</span></div>"
              f"<div><b>{len(h.always_fail)}</b><span>failed by every system</span></div>"
              f"<div><b>{h.always_pass}</b><span>passed by every system</span></div>"
              + (f"<div><b>{h.detectable:.1%}</b><span>smallest detectable gap</span></div>"
                 if h.detectable is not None else "") + "</div>")
    if h.flaky:
        health += "<p>" + "; ".join(f"Flaky in <code>{e(k)}</code>: {v}" for k, v in h.flaky.items()) + "</p>"
    if h.always_fail:
        health += f"<p class='note'>Always failed, first {min(10, len(h.always_fail))}: " + ", ".join(
            f"<code>{e(q)}</code>" for q in h.always_fail[:10]) + "</p>"
    comp = ""
    c = a.comparison
    if c:
        g = c.gate
        badge = {"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "inc"}[g.verdict]
        comp = (f"<h2><code>{e(g.candidate)}</code> vs <code>{e(g.baseline)}</code> "
                f"<span class='badge {badge}'>gate: {g.verdict}</span></h2>"
                f"<p><b>{g.diff:+.1%}</b> (95% CI {g.diff_ci[0]:+.1%} to {g.diff_ci[1]:+.1%}). Better on "
                f"{g.sign.b_better}, worse on {g.sign.a_better}, tied on {g.sign.ties}; sign test p = "
                f"{g.sign.p_value:.3g}. Questions lost: {len(c.lost)}, gained: {len(c.gained)}.</p>")
        if c.concentration:
            comp += ("<h3>Where the losses concentrate</h3><table><tr><th>Category</th><th>Lost</th>"
                     "<th>Questions</th><th>Share</th><th>p</th></tr>" + "".join(
                         f"<tr><td>{e(cat)}</td><td>{k}</td><td>{n}</td><td>{k/n:.0%}</td><td>{p:.3g}</td></tr>"
                         for cat, k, n, p in c.concentration[:8]) + "</table>")
        if c.explanation and c.explanation.signatures:
            comp += ("<h3>Failure signatures</h3><table><tr><th>Signature</th><th>Regressed questions</th>"
                     "<th>New</th></tr>" + "".join(
                         f"<tr><td><code>{e(s.text)}</code></td><td>{s.questions}</td>"
                         f"<td>{'yes' if not s.in_baseline else 'no'}</td></tr>"
                         for s in c.explanation.signatures[:6]) + "</table>")
    findings = "".join(f"<li>{md_inline(x)}</li>" for x in a.findings)
    recs = "".join(f"<li>{md_inline(x)}</li>" for x in a.recommendations)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(a.title)}</title><style>{_CSS}</style></head><body><main>
<header><div class="kicker">EvalGate audit · {date.today().isoformat()}</div><h1>{e(a.title)}</h1></header>
<section class="card"><h2>Findings</h2><ul>{findings}</ul></section>
<section class="card"><h2>Recommendations</h2><ol>{recs}</ol></section>
<section><h2>Systems</h2><table><tr><th>System</th><th>Questions</th><th>Runs</th><th>Accuracy</th><th>95% CI</th>
<th>Flip rate</th><th>Latency p50</th><th>p95</th></tr>{sys_rows}</table>
<p class="note">Intervals resample questions with their runs kept together. Flip rate is the share of questions whose
verdict changes between runs.</p></section>
<section><h2>Eval set health</h2>{health}</section>
<section>{comp}</section>
<footer>Generated by <a href="https://github.com/khush-ahuja/EvalGate">EvalGate</a>, open source.</footer>
</main></body></html>
"""


_CSS = """
:root{--ink:#1d1d1f;--muted:#6b6b70;--line:#e4e4e7;--bg:#fafaf9;--acc:#2f5fd0;--bad:#c2410c;--ok:#15803d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 24px 64px}
.kicker{color:var(--muted);font-size:13px;letter-spacing:.04em;text-transform:uppercase}
h1{font-size:30px;margin:6px 0 24px}h2{font-size:19px;margin:32px 0 12px}h3{font-size:15px;margin:20px 0 8px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:4px 22px 14px;margin:14px 0}
li{margin:6px 0}code{background:#f1f1f3;border-radius:4px;padding:1px 5px;font-size:13px}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid var(--line);border-radius:8px;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}
.bar{position:relative;height:5px;background:#eee;border-radius:3px;margin-top:5px}
.ci{position:absolute;top:0;height:5px;background:var(--acc);border-radius:3px;opacity:.65}
.kpis{display:flex;flex-wrap:wrap;gap:12px}.kpis div{background:#fff;border:1px solid var(--line);border-radius:10px;
padding:12px 16px;min-width:150px}.kpis b{display:block;font-size:22px}.kpis span{color:var(--muted);font-size:13px}
.badge{font-size:12px;border-radius:999px;padding:3px 10px;margin-left:8px;vertical-align:middle;color:#fff}
.pass{background:var(--ok)}.fail{background:var(--bad)}.inc{background:#a16207}
.note{color:var(--muted);font-size:13px}footer{margin-top:40px;color:var(--muted);font-size:13px}
a{color:var(--acc)}
"""
