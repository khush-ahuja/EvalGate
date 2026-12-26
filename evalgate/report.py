"""Markdown (for CI logs and PR comments) and standalone HTML reports."""

from __future__ import annotations

import html
import math

from .gate import GateResult


def _pct(x: float) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:.1%}"


def _resolution(r: GateResult) -> str:
    """How large a gap this comparison could reliably detect (paired test, 80% power)."""
    if r.detectable is None or math.isnan(r.detectable):
        return (f"with {r.n_questions} questions and this little disagreement between the systems, "
                "no gap is reliably detectable, so a tie here says little: add questions to settle it.")
    gap = _pct(r.detectable)
    return f"with {r.n_questions} questions, gaps smaller than about {gap} can't be told apart from noise."


def _verdict(r: GateResult) -> str:
    return r.verdict


def _blind(r: GateResult) -> str:
    return (f"Too few runs for the per-question gate: with {r.baseline_runs} baseline and {r.candidate_runs} candidate "
            "run(s), even a question that went from always right to always wrong would not be flagged. "
            "Run each question more times (5 or more is a good default) before trusting a pass.")


def markdown(r: GateResult) -> str:
    lines = [
        f"## EvalGate: {r.candidate} vs {r.baseline} - **{_verdict(r)}**",
        "",
        f"{r.n_questions} questions · baseline {r.baseline_runs} run(s) · candidate {r.candidate_runs} run(s)",
        "",
        "| | Accuracy | 95% CI | Flip rate |",
        "|---|---|---|---|",
        f"| {r.baseline} (baseline) | {_pct(r.baseline_acc)} "
        f"| {_pct(r.baseline_ci[0])} - {_pct(r.baseline_ci[1])} | {_pct(r.baseline_flip_rate)} |",
        f"| {r.candidate} (candidate) | {_pct(r.candidate_acc)} "
        f"| {_pct(r.candidate_ci[0])} - {_pct(r.candidate_ci[1])} | {_pct(r.candidate_flip_rate)} |",
        "",
        f"**Difference:** {r.diff:+.1%} (95% CI {r.diff_ci[0]:+.1%} to {r.diff_ci[1]:+.1%}); "
        f"candidate better on {r.sign.b_better}, worse on {r.sign.a_better}, tied on {r.sign.ties} questions; "
        f"sign test p = {r.sign.p_value:.3f}.",
        "",
        f"**Resolution:** {_resolution(r)}",
        "",
    ]
    if len(r.by_category) > 1:
        lines += ["| Category | Questions | Baseline | Candidate |", "|---|---|---|---|"]
        lines += [f"| {c} | {n} | {_pct(a)} | {_pct(b)} |" for c, (n, a, b) in r.by_category.items()]
        lines.append("")
    if r.blind:
        lines += [f"**Warning:** {_blind(r)}", ""]
    if r.reasons:
        lines += ["### Why it failed", *[f"- {x}" for x in r.reasons], ""]
    for title, items in (("Regressions", r.regressions),
                         ("Drops within run-to-run noise (not gated)", r.noisy_drops),
                         ("Improvements", r.improvements)):
        if items:
            lines += [f"### {title}", "", "| Question | Category | Baseline | Candidate |", "|---|---|---|---|"]
            lines += [f"| {c.question_id} | {c.category or ''} | {c.baseline_pass}/{c.baseline_runs} "
                      f"| {c.candidate_pass}/{c.candidate_runs} |" for c in items]
            lines.append("")
    return "\n".join(lines)


_CSS = """
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:880px;margin:40px auto;padding:0 20px;
color:#1d1d1f;background:#fbfbfa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px}
.meta{color:#6b6b6b;margin-bottom:24px}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-weight:600;font-size:13px;margin-left:8px}
.pass{background:#e3f4e8;color:#17663a}.fail{background:#fbe5e3;color:#a1261b}
.inconclusive{background:#fbf0d9;color:#7a5200}
table{border-collapse:collapse;width:100%;margin:8px 0}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #e6e6e3;font-variant-numeric:tabular-nums}
th{font-weight:600;color:#555;font-size:13px}
.bar{position:relative;height:22px;background:#f0f0ed;border-radius:4px;margin:6px 0 2px}
.ci{position:absolute;top:0;bottom:0;border-radius:4px;opacity:.35}
.pt{position:absolute;top:-3px;width:3px;height:28px;border-radius:2px}
.b{background:#7a7a7a}.c{background:#2f5bd3}
.note{color:#6b6b6b;font-size:13px}
ul{padding-left:20px}
"""


def html_report(r: GateResult) -> str:
    e = html.escape

    def bar(acc: float, ci: tuple[float, float], cls: str) -> str:
        return (f'<div class="bar"><div class="ci {cls}" style="left:{ci[0]*100:.1f}%;width:{(ci[1]-ci[0])*100:.1f}%">'
                f'</div><div class="pt {cls}" style="left:calc({acc*100:.1f}% - 1px)"></div></div>')

    rows = []
    for name, role, acc, ci, flip, cls in (
        (r.baseline, "baseline", r.baseline_acc, r.baseline_ci, r.baseline_flip_rate, "b"),
        (r.candidate, "candidate", r.candidate_acc, r.candidate_ci, r.candidate_flip_rate, "c"),
    ):
        rows.append(f"<tr><td><b>{e(name)}</b> <span class='note'>{role}</span>{bar(acc, ci, cls)}</td>"
                    f"<td>{_pct(acc)}</td><td>{_pct(ci[0])} - {_pct(ci[1])}</td><td>{_pct(flip)}</td></tr>")

    cat_html = ""
    if len(r.by_category) > 1:
        cat_html = ("<h2>By category</h2><table><tr><th>Category</th><th>Questions</th><th>Baseline</th>"
                    "<th>Candidate</th></tr>"
                    + "".join(f"<tr><td>{e(c)}</td><td>{n}</td><td>{_pct(a)}</td><td>{_pct(b)}</td></tr>"
                              for c, (n, a, b) in r.by_category.items())
                    + "</table>")

    def changes(title: str, items) -> str:
        if not items:
            return ""
        return (f"<h2>{title}</h2><table><tr><th>Question</th><th>Category</th><th>Baseline</th>"
                "<th>Candidate</th></tr>"
                + "".join(f"<tr><td>{e(c.question_id)}</td><td>{e(c.category or '')}</td>"
                          f"<td>{c.baseline_pass}/{c.baseline_runs}</td><td>{c.candidate_pass}/{c.candidate_runs}</td></tr>"
                          for c in items)
                + "</table>")

    reasons = ("<h2>Why it failed</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in r.reasons) + "</ul>"
               if r.reasons else "")
    if r.blind:
        reasons = f"<h2>Too few runs</h2><p>{e(_blind(r))}</p>" + reasons
    verdict = _verdict(r)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EvalGate: {e(r.candidate)} vs {e(r.baseline)}</title><style>{_CSS}</style></head><body>
<h1>{e(r.candidate)} vs {e(r.baseline)}<span class="badge {verdict.lower()}">{verdict}</span></h1>
<div class="meta">{r.n_questions} questions · baseline {r.baseline_runs} run(s) ·
candidate {r.candidate_runs} run(s)</div>
<table><tr><th>System</th><th>Accuracy</th><th>95% CI</th><th>Flip rate</th></tr>{''.join(rows)}</table>
<p class="note">Bars show accuracy (line) and its 95% bootstrap interval (shaded), resampling questions.
Flip rate is the share of questions whose verdict changes between runs.</p>
<h2>Difference</h2>
<p><b>{r.diff:+.1%}</b> (95% CI {r.diff_ci[0]:+.1%} to {r.diff_ci[1]:+.1%}). Candidate better on {r.sign.b_better},
worse on {r.sign.a_better}, tied on {r.sign.ties} questions; sign test p = {r.sign.p_value:.3f}.</p>
<p class="note">Resolution: {e(_resolution(r))} (Paired test, 80% power.)</p>
{reasons}{cat_html}{changes('Regressions', r.regressions)}
{changes('Drops within run-to-run noise (not gated)', r.noisy_drops)}{changes('Improvements', r.improvements)}
</body></html>
"""
