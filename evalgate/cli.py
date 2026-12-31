"""Command line:

    evalgate compare results/*.jsonl --baseline plain-rag --candidate docpilot --html report.html
    evalgate summary results/*.jsonl
    evalgate explain results/*.jsonl --baseline plain-rag --candidate docpilot
    evalgate audit results/*.jsonl --baseline plain-rag --candidate docpilot --html audit.html
    evalgate power --diff 0.04 --discordant 0.10
    evalgate power --questions 24 --discordant 0.10

`compare` exits with 0 on PASS, 1 on FAIL and 3 on INCONCLUSIVE (too few runs to flag a broken
question), so a CI job is blocked unless the gate really passed. 2 means bad input.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from . import audit as audit_mod
from . import explain as explain_mod
from . import stats
from .gate import GateConfig, compare
from .report import html_report, markdown
from .results import group, load_jsonl

EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3}


def _load(paths: list[str]):
    records = [r for p in paths for r in load_jsonl(p)]
    if not records:
        raise ValueError("no results found in " + ", ".join(paths))
    return group(records)


def cmd_compare(a) -> int:
    systems = _load(a.results)
    for name in (a.baseline, a.candidate):
        if name not in systems:
            raise ValueError(f"system {name!r} not found; have: {', '.join(sorted(systems))}")
    cfg = GateConfig(min_drop=a.min_drop, allow_overall_drop=a.allow_drop,
                     alpha=None if a.plain else a.alpha, fdr=a.fdr, seed=a.seed)
    result = compare(systems[a.baseline], systems[a.candidate], cfg)
    md = markdown(result)
    print(md)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.html:
        Path(a.html).write_text(html_report(result), encoding="utf-8")
        print(f"\nHTML report: {a.html}")
    return EXIT[result.verdict]


def cmd_explain(a) -> int:
    records = [r for p in a.results for r in load_jsonl(p)]
    if not records:
        raise ValueError("no results found in " + ", ".join(a.results))
    cfg = GateConfig(min_drop=a.min_drop, alpha=None if a.plain else a.alpha, seed=a.seed)
    e = explain_mod.explain(records, a.baseline, a.candidate, cfg)
    md = explain_mod.markdown(e, max_questions=a.examples)
    print(md)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    return 0  # a diagnosis, not a gate: run `compare` for the exit code


def cmd_audit(a) -> int:
    records = [r for p in a.results for r in load_jsonl(p)]
    if not records:
        raise ValueError("no results found in " + ", ".join(a.results))
    cfg = GateConfig(min_drop=a.min_drop, alpha=a.alpha, seed=a.seed)
    au = audit_mod.audit(records, a.baseline, a.candidate, title=a.title, cfg=cfg, seed=a.seed)
    md = audit_mod.markdown(au)
    print(md)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.html:
        Path(a.html).write_text(audit_mod.html_report(au), encoding="utf-8")
        print(f"HTML report: {a.html}")
    return 0


def cmd_summary(a) -> int:
    systems = _load(a.results)
    print(f"{'system':<24}{'questions':>10}{'runs':>6}{'accuracy':>10}{'95% CI':>18}{'flip rate':>11}")
    for name, s in sorted(systems.items()):
        lo, hi = stats.bootstrap_ci(s, seed=a.seed)
        print(f"{name:<24}{len(s.questions):>10}{len(s.runs):>6}{stats.accuracy(s):>10.1%}"
              f"{f'{lo:.1%} - {hi:.1%}':>18}{stats.flip_rate(s):>11.1%}")
    return 0


def cmd_power(a) -> int:
    if a.questions:
        d = stats.detectable_diff(a.questions, a.discordant, power=a.power)
        if math.isnan(d):
            print(f"With {a.questions} questions and {a.discordant:.0%} disagreement, no gap is reliably detectable.")
        else:
            print(f"With {a.questions} questions and {a.discordant:.0%} of questions getting different verdicts, "
                  f"the smallest gap detectable with {a.power:.0%} power is about {d:.1%}.")
    else:
        if a.diff is None:
            raise ValueError("give --diff (to get questions needed) or --questions (to get the detectable gap)")
        n = stats.questions_needed(a.diff, a.discordant, power=a.power)
        print(f"To detect a {a.diff:.1%} gap when {a.discordant:.0%} of questions get different verdicts, "
              f"you need about {n} questions ({a.power:.0%} power, alpha 0.05).")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalgate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="compare two systems and gate on regressions")
    c.add_argument("results", nargs="+", help="JSONL result files")
    c.add_argument("--baseline", required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--min-drop", type=int, default=2,
                   help="runs a question must newly fail to count as a regression (default 2)")
    c.add_argument("--allow-drop", type=float, default=0.0,
                   help="fail only if accuracy is significantly lower by more than this (default 0)")
    c.add_argument("--alpha", type=float, default=0.05,
                   help="per-question significance for a drop to count (Fisher exact, default 0.05)")
    c.add_argument("--plain", action="store_true",
                   help="gate on every drop of --min-drop runs, with no significance test")
    c.add_argument("--fdr", action="store_true",
                   help="correct for testing many questions (Benjamini-Hochberg); use with 7+ runs")
    c.add_argument("--md", help="write the markdown report here")
    c.add_argument("--html", help="write the HTML report here")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(fn=cmd_compare)

    x = sub.add_parser("explain", help="why the candidate regressed: failure signatures, categories, diffs")
    x.add_argument("results", nargs="+", help="JSONL result files")
    x.add_argument("--baseline", required=True)
    x.add_argument("--candidate", required=True)
    x.add_argument("--min-drop", type=int, default=2)
    x.add_argument("--alpha", type=float, default=0.05)
    x.add_argument("--plain", action="store_true")
    x.add_argument("--examples", type=int, default=5, help="regressed questions to show in full (default 5)")
    x.add_argument("--md", help="write the markdown here")
    x.add_argument("--seed", type=int, default=0)
    x.set_defaults(fn=cmd_explain)

    u = sub.add_parser("audit", help="a full eval audit: findings, recommendations, eval-set health, comparison")
    u.add_argument("results", nargs="+", help="JSONL result files")
    u.add_argument("--baseline")
    u.add_argument("--candidate")
    u.add_argument("--title", default="LLM eval audit")
    u.add_argument("--min-drop", type=int, default=2)
    u.add_argument("--alpha", type=float, default=0.05)
    u.add_argument("--md", help="write the markdown here")
    u.add_argument("--html", help="write the HTML report here")
    u.add_argument("--seed", type=int, default=0)
    u.set_defaults(fn=cmd_audit)

    s = sub.add_parser("summary", help="accuracy, confidence interval and flip rate per system")
    s.add_argument("results", nargs="+")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_summary)

    w = sub.add_parser("power", help="how many questions you need, or the smallest gap you can detect")
    w.add_argument("--diff", type=float, help="accuracy gap to detect, e.g. 0.04")
    w.add_argument("--questions", type=int, help="questions you have")
    w.add_argument("--discordant", type=float, required=True,
                   help="share of questions where the two systems disagree, e.g. 0.10")
    w.add_argument("--power", type=float, default=0.8)
    w.set_defaults(fn=cmd_power)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, OSError) as e:  # never exit 1 here: that code means "regression found"
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
