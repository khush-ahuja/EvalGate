import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evalgate import GateConfig, compare, group, load_jsonl, min_runs, run_suite, stats, write_jsonl
from evalgate.cli import main
from evalgate.report import markdown
from evalgate.results import Record


def recs(system, table, category=None):
    """table: {question_id: [run0_correct, run1_correct, ...]}"""
    return [Record(system, run, q, ok, category=(category or {}).get(q))
            for q, outcomes in table.items() for run, ok in enumerate(outcomes)]


def systems(**tables):
    return group([r for name, t in tables.items() for r in recs(name, t)])


# --- loading -------------------------------------------------------------------------------------

def test_jsonl_round_trip(tmp_path):
    rs = [Record("a", 0, "q1", True, "answerable", 1.5, 0.001, {"note": "x"}), Record("a", 0, "q2", False)]
    p = tmp_path / "r.jsonl"
    write_jsonl(rs, p)
    assert load_jsonl(p) == rs


def test_load_reports_file_and_line(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"system":"a","run":0,"question_id":"q1","correct":true}\n{"system":"a","run":0}\n')
    with pytest.raises(ValueError, match=r"r\.jsonl:2: .*missing"):
        load_jsonl(p)


@pytest.mark.parametrize("value,expected", [(True, True), (0, False), ("yes", True), ("False", False)])
def test_correct_accepts_common_encodings(value, expected):
    assert Record.from_dict({"system": "a", "run": 0, "question_id": "q", "correct": value}).correct is expected


def test_rejects_unreadable_correct():
    with pytest.raises(ValueError):
        Record.from_dict({"system": "a", "run": 0, "question_id": "q", "correct": "maybe"})


def test_rejects_duplicates_and_missing_runs():
    with pytest.raises(ValueError, match="duplicate"):
        group([Record("a", 0, "q1", True), Record("a", 0, "q1", False)])
    with pytest.raises(ValueError, match="missing some runs"):
        group([Record("a", 0, "q1", True), Record("a", 1, "q1", True), Record("a", 0, "q2", True)])


# --- statistics ----------------------------------------------------------------------------------

def test_accuracy_weights_questions_equally():
    s = systems(a={"q1": [1, 1, 1, 1], "q2": [0, 0, 0, 0]})["a"]
    assert stats.accuracy(s) == 0.5


def test_flip_rate_counts_unstable_questions():
    s = systems(a={"q1": [1, 1, 1], "q2": [1, 0, 1], "q3": [0, 0, 0], "q4": [0, 1, 0]})["a"]
    assert stats.flip_rate(s) == 0.5
    assert stats.flip_rate(systems(a={"q1": [1]})["a"]) == 0.0


def test_bootstrap_ci_brackets_accuracy_and_is_reproducible():
    s = systems(a={f"q{i}": [i % 3 != 0] for i in range(60)})["a"]
    lo, hi = stats.bootstrap_ci(s, seed=1)
    assert lo < stats.accuracy(s) < hi
    assert (lo, hi) == stats.bootstrap_ci(s, seed=1)
    assert stats.bootstrap_ci(systems(a={"q1": [1], "q2": [1]})["a"]) == (1.0, 1.0)


def test_sign_test_is_mcnemar_exact_for_single_runs():
    # b wins q0, a wins q1-q6, both right elsewhere: two-sided p = 2 * (1 + 7) / 128 = 0.125
    a = {f"q{i}": [i != 0] for i in range(20)}
    b = {f"q{i}": [not 1 <= i <= 6] for i in range(20)}
    ss = systems(a=a, b=b)
    t = stats.sign_test(ss["a"], ss["b"])
    assert (t.b_better, t.a_better, t.ties) == (1, 6, 13)
    assert t.p_value == pytest.approx(0.125)


def test_sign_test_with_no_disagreements():
    ss = systems(a={"q1": [1], "q2": [0]}, b={"q1": [1], "q2": [0]})
    assert stats.sign_test(ss["a"], ss["b"]).p_value == 1.0


def test_questions_needed_matches_connor_formula_and_inverts():
    n = stats.questions_needed(0.05, 0.10)
    za, zb = 1.959964, 0.841621
    expected = math.ceil((za * math.sqrt(0.10) + zb * math.sqrt(0.10 - 0.0025)) ** 2 / 0.0025)
    assert n == expected
    assert stats.detectable_diff(n, 0.10) == pytest.approx(0.05, abs=0.002)
    assert stats.questions_needed(0.02, 0.10) > n  # smaller gaps need more questions


def test_questions_needed_validates_inputs():
    with pytest.raises(ValueError):
        stats.questions_needed(0.2, 0.1)  # gap can't exceed the disagreement rate
    assert math.isnan(stats.detectable_diff(5, 0.1))


# --- gate ----------------------------------------------------------------------------------------

def test_gate_flags_clear_regression_but_not_one_run_drop():
    base = {"q1": [1, 1, 1, 1, 1], "q2": [1, 1, 1, 1, 1], "q3": [0, 0, 0, 0, 0]}
    cand = {"q1": [1, 0, 0, 0, 0], "q2": [1, 1, 1, 1, 0], "q3": [0, 0, 0, 0, 0]}
    ss = systems(base=base, cand=cand)
    r = compare(ss["base"], ss["cand"])
    assert [c.question_id for c in r.regressions] == ["q1"]  # q2 dropped by one run: noise
    assert not r.passed and "q1" in r.reasons[0]
    assert r.regressions[0].p_value == pytest.approx(5 / 210)  # 5/5 -> 1/5: one-sided Fisher exact


def test_fisher_one_sided_known_values():
    assert stats.fisher_one_sided(5, 5, 0, 5) == pytest.approx(1 / 252)
    assert stats.fisher_one_sided(5, 5, 3, 5) == pytest.approx(56 / 252)
    assert stats.fisher_one_sided(2, 5, 5, 5) == 1.0


def test_gate_passes_when_only_noise():
    base = {f"q{i}": [1, 1, 1, 1, 0] for i in range(30)}
    cand = {f"q{i}": [1, 1, 1, 0, 1] for i in range(30)}
    ss = systems(base=base, cand=cand)
    r = compare(ss["base"], ss["cand"])
    assert r.passed and r.diff == 0 and r.regressions == []


def test_gate_fails_on_significant_overall_drop_without_single_regressions():
    # 40 questions each lose exactly one run: no per-question regression, but clearly worse overall
    base = {f"q{i}": [1, 1, 1, 1, 1] for i in range(40)}
    cand = {f"q{i}": [1, 1, 1, 1, 0] for i in range(40)}
    ss = systems(base=base, cand=cand)
    r = compare(ss["base"], ss["cand"])
    assert r.regressions == [] and not r.passed
    assert "significantly lower" in r.reasons[0]
    assert compare(ss["base"], ss["cand"], GateConfig(allow_overall_drop=0.25)).passed


def test_drops_within_noise_are_reported_but_not_gated():
    base = {"q1": [1, 1, 1, 0, 0], "q2": [1, 1, 1, 1, 1]}
    cand = {"q1": [1, 0, 0, 0, 0], "q2": [1, 1, 1, 1, 1]}
    ss = systems(base=base, cand=cand)
    r = compare(ss["base"], ss["cand"])
    assert r.passed and r.regressions == [] and [c.question_id for c in r.noisy_drops] == ["q1"]
    strict = compare(ss["base"], ss["cand"], GateConfig(alpha=None))
    assert not strict.passed and [c.question_id for c in strict.regressions] == ["q1"]


def test_gate_handles_different_run_counts_and_categories():
    rs = recs("base", {"q1": [1], "q2": [1]}, {"q1": "answerable", "q2": "unanswerable"})
    rs += recs("cand", {"q1": [1, 1, 1, 1, 1], "q2": [0, 0, 1, 1, 1]})
    ss = group(rs)
    r = compare(ss["base"], ss["cand"], GateConfig(alpha=None))
    assert [c.question_id for c in r.regressions] == ["q2"]
    assert set(r.by_category) == {"answerable", "unanswerable"}


def test_gate_only_uses_shared_questions():
    ss = systems(base={"q1": [1], "q2": [1]}, cand={"q2": [1], "q3": [0]})
    assert compare(ss["base"], ss["cand"]).n_questions == 1
    with pytest.raises(ValueError, match="no questions in common"):
        compare(*systems(base={"q1": [1]}, cand={"q2": [1]}).values())


# --- runner --------------------------------------------------------------------------------------

def test_run_suite_records_every_run_and_survives_errors():
    calls = {"n": 0}

    def answer(q):
        calls["n"] += 1
        if q["id"] == "boom":
            raise TimeoutError("upstream timeout")
        return q["gold"]

    qs = [{"id": "ok", "gold": "4", "category": "math"}, {"id": "boom", "gold": "x"}]
    rs = run_suite("sys", answer, lambda q, a: a == q["gold"], qs, runs=3)
    assert len(rs) == 6 and calls["n"] == 6
    assert all(r.correct for r in rs if r.question_id == "ok")
    failed = [r for r in rs if r.question_id == "boom"]
    assert not any(r.correct for r in failed) and "TimeoutError" in failed[0].extra["error"]


def test_run_suite_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        run_suite("s", lambda q: 1, lambda q, a: True, [{"id": 1}, {"id": 1}])


# --- CLI -----------------------------------------------------------------------------------------

def _write(tmp_path, name, rs):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return str(p)


def test_cli_compare_exit_codes_and_reports(tmp_path, capsys):
    base = [{"system": "base", "run": k, "question_id": f"q{i}", "correct": True} for i in range(5) for k in range(5)]
    worse = [{"system": "cand", "run": k, "question_id": f"q{i}", "correct": not (i == 0 and k < 4)}
             for i in range(5) for k in range(5)]
    f1, f2 = _write(tmp_path, "b.jsonl", base), _write(tmp_path, "c.jsonl", worse)
    html = tmp_path / "r.html"
    md = tmp_path / "r.md"
    code = main(["compare", f1, f2, "--baseline", "base", "--candidate", "cand", "--html", str(html), "--md", str(md)])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out
    assert "<!DOCTYPE html>" in html.read_text() and "q0" in html.read_text()
    assert "Regressions" in md.read_text()
    assert main(["compare", f1, "--baseline", "base", "--candidate", "base"]) == 0


def test_cli_unknown_system_and_power(capsys):
    assert main(["power", "--diff", "0.05", "--discordant", "0.1"]) == 0
    assert "questions" in capsys.readouterr().out
    assert main(["power", "--questions", "24", "--discordant", "0.125"]) == 0
    assert "no gap is reliably detectable" in capsys.readouterr().out
    assert main(["power", "--questions", "400", "--discordant", "0.125"]) == 0
    assert "smallest gap" in capsys.readouterr().out


def test_report_explains_when_no_gap_is_detectable():
    from evalgate.report import html_report, markdown

    tiny = {f"q{i}": [1, 1] for i in range(5)}
    ss = systems(base=tiny, cand=dict(tiny, q0=[0, 0]))
    r = compare(ss["base"], ss["cand"])
    assert math.isnan(r.detectable)
    assert "n/a" not in markdown(r).split("Resolution:")[1].splitlines()[0]
    assert "no gap is reliably detectable" in markdown(r)
    assert "no gap is reliably detectable" in html_report(r)


def _broken_pair(runs, n=60, broken=3):
    base = [Record("base", r, f"q{i}", True) for r in range(runs) for i in range(n)]
    cand = [Record("cand", r, f"q{i}", i >= broken) for r in range(runs) for i in range(n)]
    return base, cand


@pytest.mark.parametrize("runs,verdict", [(1, "INCONCLUSIVE"), (3, "INCONCLUSIVE"), (4, "FAIL"), (5, "FAIL")])
def test_too_few_runs_is_inconclusive_not_a_pass(runs, verdict):
    base, cand = _broken_pair(runs)
    ss = group(base + cand)
    r = compare(ss["base"], ss["cand"])
    assert r.verdict == verdict and not r.passed
    assert ("Too few runs" in markdown(r)) == (verdict == "INCONCLUSIVE")


def test_min_runs_depends_on_the_configuration():
    assert min_runs() == 4
    assert min_runs(GateConfig(alpha=None)) == 2
    assert min_runs(GateConfig(alpha=0.01)) == 5


def test_cli_exit_code_for_inconclusive(tmp_path):
    base, cand = _broken_pair(3)
    path = tmp_path / "r.jsonl"
    write_jsonl(base + cand, path)
    html_out = tmp_path / "r.html"
    assert main(["compare", str(path), "--baseline", "base", "--candidate", "cand", "--html", str(html_out)]) == 3
    assert "INCONCLUSIVE" in html_out.read_text()


def test_fdr_needs_more_runs_and_flags_only_the_broken_questions():
    assert min_runs(GateConfig(fdr=True), n_questions=60) > min_runs()
    base, cand = _broken_pair(5)
    ss = group(base + cand)
    # 5 runs: 3 broken of 60 have p = 0.004, which misses the Benjamini-Hochberg cut-off of 3/60 * 0.05
    r5 = compare(ss["base"], ss["cand"], GateConfig(fdr=True))
    assert r5.verdict == "INCONCLUSIVE" and len(r5.noisy_drops) == 3
    base, cand = _broken_pair(10)
    ss = group(base + cand)
    r10 = compare(ss["base"], ss["cand"], GateConfig(fdr=True))
    assert {c.question_id for c in r10.regressions} == {"q0", "q1", "q2"}


# --- exit codes and the GitHub Action --------------------------------------

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "results"


@pytest.mark.parametrize("argv", [
    ["compare", str(EXAMPLES / "baseline.jsonl"), "--baseline", "baseline", "--candidate", "typo"],
    ["compare", "no/such/file.jsonl", "--baseline", "a", "--candidate", "b"],
    ["power", "--discordant", "0.1"],
])
def test_bad_input_exits_2_not_1(argv, capsys):
    assert main(argv) == 2  # 1 would tell CI that a regression was found
    assert "error:" in capsys.readouterr().err


def run_action(tmp_path, candidate, results=None, **env):
    out, summary = tmp_path / "out", tmp_path / "summary"
    out.touch(), summary.touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "evalgate"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m evalgate.cli "$@"\n')
    exe.chmod(0o755)
    root = Path(__file__).resolve().parent.parent
    full = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PYTHONPATH": str(root),
            "GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary), "RUNNER_TEMP": str(tmp_path),
            "RESULTS": results or f"{EXAMPLES}/*.jsonl", "BASELINE": "baseline", "CANDIDATE": candidate,
            "ARGS": "", **env}
    p = subprocess.run(["bash", str(root / "scripts" / "action.sh")], env=full, capture_output=True, text=True,
                       cwd=tmp_path)
    return p, out.read_text(), summary.read_text()


@pytest.mark.parametrize("candidate, code, verdict", [
    ("same", 0, "PASS"), ("regressed", 1, "FAIL"), ("typo", 2, "ERROR"),
    ("$(touch pwned); `touch pwned`", 2, "ERROR"),
])
def test_action_sets_the_verdict_and_never_runs_its_inputs(tmp_path, candidate, code, verdict):
    p, out, summary = run_action(tmp_path, candidate)
    assert p.returncode == code and f"verdict={verdict}\n" in out
    assert ("EvalGate:" in summary) == (verdict != "ERROR")
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("mode, code", [("fail", 3), ("warn", 0)])
def test_action_can_warn_when_inconclusive(tmp_path, mode, code):
    rows = [{"system": s, "run": r, "question_id": f"q{i}", "correct": True}
            for s in ("baseline", "v2") for r in range(2) for i in range(5)]
    f = tmp_path / "few.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    p, out, _ = run_action(tmp_path, "v2", results=str(f), ON_INCONCLUSIVE=mode)
    assert p.returncode == code and "verdict=INCONCLUSIVE\n" in out
    assert ("::warning" in p.stdout) == (mode == "warn")


# --- explain -----------------------------------------------------------------------------------------

def _rec(system, run, q, correct, cat=None, **extra):
    from evalgate.results import Record
    return Record.from_dict({"system": system, "run": run, "question_id": q, "correct": correct,
                             **({"category": cat} if cat else {}), **extra})


def test_signature_normalises_numbers_paths_and_quotes():
    from evalgate.explain import signature
    a = signature('  File "/tmp/a1/sol.py", line 3\nSyntaxError: invalid syntax')
    b = signature('  File "/tmp/zz9/sol.py", line 17\nSyntaxError: invalid syntax')
    assert a == b == "SyntaxError: invalid syntax"
    assert signature("KeyError: 'user_42'") == signature("KeyError: 'id'") == "KeyError: '…'"
    assert signature("expected 3 got 4") == "expected N got N"
    assert signature("") is None and signature(None) is None


def test_explain_finds_one_cause_behind_many_regressions():
    from evalgate.explain import explain, markdown
    recs = []
    for i in range(12):
        q, cat = f"q{i}", "a" if i < 6 else "b"
        for run in range(5):
            recs.append(_rec("base", run, q, True, cat, output="def f(): return 1", tokens=100))
            broken = i < 5  # only category a breaks
            recs.append(_rec("cand", run, q, not broken, cat,
                             output="Looks right." if broken else "def f(): return 1",
                             error=f"line {run}\nSyntaxError: invalid syntax" if broken else "", tokens=300))
    e = explain(recs, "base", "cand")
    assert len(e.regressions) == 5
    top = e.signatures[0]
    assert top.text == "SyntaxError: invalid syntax" and top.questions == 5 and not top.in_baseline
    assert e.categories[0].category == "a" and e.categories[0].p_value < 0.05
    assert e.shifts[0].name == "tokens" and abs(e.shifts[0].ratio - 3.0) < 1e-9
    md = markdown(e)
    assert "likely one cause" in md and "+Looks right." in md


def test_explain_without_regressions_says_so():
    from evalgate.explain import explain, markdown
    recs = [_rec(s, r, f"q{i}", True) for s in ("base", "cand") for r in range(5) for i in range(4)]
    assert "Nothing to explain" in markdown(explain(recs, "base", "cand"))


def test_explain_cli_exit_codes(tmp_path, capsys):
    import json

    from evalgate.cli import main
    p = tmp_path / "r.jsonl"
    rows = [{"system": s, "run": r, "question_id": f"q{i}", "correct": not (s == "cand" and i == 0),
             "error": "AssertionError" if (s == "cand" and i == 0) else ""}
            for s in ("base", "cand") for r in range(5) for i in range(4)]
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert main(["explain", str(p), "--baseline", "base", "--candidate", "cand"]) == 0
    assert "AssertionError" in capsys.readouterr().out
    assert main(["explain", str(p), "--baseline", "base", "--candidate", "nope"]) == 2


def test_explain_shows_what_changed_first():
    from evalgate.explain import explain, markdown
    recs = []
    for i in range(8):
        for run in range(5):
            broken = i < 4
            recs.append(_rec("base", run, f"q{i}", True, model="m-1", prompt_version="v3", temperature=0.7,
                             expected="A"))
            recs.append(_rec("cand", run, f"q{i}", not broken, model="m-1", prompt_version="v4",
                             temperature=0.7, expected="B" if i == 0 else "A"))
    e = explain(recs, "base", "cand")
    assert [c.name for c in e.config_changes] == ["prompt_version"]
    assert e.data_changes[0].name == "expected" and e.data_changes[0].questions == 1
    assert all(m.name != "temperature" for m in e.shifts)  # a setting, not a metric
    md = markdown(e)
    assert md.index("### What changed") < md.index("### Failure signatures")
    assert "| prompt_version | `v3` | `v4` |" in md and "Unchanged: model, temperature." in md
    assert "Test data changed" in md and "q0" in md


def test_explain_shows_every_run_and_the_typical_failure():
    from evalgate.explain import explain, markdown
    recs = []
    for i in range(6):
        for run in range(5):
            recs.append(_rec("base", run, f"q{i}", True, output="good"))
            if i < 4:  # run 0 is an unlucky timeout; runs 1-4 share the real cause
                err, out = ("TimeoutError", "slow") if run == 0 else ("KeyError: 'x'", "bad")
                recs.append(_rec("cand", run, f"q{i}", False, output=out, error=err))
            else:
                recs.append(_rec("cand", run, f"q{i}", True, output="good"))
    e = explain(recs, "base", "cand")
    q = e.regressions[0]
    assert len(q.baseline_runs) == 5 and len(q.candidate_runs) == 5
    assert q.signature == "KeyError: '…'" and q.typical_runs == 4 and q.candidate_output == "bad"
    md = markdown(e)
    assert "(4 of 5 failing runs)" in md
    assert "| 0 | pass | fail: `TimeoutError` |" in md and "| 1 | pass | fail: `KeyError: '…'` |" in md


def test_explain_without_setup_fields_says_how_to_add_them():
    from evalgate.explain import explain, markdown
    recs = [_rec(s, r, f"q{i}", not (s == "cand" and i < 3)) for s in ("base", "cand") for r in range(5)
            for i in range(6)]
    assert "Add `prompt_version`, `model`" in markdown(explain(recs, "base", "cand"))


# --- audit -------------------------------------------------------------------------------------------

def test_audit_findings_and_health():
    from evalgate.audit import audit, html_report, markdown
    recs = []
    for i in range(40):
        q, cat = f"q{i}", "hard" if i < 10 else "easy"
        for run in range(5):
            recs.append(_rec("base", run, q, i >= 4, cat))  # q0-q3 failed by base always
            broken = i < 10 and i >= 4  # candidate loses q4-q9, all in "hard"
            recs.append(_rec("cand", run, q, i >= 4 and not broken, cat,
                             error="ValueError: bad" if broken else ""))
    a = audit(recs, "base", "cand", title="T")
    assert a.health.always_fail == ["q0", "q1", "q2", "q3"]
    assert a.comparison.lost == [f"q{i}" for i in range(4, 10)] and not a.comparison.gained
    assert a.comparison.gate.verdict == "FAIL"
    text = " ".join(a.findings)
    assert "significantly worse" in text and "`hard`" in text and "ValueError: bad" in text
    assert any("always-failed" in r for r in a.recommendations)
    md, page = markdown(a), html_report(a)
    assert "# T" in md and "<html" in page and "gate: FAIL" in page


def test_audit_single_run_is_flagged_and_needs_both_systems():
    from evalgate.audit import audit, markdown
    recs = [_rec(s, 0, f"q{i}", (i % 3 != 0) if s == "a" else (i % 2 == 0)) for s in ("a", "b") for i in range(30)]
    a = audit(recs, "a", "b")
    assert any("fewer than 4 runs" in f for f in a.findings)
    assert "– (1 run)" in markdown(a)
    with pytest.raises(ValueError):
        audit(recs, "a", None)


def test_audit_cli_writes_html(tmp_path):
    import json

    from evalgate.cli import main
    p, out = tmp_path / "r.jsonl", tmp_path / "audit.html"
    rows = [{"system": s, "run": r, "question_id": f"q{i}", "correct": not (s == "cand" and i < 3)}
            for s in ("base", "cand") for r in range(5) for i in range(12)]
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert main(["audit", str(p), "--baseline", "base", "--candidate", "cand", "--html", str(out)]) == 0
    assert "Findings" in out.read_text()
    assert main(["audit", str(p), "--baseline", "base"]) == 2
