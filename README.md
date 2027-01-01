# EvalGate

[![tests](https://github.com/khush-ahuja/EvalGate/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/EvalGate/actions/workflows/tests.yml)

**Statistically honest comparisons and CI regression gates for LLM systems.** No dependencies beyond the Python standard library.

Most LLM evals compare two accuracy numbers from one run on a few dozen questions and call the higher one better. That misses two things:

1. **Small eval sets can't see small gaps.** A 4-point difference on 60 questions is usually noise.
2. **Averages hide breakage.** A change can break specific questions while overall accuracy barely moves.

EvalGate runs each question several times, reports accuracy with confidence intervals, says how big a gap your question set can actually resolve, and fails a CI job only when specific questions get worse beyond run-to-run noise.

## Why I built it

My agentic RAG project, [DocPilot](https://github.com/khush-ahuja/DocPilot), tied plain RAG on a 60-question SQuAD 2.0 benchmark and declined one more trick question (17 of 24 vs 16). Reviewers asked the right questions: was that one question stable across runs, and is 24 questions enough to say anything? EvalGate answers both:

```
$ evalgate power --questions 24 --discordant 0.125
With 24 questions and 12% disagreement, no gap is reliably detectable.

$ evalgate power --diff 0.0417 --discordant 0.125
To detect a 4.2% gap when 12% of questions get different verdicts, you need about 562 questions (80% power, alpha 0.05).
```

(12.5% is the share of trick questions where the two systems gave different verdicts: 3 of 24.) So that one-question difference was never going to settle with more runs. It needs a much larger question set.

## What it does

| | |
|---|---|
| **Accuracy with confidence intervals** | Bootstrap over questions, with runs kept together, so a flaky question can't masquerade as signal |
| **Paired comparison** | Per-question differences, a paired bootstrap CI on the gap, and an exact sign test (McNemar's test when there's one run) |
| **Stability** | Flip rate: the share of questions whose verdict changes between runs |
| **Resolution / sample size** | The smallest gap your question set can detect, or how many questions you need for a given gap (McNemar power, Connor 1987) |
| **Regression gate** | A question regresses if it fails at least 2 more of N runs **and** the drop is beyond noise (one-sided Fisher exact test, p < 0.05). The gate also fails if overall accuracy is significantly lower. Exit code 1 for CI. |
| **Refuses to guess** | If there are too few runs to flag even a question that went from always right to always wrong, the verdict is INCONCLUSIVE, not PASS |
| **Explain** | `evalgate explain` says *why* questions regressed: which settings and test data changed, failure signatures grouped across questions, where the regressions concentrate, which numeric fields moved, and every run of each regressed question with a diff of a passing and a typical failing output |
| **Audit** | `evalgate audit` writes one report a team can act on: findings and recommendations in plain sentences, eval-set health (always-failed and always-passed questions, flaky questions, smallest detectable gap) and the full comparison |
| **Reports** | Markdown for CI logs or PR comments, plus a standalone HTML report |
| **Runner** | Runs any system N times over a question set with your grader. Exceptions count as failures, so one timeout can't crash or skew a long run |

## Does the gate cry wolf? (simulation)

The obvious rule is "a question regressed if it now fails 2 or more extra runs out of 5". On a realistic mix of questions, some of which are flaky, that rule fires all the time even when nothing changed. [`examples/false_alarms.py`](examples/false_alarms.py) simulates 1,000 trials of 60 questions × 5 runs (65% always right, 15% always wrong, 20% flaky at 50–80%) and compares the baseline against an identical copy (any alarm is false) and against a copy with 3 broken questions (an alarm is a correct catch):

| Rule | False alarms (no change) | Catches 3 real regressions |
|---|---|---|
| Plain: any question drops 2+ of 5 runs | 83.4% | 100.0% |
| **EvalGate default:** drop of 2+ **and** Fisher p < 0.05 | **10.4%** | **98.2%** |

These numbers come from a seeded simulation, not from real model outputs. They show how the rules behave, not how any particular model performs. Run the script to reproduce them.

## How many runs?

At least 4, and 5 is a good default. With 3 runs, a question that goes from 3/3 to 0/3 has a Fisher p-value of exactly 0.05, so nothing can clear p < 0.05 and the per-question gate cannot fire. Version 0.1.0 reported PASS in that case, which was a bug in what it claimed: the gate had not looked. Since 0.2.0 it reports INCONCLUSIVE and exits with status 3.

More runs is not free either. [`examples/runs_needed.py`](examples/runs_needed.py) repeats the simulation above at different run counts:

| Runs | False alarms | Caught | False alarms with `--fdr` | Caught with `--fdr` |
|---|---|---|---|---|
| 3 | 3.3% | 23.4% | 3.3% | 23.4% |
| 4 | 4.4% | 85.1% | 2.5% | 26.0% |
| **5** | **11.2%** | **98.2%** | 3.8% | 31.4% |
| 7 | 15.4% | 100.0% | 3.6% | 71.9% |
| **10** | 23.7% | 100.0% | **3.6%** | **99.4%** |

- **False alarms go up with more runs.** Every question is its own test at p < 0.05, and with few runs Fisher's test is too coarse to reach its nominal error rate. More runs make it finer, so 60 tests produce more chance hits.
- **`--fdr` fixes that when there is enough data.** It applies the Benjamini-Hochberg correction across questions. At 10 runs it cuts false alarms from 23.7% to 3.6% and still catches 99.4%. At 5 runs it is a bad trade, because no single question can reach the corrected threshold.
- **So:** 5 runs with the default, or 10 runs with `--fdr` if a false alarm is expensive. At 3 runs only the overall-accuracy check is working, and it misses three quarters of these breakages.

## Example: the regression an average would miss

[`examples/simulate.py`](examples/simulate.py) builds three simulated systems over 60 questions × 5 runs. `same` has identical per-question success probabilities to `baseline`; `regressed` breaks 3 questions that used to always pass.

```
$ evalgate compare examples/results/*.jsonl --baseline baseline --candidate same
## EvalGate: same vs baseline - PASS
Difference: -0.3% (95% CI -4.3% to +3.3%) ...

$ evalgate compare examples/results/*.jsonl --baseline baseline --candidate regressed --html report.html
## EvalGate: regressed vs baseline - FAIL
Difference: -4.0% (95% CI -10.0% to +0.7%); candidate better on 4, worse on 6, tied on 50 questions; sign test p = 0.754.

Why it failed
- 3 question(s) fail 2+ more run(s), beyond run-to-run noise: q01, q00, q03

Regressions                              Drops within run-to-run noise (not gated)
q01  5/5 -> 0/5                          q23  3/5 -> 1/5
q00  5/5 -> 1/5
q03  5/5 -> 1/5
```

Overall accuracy shows no significant change (the CI includes zero, p = 0.75), so an accuracy-only check would ship this. The per-question gate flags exactly the 3 broken questions and leaves the flaky one alone. The HTML version is in [`examples/report.html`](examples/report.html).

## Why did it regress? `evalgate explain`

The gate tells you *which* questions got worse. Practitioners asked for the next step: *why*. A QA engineer put it this way: look at what changed first, then read the bad output next to a good one, across all runs, because one bad output can be the unlucky one. `evalgate explain` follows that order, using whatever optional fields the records carry:

1. **What changed.** Setup fields (`prompt_version`, `model`, `temperature`, `dataset`, `commit`, ...) compared between the two systems, and test data (`expected`, `input`, ...) that differs on the same question. A changed expected answer is not a model regression.
2. **Failure signatures.** Error messages are normalised (numbers, quoted values and paths removed) and counted across the regressed questions, with signatures that never appear in the baseline marked as new. One signature behind many questions usually means one cause.
3. **Where it concentrates.** Regressed share per category, with a one-sided Fisher test against the other categories.
4. **What else moved.** Numeric fields (tokens, latency, ...) compared on the regressed questions, largest relative change first.
5. **Examples.** For the most significant regressions, every run of both systems, and a diff of a passing baseline output against the candidate's *most typical* failure, not whichever run failed first.

The demo reproduces a real bug found while building [HarnessBench](https://github.com/khush-ahuja/HarnessBench): after a self-review step, a model sometimes answered "The code is already correct." in prose, and the harness ran that prose as code. The data is simulated ([`examples/explain_demo.py`](examples/explain_demo.py), seeded, 80 questions × 5 runs):

~~~text
$ evalgate explain examples/results/explain_demo.jsonl --baseline base --candidate review --examples 1
## Why `review` regressed against `base`

19 of 80 questions regressed beyond run-to-run noise (gate verdict FAIL).

### What changed

| Setting | Baseline | Candidate |
|---|---|---|
| prompt_version | `solve-v3` | `solve-v3+review` |

Unchanged: model.

### Failure signatures

| Signature | Regressed questions | Failing runs | New in candidate |
|---|---|---|---|
| `SyntaxError: invalid syntax` | 19 | 85 | yes |
| `TypeError: unsupported operand type(s) for +: '…' and '…'` | 2 | 2 | no |

One signature covers 19 of 19 regressed questions (100%): likely one cause, not 19 separate ones.

[...category and numeric-field tables...]

### Examples (1 most significant)

**q04** (strings): passed 5/5 in base, 0/5 in review (p = 0.00397)
- signature: `SyntaxError: invalid syntax` (5 of 5 failing runs)

| Run | base | review |
|---|---|---|
| 0 | pass | fail: `SyntaxError: invalid syntax` |
| 1 | pass | fail: `SyntaxError: invalid syntax` |
| 2 | pass | fail: `SyntaxError: invalid syntax` |
| 3 | pass | fail: `SyntaxError: invalid syntax` |
| 4 | pass | fail: `SyntaxError: invalid syntax` |

```diff
--- base (pass)
+++ review (typical fail)
@@ -1,2 +1 @@
-def solve_4(x):
-    return transform(x)
+The code is already correct.
```
~~~

Nineteen red questions become one line to fix, and the only setting that changed points straight at it. `explain` always exits 0: it is a diagnosis, and `compare` stays the gate.

## A full audit: `evalgate audit`

`audit` puts everything above into one report: findings and recommendations written as plain sentences, every system's accuracy with intervals and latency, the health of the eval set itself, and the comparison with `explain` when the records carry error text.

The sample below is built from real results: [RerankBench](https://github.com/khush-ahuja/RerankBench)'s 6 retrieval systems on 1,000 SQuAD 2.0 questions, comparing dense retrieval with and without the bge-reranker-base reranker. Open [`examples/sample_audit.html`](examples/sample_audit.html) for the full report.

```
$ evalgate audit evalgate_at1.jsonl --baseline dense --candidate dense+bge --html audit.html
## Findings
- `dense+bge` scores 54.4% against 71.3% for `dense`: -16.9% (95% CI -20.3% to -13.5%), significantly worse.
- The average hides churn: the candidate loses 259 question(s) and gains 90 (sign test p = 4.29e-20).
- Losses concentrate in `Rhine` (21 of 41 lost, p = 0.00035), significant after correcting for 35 categories.
- With fewer than 4 runs per question, no single question can be flagged as a regression; the overall paired test is the only check that can fire.
- 46 question(s) (5%) are failed by every system on every run.
```

Questions that every system fails are often a label, grader or corpus problem rather than a model problem, which is why the audit lists them first in its recommendations.

## Quick start

```bash
pip install git+https://github.com/khush-ahuja/EvalGate
```

Install from GitHub, not with `pip install evalgate`: the `evalgate` package on PyPI is a different project by a different author.

**1. Record results**, one JSON line per system, run and question:

```json
{"system": "docpilot", "run": 0, "question_id": "q17", "correct": true, "category": "unanswerable"}
```

Or let EvalGate run your system for you:

```python
from evalgate import run_suite, write_jsonl

records = run_suite(
    system="my-rag",
    answer=lambda q: my_rag.ask(q["question"]),
    grade=lambda q, answer: my_judge(q, answer),   # exact match, LLM judge, anything returning bool
    questions=questions,                           # [{"id": "q1", "question": ..., "category": ...}, ...]
    runs=5,
)
write_jsonl(records, "results/my-rag.jsonl")
```

**2. Compare and gate:**

```bash
evalgate summary results/*.jsonl
evalgate explain results/*.jsonl --baseline main --candidate pr   # why it regressed
evalgate audit results/*.jsonl --baseline main --candidate pr --html audit.html   # full report
evalgate compare results/*.jsonl --baseline main --candidate my-branch --html report.html
```

**3. Plan your eval set:**

```bash
evalgate power --diff 0.05 --discordant 0.10     # questions needed to detect a 5-point gap
evalgate power --questions 200 --discordant 0.10 # smallest gap 200 questions can detect
```

`--discordant` is the share of questions where the two systems give different verdicts. Read it off a pilot run (`compare` prints it as "better on X, worse on Y").

### In CI

As a GitHub Action, which also puts the report in the job summary:

```yaml
- uses: actions/checkout@v5
- run: python run_eval.py --runs 5 --out results/candidate.jsonl   # your eval script
- uses: khush-ahuja/EvalGate@v0.3.0
  with:
    results: results/baseline.jsonl results/candidate.jsonl
    baseline: main
    candidate: candidate
```

The step fails on FAIL and on INCONCLUSIVE. Set `on-inconclusive: warn` to let a run with too few repeats through with a warning. `args` takes any option from the table below, and the `verdict` and `report` outputs are there for a follow-up step such as a PR comment.

Anywhere else, use the exit code of `evalgate compare`: 0 PASS, 1 FAIL, 2 bad input, 3 INCONCLUSIVE.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--min-drop` | 2 | Extra failed runs a question needs before it can count as a regression |
| `--alpha` | 0.05 | Per-question significance (one-sided Fisher exact) for a drop to count |
| `--plain` | off | Gate on every drop of `--min-drop` runs, with no significance test |
| `--fdr` | off | Benjamini-Hochberg correction across questions. Use with 7 or more runs |
| `--allow-drop` | 0 | Fail only if overall accuracy is significantly lower by more than this |

## Design notes

- **Questions are the unit of resampling.** Runs of the same question are correlated, so the bootstrap resamples questions and keeps their runs together. Resampling individual runs would give intervals that are too narrow.
- **Every question counts equally.** Accuracy is the mean of per-question pass rates, so a question can't gain weight by having more runs.
- **Systems can have different run counts.** For example, a 1-run baseline against a 5-run candidate. Regressions are measured in candidate runs.
- **Only shared questions are compared,** so adding new questions to the candidate's set doesn't distort the comparison.
- **Limits:** by default, per-question tests are not corrected for multiple comparisons, because at 5 runs a correction would hide real regressions (see the table above). Expect about 10% false alarms per comparison on a set like the simulated one, and rerun before acting on a single flagged question. The sign test ignores ties, and the power formula assumes independent questions.

## Development

```bash
pip install -e ".[dev]"
pytest -q        # 53 offline tests
ruff check .
```

## License

MIT
