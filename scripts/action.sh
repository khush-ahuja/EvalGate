#!/usr/bin/env bash
# Runs `evalgate compare` for action.yml: puts the report in the job summary and sets the outputs.
set -uo pipefail

report="${RUNNER_TEMP:-/tmp}/evalgate-report.md"
rm -f "$report"

# RESULTS and ARGS are split on spaces and globbed on purpose; the other inputs stay quoted
# shellcheck disable=SC2086
evalgate compare $RESULTS --baseline "$BASELINE" --candidate "$CANDIDATE" --md "$report" $ARGS
status=$?

case "$status" in
  0) verdict=PASS ;;
  1) verdict=FAIL ;;
  3) verdict=INCONCLUSIVE ;;
  *) verdict=ERROR ;;
esac
echo "verdict=$verdict" >> "$GITHUB_OUTPUT"
if [ -f "$report" ]; then
  echo "report=$report" >> "$GITHUB_OUTPUT"
  cat "$report" >> "$GITHUB_STEP_SUMMARY"
fi

if [ "$verdict" = INCONCLUSIVE ] && [ "${ON_INCONCLUSIVE:-fail}" = warn ]; then
  echo "::warning title=EvalGate::Too few runs to tell. This is not a pass: run each question at least 5 times."
  exit 0
fi
exit "$status"
