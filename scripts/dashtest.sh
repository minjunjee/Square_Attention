#!/bin/bash
# Dashboard consistency test, run by itself: scripts/dashcheck.sh calls this on every cycle and it runs at most every
# 3 minutes. It tests the LIVE page and data (dashboard/index.html, dashboard/status.json, notes/한계 현황.md) with
# dashboard/test/run.js and writes its problem lines to dashboard/.test_problems:
#   "TEST ..."  the page disagrees with itself, shows an unfinished run as a result, breaks a wording rule, misses a figure, ...
#   "DOC ..."   a note or a structure diagram is missing (not a page failure)
# The file is empty when everything passes. dashcheck.sh copies these lines into dashboard/sync_problems.txt.
# Manual run: scripts/dashtest.sh force
cd "$(dirname "$0")/.."
F=dashboard/.dashtest_last; now=$(date +%s)
if [ "${1:-}" != force ] && [ -f "$F" ] && [ $((now - $(cat "$F"))) -lt 180 ]; then exit 0; fi
echo "$now" > "$F"
NODE=$(command -v node || echo /opt/homebrew/bin/node)
out=$(perl -e 'alarm shift; exec @ARGV' 90 "$NODE" dashboard/test/run.js dashboard/index.html dashboard/status.json "notes/한계 현황.md" 2>&1)
{
  printf '%s\n' "$out" | grep '^FAIL ' | sed 's/^FAIL /TEST /'
  printf '%s\n' "$out" | grep '^DOC '
  printf '%s\n' "$out" | grep -qE '^TEST (PASSED|FAILED)' || echo "TEST 대시보드 검사가 끝까지 돌지 못했다: $(printf '%s\n' "$out" | tail -1 | cut -c1-200)"
} > dashboard/.test_problems.tmp
mv dashboard/.test_problems.tmp dashboard/.test_problems
