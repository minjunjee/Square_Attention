#!/bin/bash
# Gated dashboard deploy: copies staged files live ONLY when the dashboard test passes on them.
#   deploy.sh <staged index.html> [staged collect.sh] [staged checks.js]   ("-" skips a file)
# The test runs the staged page with the staged checks, on dashboard/status.json and, when a staged collector is given,
# also on a status.json written by that collector's writer from the cached run lists (output only into this folder).
# dashboard/test/run.js always exits 0, so the gate reads its last line: anything but "TEST PASSED" stops the copy.
# A new collector takes effect when its child process (never the wrapper PID 43789) is restarted: done here after the copy.
set -u
S=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/d84b88b2-1b7f-4bf6-8733-6e36468acbb1/scratchpad/sync
W=$S/w2; G0=$S/gate
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention || exit 1
PAGE=${1:?staged index.html}; COL=${2:--}; CHK=${3:--}
rm -rf "$G0"; mkdir -p "$G0/t"
cp dashboard/test/run.js dashboard/test/stub.js "$G0/t/"
if [ "$CHK" != - ]; then cp "$CHK" "$G0/t/checks.js"; else cp dashboard/test/checks.js "$G0/t/checks.js"; fi
gate() { local out last; out=$(node "$G0/t/run.js" "$PAGE" "$1" 2>&1); last=$(printf '%s\n' "$out" | tail -1)
  printf '%s\n' "$out" | grep -E "^FAIL" | head -5; echo "test on $1: $last"
  case "$last" in "TEST PASSED"*) return 0 ;; *) return 1 ;; esac; }
gate dashboard/status.json || { echo "NOT DEPLOYED: test failed on the live status.json"; exit 1; }
if [ "$COL" != - ]; then
  bash -n "$COL" || { echo "NOT DEPLOYED: collector syntax error"; exit 1; }
  bash "$W/mkwriter.sh" "$COL" "$G0/writer.py" > /dev/null
  sed -i '' "s|$W/status_test.json|$G0/status.json|g; s|$W/problems_test.txt|$G0/problems.txt|" "$G0/writer.py"
  if grep -q 'dashboard/status.json\|dashboard/problems.txt' "$G0/writer.py"; then echo "NOT DEPLOYED: test writer would write live files"; exit 1; fi
  .venv_dash/bin/python - dashboard/.runs_cs103.json dashboard/.runs_penguin.json "$(cat dashboard/.gpus_cs103)" "$(cat dashboard/.gpus_penguin)" < "$G0/writer.py" > /dev/null 2>&1 \
    || { echo "NOT DEPLOYED: staged collector's writer failed"; exit 1; }
  gate "$G0/status.json" || { echo "NOT DEPLOYED: test failed on the staged collector's status.json"; exit 1; }
fi
# all tests passed: atomic copies (a new inode, so a running reader keeps the old file)
cp "$PAGE" dashboard/.index.new && mv dashboard/.index.new dashboard/index.html && echo "deployed page"
[ "$CHK" != - ] && cp "$CHK" dashboard/test/.checks.new && mv dashboard/test/.checks.new dashboard/test/checks.js && echo "deployed checks"
if [ "$COL" != - ]; then
  cp "$COL" dashboard/.collect.new && chmod +x dashboard/.collect.new && mv dashboard/.collect.new dashboard/collect.sh && echo "deployed collector"
  for p in $(pgrep -f "^/bin/bash dashboard/collect.sh$"); do [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 43789 ] && [ "$p" != 43789 ] && kill -TERM "$p" && echo "restarted collector child $p"; done
fi
exit 0
