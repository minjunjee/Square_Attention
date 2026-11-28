#!/bin/bash
# Appends one row to the research log notes/research_log.csv (time in KST).
#   scripts/note.sh <kind> "<title>" "<detail>" [exp] [status] [ref]
#   kinds: idea plan experiment result decision improvement change incident question verify (status pass|fail)
set -eu
cd "$(dirname "$0")/.."
python3 - "$@" <<'PY'
import csv, sys
from datetime import datetime, timedelta, timezone
kinds = {"idea", "plan", "experiment", "result", "decision", "improvement", "change", "incident", "question", "verify"}
a = sys.argv[1:] + [""] * 6
assert a[0] in kinds, f"kind must be one of {sorted(kinds)}"
t = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")
with open("notes/research_log.csv", "a", newline="") as f:
    csv.writer(f).writerow([t, a[0], a[3], a[1], a[2], a[4], a[5]])
PY
