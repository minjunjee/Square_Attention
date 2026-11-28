#!/bin/bash
# Records the outcome of an independent verification of one candidate's notebook, so the dashboard derives the stage by itself.
#   scripts/verified.sh <version> <PASS|FAIL> "<how: rounds, what was checked>"
# Writes dashboard/verify/<version>.json with the SHA-256 of the notebook file as it is now: a later edit of the notebook
# makes the record stale, and the dashboard then shows that the notebook needs verification again.
set -euo pipefail
cd "$(dirname "$0")/.."
v="${1:?version}"; verdict="${2:?PASS or FAIL}"; how="${3:-}"
case "$verdict" in PASS|FAIL) ;; *) echo "verdict must be PASS or FAIL" >&2; exit 2;; esac
python3 - "$v" "$verdict" "$how" <<'PY'
import glob, hashlib, json, sys, time
v, verdict, how = sys.argv[1:4]
fs = glob.glob(f"code/{v.split('_')[0]}/{v} *.ipynb")
if len(fs) != 1:
    sys.exit(f"{v}: expected exactly one notebook under code/{v.split('_')[0]}/, found {len(fs)}")
sha = hashlib.sha256(open(fs[0], "rb").read()).hexdigest()
rec = dict(version=v, notebook=fs[0], notebook_sha256=sha, verdict=verdict, how=how, recorded=time.strftime("%Y-%m-%d %H:%M KST"))
json.dump(rec, open(f"dashboard/verify/{v}.json", "w"), ensure_ascii=False, indent=1)
print(f"recorded {v}: {verdict} for {fs[0]} ({sha[:12]})")
PY
scripts/note.sh verify "$v 독립 검증 $verdict" "$how" "$v" done >/dev/null 2>&1 || true
