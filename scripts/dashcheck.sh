#!/bin/bash
# Cross-check of the dashboard against the servers, kept apart from the page.
# At most once every two minutes it lists the notebooks that really have processes on each server and compares them
# with the notebooks that dashboard/status.json shows as running there. Mismatches go to dashboard/sync_problems.txt
# (one line each, "SYNC ..."; the file is empty when everything agrees). Nothing is printed on the dashboard itself.
# The same file also gets "DOC ..." lines (a note of the newest two periods says running while no process runs, or the
# reverse) and the lines of scripts/dashtest.sh ("TEST ..." page failures, "DOC ..." missing diagrams or result texts).
# The collector calls this in the background on every cycle; it can also be run by hand: scripts/dashcheck.sh force
cd "$(dirname "$0")/.."
F=dashboard/.dashcheck_last; now=$(date +%s)
if [ "${1:-}" != force ] && [ -f "$F" ] && [ $((now - $(cat "$F"))) -lt 120 ]; then exit 0; fi
echo "$now" > "$F"
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }
out=""
for h in cs103 penguin; do
  # the pattern is a regular expression that does not match its own text, so the remote shell is not counted
  tags=$(TO 40 "scripts/$h.sh" run 'echo "TAGS $(ps -u "$(id -un)" -o args= | grep -oE "nbrun/nb_[0-9]+[.][0-9]+_[A-Z]" | sort -u | sed "s#nbrun/nb_##" | tr "\n" " ")"' 2>/dev/null | grep '^TAGS' | tail -1)
  [ -n "$tags" ] && out="$out$h:${tags#TAGS };"          # a server that did not answer is skipped, not reported as empty
done
python3 - "$out" > dashboard/sync_problems.txt.tmp <<'PY'
import json, os, sys, time
seen = {}
for part in sys.argv[1].split(";"):
    if ":" in part:
        h, t = part.split(":", 1); seen[h] = set(t.split())
try:
    d = json.load(open("dashboard/status.json"))
except Exception as e:
    print(f"SYNC status.json을 읽지 못함: {e}"); sys.exit(0)
age = time.time() - os.path.getmtime("dashboard/status.json")
if age > 180:
    print(f"SYNC status.json이 {int(age)}초 동안 갱신되지 않음 (수집기 확인)")
for h, real in sorted(seen.items()):
    shown = {r["tag"] for r in d["runs"] if r.get("host") == h and r.get("status") == "running"}
    for t in sorted(real - shown):
        print(f"SYNC {h}: {t} 노트북이 서버에서 돌고 있는데 화면에는 실행 중으로 뜨지 않음")
    for t in sorted(shown - real):
        print(f"SYNC {h}: {t} 노트북이 화면에는 실행 중인데 서버에 프로세스가 없음")
if len(seen) == 2:                                                # both servers answered: the notes' own status field against the real processes
    real = set().union(*seen.values())
    cands = [n for n in d["notes"] if n.get("type") == "candidate"]
    recent = sorted({n["version"].split("_")[0] for n in cands})[-2:]
    for n in cands:
        v, st = n["version"], n.get("status_note", n.get("status"))
        if v.split("_")[0] not in recent:
            continue
        if st == "running" and v not in real:
            print(f"DOC {v}: 노트의 status는 running인데 두 서버 어디에도 이 노트북의 프로세스가 없다.")
        elif v in real and st != "running":
            print(f"DOC {v}: 서버에서 노트북이 도는데 노트의 status가 running이 아니다(지금 값: {st}).")
PY
scripts/dashtest.sh >/dev/null 2>&1                               # the page's consistency test, at most every 3 minutes; its lines stay in dashboard/.test_problems
[ -f dashboard/.test_problems ] && cat dashboard/.test_problems >> dashboard/sync_problems.txt.tmp
mv dashboard/sync_problems.txt.tmp dashboard/sync_problems.txt
