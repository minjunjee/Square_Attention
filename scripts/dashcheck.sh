#!/bin/bash
# Cross-check of the dashboard against the servers, kept apart from the page.
# At most once every two minutes it lists the notebooks that really have processes on each server and compares them
# with the notebooks that dashboard/status.json shows as running there. Mismatches go to dashboard/sync_problems.txt
# (one line each, "SYNC ..."; the file is empty when everything agrees). Nothing is printed on the dashboard itself.
# The same file also gets: "DOC ..." (a stage that fell back to the note's status field), "SYNC RULE ..." (a notebook runs
# whose file changed after its verification passed), "SYNC ..." (a decided candidate still runs; a process without a note),
# and the lines of scripts/dashtest.sh ("TEST ..." page failures, "DOC ..." missing diagrams or result texts).
# The collector calls this in the background on every cycle; it can also be run by hand: scripts/dashcheck.sh force
cd "$(dirname "$0")/.."
F=dashboard/.dashcheck_last; now=$(date +%s)
if [ "${1:-}" != force ] && [ -f "$F" ] && [ $((now - $(cat "$F"))) -lt 120 ]; then exit 0; fi
echo "$now" > "$F"
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }
out=""
for h in cs103 penguin; do
  # the pattern is a regular expression that does not match its own text, so the remote shell is not counted
  # a live launcher shell that runs a notebook through scripts/nbrun.sh counts as that notebook running (a retry loop between attempts), as in the collector
  tags=$(TO 40 "scripts/$h.sh" run 'echo "TAGS $(ps -u "$(id -un)" -o stat=,args= | grep -v "^ *T" | grep -oE "nbrun/nb_[0-9]+[.][0-9]+_[A-Z]|nbrun[.]sh [\"]?code/[0-9]+[.][0-9]+/[0-9]+[.][0-9]+_[A-Z]" | grep -oE "[0-9]+[.][0-9]+_[A-Z]$" | sort -u | tr "\n" " ")"' 2>/dev/null | grep '^TAGS' | tail -1)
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
for h, hs in sorted((d.get("hosts") or {}).items()):              # a server the collector cannot reach: its runs are shown as lost
    if hs.get("unreachable"):
        print(f"SYNC HOST {h}: 응답 없음 (마지막 확인 {hs.get('ok_at', '')})")
try:                                                              # a mismatch is reported only when the previous check (two minutes earlier) saw it too:
    prev = set(json.load(open("dashboard/.sync_mismatch_prev")))  # a notebook between two phases (a probe has ended, its launcher is starting) is not a problem
except Exception:
    prev = set()
now_mm = set()
for h, real in sorted(seen.items()):
    shown = {r["tag"] for r in d["runs"] if r.get("host") == h and (r.get("status") == "running" or r.get("wait"))}   # a notebook alive but waiting for a quiet card is shown as waiting (실행 대기), which agrees with its process
    for t in sorted(real - shown):
        now_mm.add(f"{h}|{t}|real")
        if f"{h}|{t}|real" in prev:
            print(f"SYNC {h}: {t} 노트북이 서버에서 돌고 있는데 화면에는 실행 중으로 뜨지 않음")
    for t in sorted(shown - real):
        now_mm.add(f"{h}|{t}|shown")
        if f"{h}|{t}|shown" in prev:
            print(f"SYNC {h}: {t} 노트북이 화면에는 실행 중인데 서버에 프로세스가 없음")
try:
    json.dump(sorted(now_mm), open("dashboard/.sync_mismatch_prev", "w"))
except Exception:
    pass
import re
cands = [n for n in d["notes"] if n.get("type") == "candidate"]
byv = {n["version"]: n for n in cands}
real = set().union(*seen.values()) if seen else set()
live = real | {r["tag"] for r in d["runs"] if r.get("status") == "running"}
decided = lambda n: bool(n.get("verdict") and not re.search("진행 중|다시 실행|검증 중|준비 중|실행 중|대기|판정 전|^중간", n["verdict"]))
for n in cands:                                                   # (a) the stage could not be derived from the records: the page falls back to the note's status field
    if not n.get("stage"):
        print(f"DOC {n['version']}: 단계를 기록에서 계산하지 못해 노트의 status 값({n.get('status')})을 쓰고 있다. dashboard/problems.txt를 본다.")
for v in sorted(live):                                            # (b) a notebook runs whose file changed after its verification passed: a run of an unverified edit
    n, rec = byv.get(v), None
    try:
        rec = json.load(open(f"dashboard/verify/{v}.json"))
    except Exception:
        rec = None
    if n and rec and str(rec.get("verdict", "")).upper() == "PASS" and n.get("nb_sha256") and rec.get("notebook_sha256") != n.get("nb_sha256"):
        print(f"SYNC RULE {v}: 검증을 통과한 뒤 바뀐 노트북이 돌고 있다. 검증 기록의 해시와 지금 노트북 파일의 해시가 다르다.")
    if n and decided(n):                                          # (c) a decided candidate still has a live process; a live process without a note
        print(f"SYNC {v}: 판정({n['verdict']})이 났는데 노트북 프로세스나 실행이 아직 돈다.")
    if not n and re.match(r"^\d+\.\d+_[A-Z]$", v):
        print(f"SYNC {v}: 서버에서 노트북이 도는데 이 후보의 노트가 없다.")
for v in sorted(real):                                            # a notebook alive on a server whose candidate the 0.6-style tab does not show as running
    n = byv.get(v)
    if n and n.get("stage") and n.get("stage") != "실행 중" and not (n.get("stage") == "실행 대기" and any(r.get("tag") == v and r.get("wait") for r in d["runs"])):
        print(f"SYNC {v}: 서버에서 노트북이 도는데 화면의 단계는 '{n.get('stage')}'다.")
PY
scripts/dashtest.sh >/dev/null 2>&1                               # the page's consistency test, at most every 3 minutes; its lines stay in dashboard/.test_problems
[ -f dashboard/.test_problems ] && cat dashboard/.test_problems >> dashboard/sync_problems.txt.tmp
D=dashboard/.disk_last                                            # disk report of every server (scripts/disk.sh), at most every 30 minutes, in the background
if [ ! -f "$D" ] || [ $((now - $(cat "$D"))) -ge 1800 ]; then
  echo "$now" > "$D"
  ( TO 240 scripts/disk.sh all report > dashboard/disk_report.txt.tmp 2>&1 || echo "disk report failed or timed out at $(TZ=Asia/Seoul date '+%F %H:%M KST')" >> dashboard/disk_report.txt.tmp
    mv dashboard/disk_report.txt.tmp dashboard/disk_report.txt ) > /dev/null 2>&1 < /dev/null &
fi
[ -f dashboard/disk_report.txt ] && sed -n 's/^ALARM \([^:]*\): /SYNC DISK \1: /p' dashboard/disk_report.txt >> dashboard/sync_problems.txt.tmp   # its ALARM lines, on every cycle
mv dashboard/sync_problems.txt.tmp dashboard/sync_problems.txt
