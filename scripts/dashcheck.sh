#!/bin/bash
# Cross-check of the dashboard against the servers, kept apart from the page.
# At most once every two minutes it lists the notebooks that really have processes on each server and compares them
# with the notebooks that dashboard/status.json shows as running there. Mismatches go to dashboard/sync_problems.txt
# (one line each, "SYNC ..."; the file is empty when everything agrees). Nothing is printed on the dashboard itself.
# The same file also gets: "DOC ..." (a stage that fell back to the note's status field), "SYNC RULE ..." (a run launched from a
# notebook version nobody reported: not a verified version and not a version the builder named in its note or log rows
# ("자가 점검 OK (sha …)"), or a version whose verify record says FAIL), "SYNC ..." (a decided candidate still runs; a process without a note),
# and the lines of scripts/dashtest.sh ("TEST ..." page failures, "DOC ..." missing diagrams or result texts).
# The collector calls this in the background on every cycle; it can also be run by hand: scripts/dashcheck.sh force
cd "$(dirname "$0")/.."
F=dashboard/.dashcheck_last; now=$(date +%s)
if [ "${1:-}" != force ] && [ -f "$F" ] && [ $((now - $(cat "$F"))) -lt 120 ]; then exit 0; fi
echo "$now" > "$F"
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }
out=""; sh_out=""; df_out=""; starts_out=""
pin_reader=$(sed -n '/^# DASH_PINNED_WORKER_START$/,/^# DASH_PINNED_WORKER_END$/p' dashboard/collect.sh)
pin_query="python3 - <<'DASH_PIN'
import getpass, re, subprocess
$pin_reader
import time
pins = []
logical_tags=set()
aliases={}
try:
    for row in open('/data/daehan/tmp/l09/queue.txt'):
        w=row.split()
        if len(w)!=8 or w[1]!='CMD':continue
        parent=re.fullmatch(r'(\d+\.\d+_[A-Z])[a-z][A-Za-z0-9_]*',w[3])
        if parent and re.search(r'_sft_[a-z_]+_(?:probe|train_s[01])_[a-f0-9]{8}$',w[4]) and 'NB_ROW=' in w[7]:
            aliases[w[3]]=parent[1]
except OSError:pass
earliest = {}
now = time.time()
for line in subprocess.check_output(['ps', '-u', getpass.getuser(), '-o', 'etimes=,stat=,args='],text=True).splitlines():
    fields = line.strip().split(None,2)
    if len(fields)!=3 or fields[1].startswith('T') or not fields[0].isdigit():continue
    command=fields[2]
    pin=pinned_worker(command)
    if pin:pins.append(pin[0]+'='+pin[1])
    regular=re.search(r'nbrun/nb_([0-9]+[.][0-9]+_[A-Z])_[a-zA-Z0-9_]+[.]py',command)
    launcher=re.search(r'nbrun[.]sh\s+[\x22\x27]?code/[0-9]+[.][0-9]+/([0-9]+[.][0-9]+_[A-Z])(?=[\s.])',command)
    tag=pin[0] if pin else regular[1] if regular else launcher[1] if launcher else None
    if not tag and aliases:
        alt=re.search(r'nbrun/nb_(\d+\.\d+_[A-Z][a-z][A-Za-z0-9]*)_[a-f0-9]+[.]py',command)
        if alt and alt[1] in aliases:tag=aliases[alt[1]];logical_tags.add(tag)
    if tag:earliest[tag]=min(earliest.get(tag,now),now-int(fields[0]))
print('PINS',' '.join(sorted(set(pins))))
print('LOGICAL',' '.join(sorted(logical_tags)))
print('STARTS',' '.join(f'{tag}={started:.3f}' for tag,started in sorted(earliest.items())))
DASH_PIN"
for h in cs103 penguin; do
  # the pattern is a regular expression that does not match its own text, so the remote shell is not counted
  # a live launcher shell that runs a notebook through scripts/nbrun.sh counts as that notebook running (a retry loop between attempts), as in the collector
  R=$(TO 40 "scripts/$h.sh" run 'echo "TAGS $(ps -u "$(id -un)" -o stat=,args= | grep -v "^ *T" | grep -oE "nbrun/nb_[0-9]+[.][0-9]+_[A-Z]_[[:alnum:]_]+[.]py|nbrun[.]sh [\"]?code/[0-9]+[.][0-9]+/[0-9]+[.][0-9]+_[A-Z]([^[:alnum:]_]|$)" | grep -oE "[0-9]+[.][0-9]+_[A-Z]" | sort -u | tr "\n" " ")"; echo "SHAS $(ps -u "$(id -un)" -o stat=,args= | grep -v "^ *T" | grep -E "nbrun[.]sh" | grep -oE "code/[0-9]+[.][0-9]+/[0-9]+[.][0-9]+_[A-Z][[:lower:][:digit:]_]*|= [0-9a-f]{64}" | tr "\n" " ")"; echo "DF $(df -P -B1 . 2>/dev/null | tail -1)"'"
$pin_query" 2>/dev/null)   # DF: free space of the project filesystem, fresh on every cycle (main 21:2x: the 30-minute disk report kept an old 169.8G alarm after a cleanup);  SHAS: each launcher shell's notebook and the sha256 it checked before it started (its own launch version)
  starts_out="$starts_out$h:$(printf '%s\n' "$R" | sed -n 's/^STARTS //p');"
  tags=$(printf '%s\n' "$R" | grep '^TAGS' | tail -1); shas=$(printf '%s\n' "$R" | grep '^SHAS' | tail -1)
  tags="$tags $(printf '%s\n' "$R" | sed -n 's/^LOGICAL //p')"
  for pin in $(printf '%s\n' "$R" | sed -n 's/^PINS //p'); do
    tag=${pin%%=*}; period=${tag%_*}; digest=${pin#*=}
    tags="$tags $tag"
    sh_out="$sh_out code/$period/$tag = $digest"
  done
  [ -n "$tags" ] && out="$out$h:${tags#TAGS };"          # a server that did not answer is skipped, not reported as empty
  [ -n "$shas" ] && sh_out="$sh_out ${shas#SHAS }"
  dfl=$(printf '%s\n' "$R" | grep '^DF ' | tail -1); [ -n "$dfl" ] && df_out="$df_out$h ${dfl#DF };"
done
python3 - "$out" "$sh_out" "$starts_out" > dashboard/sync_problems.txt.tmp <<'PY'
import json, os, sys, time, re, glob, csv
seen = {}
LAUNCH, _cur = {}, None                                            # launcher shells: notebook -> the sha256s they checked before starting
for _tok in re.findall(r"code/\d+\.\d+/(\d+\.\d+_[A-Z][a-zA-Z0-9_]*)|= ([0-9a-f]{64})", sys.argv[2] if len(sys.argv) > 2 else ""):
    if _tok[0]:
        _cur = _tok[0]
    elif _cur:
        LAUNCH.setdefault(_cur, set()).add(_tok[1])
PASSED = set()                                                    # every verified version: dashboard/verify/*.json and the research log's verify rows that passed (8-character prefixes)
for _f in glob.glob("dashboard/verify/*.json"):
    try:
        _r = json.load(open(_f))
        if str(_r.get("verdict", "")).upper() == "PASS" and _r.get("notebook_sha256"):
            PASSED.add(_r["notebook_sha256"][:8])
    except Exception:
        pass
try:
    for _x in csv.DictReader(open("notes/research_log.csv", encoding="utf-8")):
        if _x.get("kind") == "verify" and "PASS" in str(_x.get("title", "")) + str(_x.get("detail", ""))[:40]:
            PASSED |= {s[:8] for s in re.findall(r"\b[0-9a-f]{8,64}\b", str(_x.get("title", "")) + " " + str(_x.get("detail", "")))}
except Exception:
    pass
FAILED = set()                                                    # versions whose verify record (dashboard/verify/<v>.json) says FAIL
for _f in glob.glob("dashboard/verify/*.json"):
    try:
        _r = json.load(open(_f))
        if str(_r.get("verdict", "")).upper() == "FAIL" and _r.get("notebook_sha256"):
            FAILED.add(_r["notebook_sha256"][:8])
    except Exception:
        pass
sys.path.insert(0, "dashboard")
from version_evidence import self_checked_versions
REPORTED = {}                                                     # per candidate: every version its builder named (research log rows of that candidate, e.g. "자가 점검 OK(sha 1be5a0a3)", and the note's headline)
try:
    for _x in csv.DictReader(open("notes/research_log.csv", encoding="utf-8")):
        for _v, _hash in self_checked_versions(_x):
            REPORTED.setdefault(_v, set()).add(_hash)
        if re.fullmatch(r"\d+\.\d+(?:_[A-Z][a-z][A-Za-z0-9_]*)?", _x.get("exp", "")):
            continue
        _txt = str(_x.get("title", "")) + " " + str(_x.get("detail", ""))
        for _v in set(re.findall(r"\d+\.\d+_[A-Z]", str(_x.get("exp", "")) + " " + str(_x.get("title", ""))[:12])):
            REPORTED.setdefault(_v, set()).update(s[:8] for s in re.findall(r"\b[0-9a-f]{8,64}\b", _txt))
except Exception:
    pass
for part in sys.argv[1].split(";"):
    if ":" in part:
        h, t = part.split(":", 1); seen[h] = set(t.split())
try:
    d = json.load(open("dashboard/status.json"))
except Exception as e:
    print(f"SYNC status.json을 읽지 못함: {e}"); sys.exit(0)
starts={}
for entry in sys.argv[3].split(";"):
    if ":" in entry:
        host,fields=entry.split(":",1)
        for pair in fields.split():
            tag,stamp=pair.split("="); starts[host,tag]=float(stamp)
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
diagnostics = set()
for n in d["notes"]:
    if n.get("type") != "diagnostic" or not os.path.isfile(n.get("file") or ""):
        continue
    # The collector omits the notebook field for diagnostics. Verify the canonical note/notebook pair.
    stem = os.path.splitext(os.path.basename(n["file"]))[0]
    period = n["version"].split("_")[0]
    if stem.startswith(n["version"] + " ") and os.path.isfile(os.path.join("code", period, stem + ".ipynb")):
        diagnostics.add(n["version"])
real = set().union(*seen.values()) if seen else set()
live = real | {r["tag"] for r in d["runs"] if r.get("status") == "running"}
decided = lambda n: bool(n.get("verdict") and not re.search("진행 중|다시 실행|검증 중|준비 중|실행 중|평가 중|측정 중|분석 중|대기|판정 전|^중간", n["verdict"]))
for n in cands:                                                   # (a) the stage could not be derived from the records: the page falls back to the note's status field
    if not n.get("stage"):
        print(f"DOC {n['version']}: 단계를 기록에서 계산하지 못해 노트의 status 값({n.get('status')})을 쓰고 있다. dashboard/problems.txt를 본다.")
for job,digests in sorted(LAUNCH.items()):
    if not re.fullmatch(r"\d+\.\d+_[A-Z][a-z][a-zA-Z0-9_]*",job):continue
    for digest in sorted(digests):
        import hashlib
        known_companion=REPORTED.get(job,set())
        try:
            proof=json.load(open(f"dashboard/verify/{job}.json"))
            full=proof["notebook_sha256"]
            target=proof["notebook"]
            trusted=(proof.get("version")==job and proof.get("verdict")=="PASS" and
                     os.path.basename(target).startswith(job+" ") and
                     os.path.realpath(target).startswith(os.path.realpath("code")+os.sep) and
                     hashlib.sha256(open(target,"rb").read()).hexdigest()==full and full==digest)
        except (OSError,ValueError,TypeError,KeyError):
            trusted=False
        if (digest[:8] not in known_companion and not trusted) or digest[:8] in FAILED:
            print(f"SYNC RULE {job}: 후속 평가 노트북의 검증 기록과 실행 SHA가 일치하지 않는다({digest[:8]}).")
for v in sorted(live):                                            # (b) a notebook runs whose file changed after its verification passed: a run of an unverified edit
    n, rec = byv.get(v), None
    try:
        rec = json.load(open(f"dashboard/verify/{v}.json"))
    except Exception:
        rec = None
    # since 2026-11-29 20:2x (user) independent verification is no longer a gate: a run launched after the builder's one-minute self-check is normal.
    # Flagged only: a launch version nobody reported (not verified, not named by the builder in its note or log rows), or one whose verify record says FAIL (main 20:3x)
    known = PASSED | REPORTED.get(v, set()) | {s[:8] for s in re.findall(r"\b[0-9a-f]{8,64}\b", str((n or {}).get("headline", "")))}
    unk = sorted(s[:8] for s in LAUNCH.get(v, set()) if s[:8] not in known)
    try:                                                          # the notebook file as it is now: a FAIL of an older version that the builder has since replaced (0.9_S v1.1, 20:3x: text-only fix, the same code cells) is not shown as a problem
        import hashlib
        cur8 = hashlib.sha256(open((n or {}).get("notebook") or "", "rb").read()).hexdigest()[:8]
    except Exception:
        cur8 = None
    fl = sorted(s[:8] for s in LAUNCH.get(v, set()) if s[:8] in FAILED and (cur8 is None or s[:8] == cur8))
    if unk:
        print(f"SYNC RULE {v}: 빌더가 알린 적 없는 판으로 띄운 실행이 돌고 있다(띄울 때의 해시 {', '.join(unk)}).")
    if fl:
        print(f"SYNC RULE {v}: 독립 검증에서 FAIL이 난 판으로 띄운 실행이 돌고 있다(해시 {', '.join(fl)}).")
    if n and decided(n) and not n.get("relaunch") and n.get("stage") != "판정 끝 · 분석 파일 쓰는 중":                                          # (c) a decided candidate still has a live process; a live process without a note
        print(f"SYNC {v}: 판정({n['verdict']})이 났는데 노트북 프로세스나 실행이 아직 돈다.")
    if not n and v not in diagnostics and re.match(r"^\d+\.\d+_[A-Z]$", v):
        print(f"SYNC {v}: 서버에서 노트북이 도는데 이 후보의 노트가 없다.")
for v in sorted(real):                                            # a notebook alive on a server whose candidate the 0.6-style tab does not show as running
    n = byv.get(v)
    # A worker created after the collector listed processes cannot be missing from that snapshot.
    # Keep immediate alarms for older workers and the previous repeated-mismatch check if timing is unavailable.
    observed=False
    for host,tags in seen.items():
        if v not in tags:continue
        snapshot=(d.get("hosts",{}).get(host,{}) or {}).get("process_sample_at")
        first=starts.get((host,v))
        if snapshot and first is not None:
            observed|=first < snapshot-1.0  # ps etimes rounds to whole seconds
        else:
            observed|=f"{host}|{v}|real" in prev or any(r.get("tag")==v and r.get("host")==host and r.get("status")=="running" for r in d["runs"])
    if observed and n and n.get("stage") and n.get("stage") not in ("실행 중","평가 중","후속 평가 중","판정 끝 · 분석 파일 쓰는 중") and not (n.get("stage")=="실행 대기" and any(r.get("tag")==v and r.get("wait") for r in d["runs"])):
        print(f"SYNC {v}: 서버에서 노트북이 도는데 화면의 단계는 '{n.get('stage')}'다.")
PY
if [ -f dashboard/.rank_refresh_status ] && grep -qx error dashboard/.rank_refresh_status; then
  echo "SYNC 상위 후보의 새 수치 대조가 실패해 마지막 확인 자료를 유지했다. dashboard/.rank_refresh.log를 확인한다." >> dashboard/sync_problems.txt.tmp
fi
scripts/dashtest.sh >/dev/null 2>&1                               # the page's consistency test, at most every 3 minutes; its lines stay in dashboard/.test_problems
if ! python3 notes/인수인계/scripts/refresh_candidate_index.py >> dashboard/.rank_refresh.log 2>&1; then
  echo "SYNC 전체 후보의 원 노트와 판정 표를 대조하지 못했다." >> dashboard/sync_problems.txt.tmp
fi
[ -f dashboard/.test_problems ] && cat dashboard/.test_problems >> dashboard/sync_problems.txt.tmp
D=dashboard/.disk_last                                            # disk report of every server (scripts/disk.sh), at most every 30 minutes, in the background
if [ ! -f "$D" ] || [ $((now - $(cat "$D"))) -ge 1800 ]; then
  echo "$now" > "$D"
  ( TO 240 scripts/disk.sh all report > dashboard/disk_report.txt.tmp 2>&1 || echo "disk report failed or timed out at $(TZ=Asia/Seoul date '+%F %H:%M KST')" >> dashboard/disk_report.txt.tmp
    mv dashboard/disk_report.txt.tmp dashboard/disk_report.txt ) > /dev/null 2>&1 < /dev/null &
fi
[ -f dashboard/disk_report.txt ] && sed -n 's/^ALARM \([^:]*\): /SYNC DISK \1: /p' dashboard/disk_report.txt | python3 -c '
import re, sys
fresh = {}                                                        # host -> (size, avail, mount) from this cycle'"'"'s df of the project filesystem
for part in sys.argv[1].split(";"):
    f = part.split()
    if len(f) >= 7 and f[2].isdigit() and f[4].isdigit():
        fresh[f[0]] = (int(f[2]), int(f[4]), f[6])
for line in sys.stdin:                                            # the report'"'"'s project-filesystem alarm of a host with a fresh df is replaced by the fresh numbers (dropped when back above both limits); other alarms as they are
    m = re.match(r"SYNC DISK (\S+): project filesystem ", line)
    if m and m.group(1) in fresh:
        continue
    sys.stdout.write(line)
for h, (size, avail, mnt) in fresh.items():
    pct = 100 * avail / size if size else 0
    if avail < 100 * 1073741824 or pct < 10:
        print(f"SYNC DISK {h}: project filesystem {mnt} has {avail / 1073741824:.1f}G free ({pct:.0f}%), under 100 GB or 10%")
' "$df_out" >> dashboard/sync_problems.txt.tmp   # its ALARM lines, on every cycle; the project filesystem'"'"'s free space from this cycle'"'"'s df
mv dashboard/sync_problems.txt.tmp dashboard/sync_problems.txt
