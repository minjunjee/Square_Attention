#!/bin/bash
# Live dashboard data: every 60 s, reads run status from cs103 and penguin and the candidate notes, writes dashboard/status.json.
#   dashboard/collect.sh &            (scripts/dashboard.sh starts it together with the web page)
cd "$(dirname "$0")/.."
REMOTE='python3 - <<"PY"
import glob, json, os, re
runs = []
ERR = r"Traceback|Killed|out of memory|OutOfMemoryError|non-finite|\bexit(?: code)? [1-9][0-9]*\b|exited with code [1-9][0-9]*|gate failed"   # a log whose tail carries one of these after its last step line has failed
import time as _t, getpass, subprocess
try:
    PS = os.environ.get("DASH_PS_FIXTURE") or subprocess.run(["ps", "-u", getpass.getuser(), "-o", "pid=,ppid=,stat=,args="], capture_output=True, text=True, timeout=10).stdout   # DASH_PS_FIXTURE: a fake process list from the dashboard test (dashboard/test/checks.js); never set on the servers
except Exception:
    PS = ""
LIVE, PAUSED, CHILD = set(), set(), set()                           # runner alive / runner stopped (SIGSTOP, state T) / a child process of a runner alive
_procs = []
for _l in PS.splitlines():
    _p = _l.strip().split(None, 3)
    if len(_p) == 4:
        _m = re.search(r"nbrun/nb_([0-9]+\.[0-9]+_[A-Z])_\w+\.py", _p[3])
        if _m:
            _procs.append((_p[0], _p[1], _p[2], _m.group(1)))
_pids = {(_pid, _tag) for _pid, _pp, _st, _tag in _procs}
for _pid, _pp, _st, _tag in _procs:                                  # the runner is the notebook process whose parent is not a process of the same notebook (it may carry arguments); the others are its children
    if (_pp, _tag) in _pids:
        if not _st.startswith("T"):
            CHILD.add(_tag)
    else:
        (PAUSED if _st.startswith("T") else LIVE).add(_tag)
LAUNCH = set()                                                      # a live launcher shell that runs a notebook through scripts/nbrun.sh (a retry loop waiting for GPU room, an eval-only or measure-only notebook between attempts): that notebook is running, never "측정 중 · 곧 실행" (2026-11-29 15:38: 0.9_B flickered between the two)
for _l in PS.splitlines():
    _p = _l.strip().split(None, 3)
    if len(_p) == 4 and not _p[2].startswith("T"):
        for _m in re.finditer(r"nbrun\.sh\s+[\x22\x27]?code/\d+\.\d+/(\d+\.\d+_[A-Z])[ _.]", _p[3]):
            LAUNCH.add(_m.group(1))
LIVE |= LAUNCH
PAUSED -= LIVE
TRAINN = {}                                                         # per candidate: live training processes (a notebook child started with --train), so a probe that trains counts as training
for _l in PS.splitlines():
    _p = _l.strip().split(None, 3)
    if len(_p) == 4 and not _p[2].startswith("T") and " --train" in _p[3]:
        _m = re.search(r"nbrun/nb_([0-9]+\.[0-9]+_[A-Z])_\w+\.py", _p[3])
        if _m:
            TRAINN[_m.group(1)] = TRAINN.get(_m.group(1), 0) + 1
SAVED, SAVE_TAGS = set(), set()                                    # the runs that have a process (paused ones too), by checkpoint path: --save <ckpt>/<A.B>/<log folder>/<run>.pt -> "<log folder>/<run>"
for _l in PS.splitlines():
    if "nbrun/nb_" in _l:
        for _s in re.findall(r"--save (\S+)", _l):
            _d, _b = os.path.split(_s)
            SAVED.add(os.path.basename(_d) + "/" + re.sub(r"\.pt$", "", _b)); SAVE_TAGS.add(os.path.basename(_d))
for f in sorted(glob.glob("logs/[0-9]*.[0-9]*/*/*.log")):
    if "/smoke/" in f:
        continue
    tag = f.split("/")[2]; name = os.path.basename(f)[:-4]
    gm_ = re.match(r"(\d+\.\d+_[A-Z])_(.+)$", tag)                  # e.g. 0.4_C_tie -> candidate 0.4_C, group "tie"
    group = gm_.group(2) if gm_ else ""
    if gm_:
        tag = gm_.group(1)
    try:
        new = tuple(int(x) for x in f.split("/")[1].split(".")) >= (0, 4)   # 0.4 and later: any log is a run, named by its stem
    except ValueError:
        new = False
    if new:
        if name == "pool":
            continue
    elif name.isdigit():                                              # old pool logs: line number -> n, seed from pool.log
        pl = os.path.join(os.path.dirname(f), "pool.log")
        m = re.search(rf" start {name} slot .*?--n (\d+) --seed (\d+)", open(pl).read()) if os.path.exists(pl) else None
        if not m:
            continue
        name = f"n{m.group(1)}_s{m.group(2)}"
    elif not re.match(r"n\d+_s\d+$", name):
        continue
    keys = {}                                                         # grouping keys from the file name: <cand>_n<lines>_s<seed>, <row>_n<lines>_s<seed>_lr<lr>, <variant>_s<seed>
    m = re.match(r"(?:(.+?)_)?n(\d+)_s(\d+)(?:_lr([^_]+))?$", name)
    if m:
        keys = dict(n=int(m.group(2)), seed=int(m.group(3)))
        if m.group(4):
            keys["lr"] = m.group(4)
        if m.group(1):
            keys["row" if m.group(4) else "cand"] = m.group(1)
    else:
        m = re.match(r"(.+?)_s(\d+)$", name)
        if m:
            keys = dict(variant=m.group(1), seed=int(m.group(2)))
    txt = open(f, errors="ignore").read()
    lm = re.search(r"^step \d+/\d+ (?:\S+ \d+ )*loss ", txt, re.M) is not None     # language-model log format
    if lm:
        sl = list(re.finditer(r"^step (\d+)/(\d+) (?:\S+ \d+ )*loss ([\d.]+)(.*)$", txt, re.M))
        last = sl[-1] if sl else None
        tps = re.search(r"([\d,]+) tok/s", last.group(4)) if last else None
        sec = re.search(r" t (\d+)s", last.group(4)) if last else None
        ev = re.findall(r"^\s*eval step (\d+) val loss ([\d.]+) ppl ([\d.]+)", txt, re.M)
        tm = re.search(r"--(?:steps|total_steps) (\d+)", txt)
        step, total = (int(last.group(1)), int(last.group(2))) if last else (0, int(tm.group(1)) if tm else None)
    else:
        steps = re.findall(r"^step (\d+) loss ([\d.]+) acc ([\d.]+) t (\d+)s", txt, re.M)
        evals = re.findall(r"^   eval (\d+) in-dist \[([^\]]*)\] deep \[([^\]]*)\]", txt, re.M)
        tm = re.search(r"--steps (\d+)", txt)
        total = int(tm.group(1)) if tm else None
    _starts = [x.start() for x in re.finditer(r"^(?:rank \d+: GPU memory capped|fla version |row \S+.*\bparameters\b|first synthetic sequence)", txt, re.M)]   # a run started again in the same log: its status comes only from the part after its latest start (2026-11-29 08:3x: an old AssertionError above a resumed run flagged it)
    _cur = txt[_starts[-1]:] if _starts else txt
    if "RESULT" in txt:
        st = "done"
    elif new:                                                         # an error counts only after the last step line, so a re-run in the same log is running again
        e = [x.end() for x in re.finditer(ERR, _cur)]
        s_ = [x.end() for x in re.finditer(r"^step \d+", _cur, re.M)]
        st = "error" if e and (not s_ or e[-1] > s_[-1]) else "running"
        sp = [x.end() for x in re.finditer(r"stopped by (?:a )?signal", _cur)]
        if st == "running" and sp and (not s_ or sp[-1] > s_[-1]):
            st = "stopped"
        if st == "running":                                           # no process can be writing it: its notebook is gone (log quiet 5 min) or the log has been quiet for 30 min
            _age = _t.time() - os.path.getmtime(f)
            try:
                _lim = 3600 if total and step >= total else 1800              # after the last step the final evaluation can keep the log quiet for a long time
            except Exception:
                _lim = 1800
            if _age > _lim or (tag not in LIVE and tag not in PAUSED and tag not in CHILD and _age > (120 if PS else 300)):   # no process of this candidate at all (a readable process list): quiet 2 min means it was stopped (2026-11-29: a candidate stopped after its verdict showed as running for 5 min)
                st = "stopped"
            elif f.split("/")[2] in SAVE_TAGS and f.split("/")[2] + "/" + name not in SAVED and _age > 90:   # the notebook names each run (--save .../<log folder>/<run>.pt) and no live process is this run: it died (stopped) or never got to its first step (idle = not started)
                st = "stopped" if s_ else "idle"
    else:
        st = "error" if re.search(ERR, _cur) else "running"
    if new and glob.glob(os.path.join("ckpt", f.split("/")[1], "cancelled_*" + tag + "*", name + ".run")):
        st = "cancelled"                                              # its run folder was moved to ckpt/<A.B>/cancelled_*<candidate>*/: cancelled on purpose, never counted
    res, r = None, {}
    if st == "done":
        try:
            r = json.loads(txt[(txt.rindex if new else txt.index)("RESULT ") + 7:].splitlines()[0])
        except Exception:
            r = {}
        for k in ("cand", "row", "variant", "lr", "n", "seed"):
            if k in r and not isinstance(r[k], (dict, list)):
                keys[k] = r[k]
        if not lm:
            try:
                res = dict(ind=r["acc_in_dist"], deep=r["acc_deep"], byr=r.get("acc_deep_by_squarings"), n=r["n"], seed=r["seed"],
                           cfg={k: r.get(k) for k in ("model", "L", "d", "dm", "aux_hop", "n_names", "params") if r.get(k) is not None})
            except Exception:
                res = None
    err = txt.strip().splitlines()[-1][-200:] if st == "error" and txt.strip() else ""
    if lm:
        scal = {k: v for k, v in r.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool) and len(str(v)) < 80}
        for k, v in r.items():                                        # small numeric dicts (probe scores by depth / filler, mqar): kept whole
            if k != "args" and isinstance(v, dict) and 0 < len(v) <= 40 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values()):
                scal[k] = v
        for nm, sv in (r.get("sets") or {}).items():                  # per question set (0.6_C: seen / unseen sentence frames): its depth-by-filler scores and summaries
            if isinstance(sv, dict):
                if isinstance(sv.get("acc"), dict) and 0 < len(sv["acc"]) <= 40:
                    scal["sets_" + nm + "_acc"] = sv["acc"]
                for k in ("d12", "d36"):
                    if isinstance(sv.get(k), (int, float)) and not isinstance(sv.get(k), bool):
                        scal["sets_" + nm + "_" + k] = sv[k]
        runs.append(dict(tag=tag, name=(group + "/" if group else "") + name, group=group, kind="lm", status=st, step=step, total=total, loss=float(last.group(3)) if last else None,
                         tps=int(tps.group(1).replace(",", "")) if tps else None, sec=int(sec.group(1)) if sec else 0,
                         val_loss=float(ev[-1][1]) if ev else None, ppl=float(ev[-1][2]) if ev else None,
                         curve=[[int(a), float(b), float(c)] for a, b, c in ev], err=err, result=None, lm_result=scal or None, mtime=int(os.path.getmtime(f)), **keys))
    else:
        runs.append(dict(tag=tag, name=(group + "/" if group else "") + name, group=group, status=st, step=int(steps[-1][0]) if steps else 0, loss=float(steps[-1][1]) if steps else None,
                         acc=float(steps[-1][2]) if steps else None, sec=int(steps[-1][3]) if steps else 0,
                         curve=[[int(s), [float(x) for x in a.split(",") if x.strip()], [float(x) for x in b.split(",") if x.strip()]] for s, a, b in evals],
                         err=err, result=res, total=total, mtime=int(os.path.getmtime(f)), **keys))
seen = {r["tag"] for r in runs}
for f in glob.glob("logs/nb_[0-9]*.[0-9]*_[A-Z]*.out"):           # a notebook without per-run logs (e.g. a benchmark): its own log tells whether it runs
    _nm = re.match(r"nb_(\d+\.\d+_[A-Z])(?:_(\w+))?\.out$", os.path.basename(f))   # nb_0.7_E_v2.out, nb_0.7_K_B.out: a second version or a part of the same notebook, kept as its own record
    if not _nm:
        continue
    tag, _sfx = _nm.group(1), _nm.group(2) or ""
    if (tag in seen and not _sfx) or tuple(int(x) for x in tag.split("_")[0].split(".")) < (0, 4):
        continue
    txt = open(f, errors="ignore").read()
    _timing = re.search(r"^\s+\d+x\d+ \S+ [\d,]+\s+\w+ n=\d+ aux=\d: [\d.]+ ms", txt, re.M) is not None   # the log times whole-model training steps ("4096x8 base 2,6 fast n=2 aux=0: 226.6 ms")
    if _sfx and not (_timing or re.match(r"(v|s)\d+[a-z]?$", _sfx)):   # seed-run logs (nb_0.7_U_s0.out) count too            # other suffixed logs (launcher and probe logs of a notebook with per-run logs) stay out, as before
        _ph = re.findall(r"^(PREP|MEASURE|PROBE) EXIT (\d+)\s*$", txt, re.M)   # a finished phase of a notebook kept in its own log (data preparation, a memory probe): noted so the stage can say the next phase waits (0.9_C)
        if _ph and tag not in LIVE:
            runs.append(dict(tag=tag, name="phase_" + _sfx, group="", kind="nb", status="idle", step=0, total=None, err="", result=None, verdict=[], table=[], mtime=int(os.path.getmtime(f)), phase=_ph[-1][0].lower(), phase_exit=int(_ph[-1][1])))
        continue
    fin = "NOTEBOOK_DONE" in txt or "NOTEBOOK DONE" in txt or (re.search(r"^- 판정", txt, re.M) is not None and _t.time() - os.path.getmtime(f) > 60)   # a written verdict and a quiet log: the notebook has finished
    key_done = re.search(r"^- .*(판정|조건은|기준)", txt, re.M) is not None     # the log already carries its verdict or criterion lines
    _q = _t.time() - os.path.getmtime(f)
    st = "running" if tag in LIVE and not (_sfx and _q > 900) else ("done" if (fin or key_done) else ("idle" if PS and _q < 3600 else ("running" if _q < 900 else "stopped")))   # no live process and no verdict: the notebook is between phases (a probe is over, the runs have not started); quiet for an hour with no process: stopped, never idle for hours
    _ex = re.findall(r"^NOTEBOOK EXIT (\d+)", txt, re.M)
    if tag not in LIVE and _ex and st != "done":                    # the notebook itself printed its exit: finished (exit 0, or a written verdict), else failed
        st = "done" if _ex[-1] == "0" or re.search(r"판정", txt[-3000:]) else ("stopped" if _ex[-1] in ("130", "143") else (("idle" if _q < 600 else "stopped") if re.search(r"admit|자리가 없|자리 없음|no room|refus|does not fit|not starting", txt[-3000:], re.I) else "error"))   # stopped on purpose (SIGINT/SIGTERM) or refused to start for room (a refusal older than 10 min is an attempt that ended: stopped) (waiting) is not an error
    if not fin and re.search(r"Traceback", txt[-3000:]) and not (_ex and _ex[-1] in ("130", "143")):
        st = "error"
    _wait = ""
    if st == "running" and not TRAINN.get(tag) and re.search(r"waiting for a quiet card", (txt.strip().splitlines() or [""])[-1]):   # a measure-only notebook that is alive but waits for a card no other run uses (0.9_D, 2026-11-29 15:42): waiting, not running
        st, _wait = "idle", "quiet card"
    ls = txt.splitlines()                                             # verdict: the last block of "- " lines; table: the last markdown table
    def lastblock(pred):
        out, i = [], len(ls) - 1
        while i >= 0 and not pred(ls[i]):
            i -= 1
        while i >= 0 and pred(ls[i]):
            out.insert(0, ls[i][:300]); i -= 1
        return out[-40:]
    key = [l[:300] for l in ls if l.startswith("- ") and re.search(r"판정|조건|^- 기준|T=4096|문맥 4096|모양, \S+ 자리", l)]   # the lines that carry a verdict or the headline measurement, wherever they are in the log
    verdict = (key[-25:] + [x for x in lastblock(lambda x: x.startswith("- ")) if x not in key])[-40:]
    table = lastblock(lambda x: x.startswith("|"))
    runs.append(dict(tag=tag, name="notebook" + ("_" + _sfx if _sfx else ""), group="", kind="nb", status=st, step=0, total=None, err="", result=None, verdict=verdict, table=table[:30], mtime=int(os.path.getmtime(f)), timing=_timing, train_procs=TRAINN.get(tag, 0) if st == "running" else 0, wait=_wait))
for tag in sorted(PAUSED):                                         # a paused launcher: shown as waiting, never as running
    runs.append(dict(tag=tag, name="launcher", group="", kind="nb", status="paused", step=0, total=None, err="", result=None, verdict=[], table=[]))
for tag in sorted(LIVE - {r["tag"] for r in runs if r.get("status") == "running" or r.get("wait")}):   # a live notebook without a running record (a probe, a data preparation, the next phase before its log appears): running
    if tuple(int(x) for x in tag.split("_")[0].split(".")) >= (0, 4):
        runs.append(dict(tag=tag, name="notebook", group="", kind="nb", status="running", step=0, total=None, err="", result=None, verdict=[], table=[], train_procs=TRAINN.get(tag, 0)))
print(json.dumps(runs))
PY'
G=""                                                              # run lists go through files: they are too large for argv (ARG_MAX)
for h in cs103 penguin; do [ -s dashboard/.runs_$h.json ] || cp dashboard/.last_$h dashboard/.runs_$h.json 2>/dev/null || echo "[]" > dashboard/.runs_$h.json; done
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }                 # every remote call is cut off after this many seconds, so a hung ssh cannot freeze the loop
write() { .venv_dash/bin/python - dashboard/.runs_cs103.json dashboard/.runs_penguin.json "$G" < dashboard/.writer.py; }
sed -n '/^  .venv_dash\/bin\/python - dashboard\/.runs_cs103.json dashboard\/.runs_penguin.json "$G" <<.PY.$/,/^PY$/p' "$0" | sed '1d;$d' > dashboard/.writer.py
write                                                             # notes and the last known runs at once, before any server answers
ok() { case "$1" in \[*\]) [ "$1" != "[]" ];; *) false;; esac; }   # keep the last good list when a server does not answer
cs103_uuids() {                                                   # GPUs 6 and 7, plus every GPU with an unexpired line in gpu_grant.txt: the only cs103 GPUs whose numbers are read
  u=$(grep -E '^GPU[67]=' scripts/cs103.sh | cut -d= -f2 | tr '\n' '|'); now=$(date +%s)
  if [ -f gpu_grant.txt ]; then
    while read -r id d t _; do
      case "$id" in GPU-*) ;; *) continue ;; esac
      end=$(TZ=Asia/Seoul date -j -f "%Y-%m-%d %H:%M" "$d $t" +%s 2>/dev/null) || continue
      [ "$end" -gt "$now" ] && u="$u$id|"
    done < gpu_grant.txt
  fi
  printf '%s' "${u%|}"
}
fetch() {                                                         # fetch <host>: one server's run list and GPU line, in the background, so a server that hangs never delays the page
  h=$1
  if [ -f "dashboard/.fetch_$h.pid" ] && kill -0 "$(cat "dashboard/.fetch_$h.pid")" 2>/dev/null; then return; fi   # its previous fetch is still waiting for its timeout
  (
    X=$(TO 90 "scripts/$h.sh" run "$REMOTE" 2>/dev/null); rc=$?
    if [ $rc -eq 0 ] && ok "$X"; then printf '%s' "$X" > "dashboard/.runs_$h.json.tmp" && mv "dashboard/.runs_$h.json.tmp" "dashboard/.runs_$h.json"; date +%s > "dashboard/.ok_$h"; fi   # .ok_<host>: the last successful contact
    if [ "$h" = cs103 ]; then U=$(cs103_uuids); Y=$(TO 40 scripts/cs103.sh run "nvidia-smi --id=${U//|/,} --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader | grep -E '$U'" 2>/dev/null | grep -E '^[0-9]+, GPU-' | tr '\n' ';')   # "1, GPU-…, 1234 MiB, 81559 MiB, 45 %;" for the allowed GPUs only
    else Y=$(TO 40 "scripts/$h.sh" run "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1; free -g | sed -n 2p; tail -1 ~/Square_Attention/logs/hw_penguin.log" 2>/dev/null | head -3 | tr '\n' ';'); fi   # GPU use, memory, the hardware log's last line (temperatures, written every 2 s)
    printf '%s' "$Y" > "dashboard/.gpus_$h"                         # empty when the server did not answer: no stale utilisation
  ) &
  echo $! > "dashboard/.fetch_$h.pid"
}
MLML_Q="squeue -u daehan -h -o '%i|%j|%T|%b|%M|%N|%n' 2>/dev/null && echo SQUEUE_OK"   # read only: my jobs on the whole cluster (id|name|state|GPUs|elapsed|node|requested node)
MLML_M='( cd /work/daehan/Square_Attention 2>/dev/null && find logs -maxdepth 4 -name "*.log" -mmin -5 2>/dev/null | while read -r f; do m=$(tail -c 20000 "$f" | grep -oE " mem [0-9.]+ ?Gi?B" | tail -1 | grep -oE "[0-9.]+" | head -1); [ -n "$m" ] && echo "MEM|$f|$m"; done ); true'   # read only, no Slurm: the GPU memory each live run logs on its step lines ("mem 6.3GB"), runs written in the last 5 minutes
fetch_mlml() {                                                    # MLML lab servers (hinton, bengio, lecun), read only, at most once a minute, in the background.
  now=$(date +%s); last=$(cat dashboard/.mlml_at 2>/dev/null || echo 0)   # The three share one Slurm queue: one squeue per minute (on the first server that answers), the others only answer
  [ $((now - last)) -ge 60 ] || return 0
  if [ -f dashboard/.fetch_mlml.pid ] && kill -0 "$(cat dashboard/.fetch_mlml.pid)" 2>/dev/null; then return 0; fi
  echo "$now" > dashboard/.mlml_at
  (
    q=0
    for s in hinton bengio lecun; do
      if [ $q = 0 ]; then c="echo MLML_OK; $MLML_Q; $MLML_M"; else c="echo MLML_OK; $MLML_M"; fi
      X=$(TO 45 scripts/mlml.sh "$s" run "$c" 2>/dev/null)
      case "$X" in *MLML_OK*) date +%s > "dashboard/.mlml_ok_$s"; printf '%s\n' "$X" | grep '^MEM|' > "dashboard/.mlml_mem_$s" ;; *) date +%s > "dashboard/.mlml_fail_$s" ;; esac   # .mlml_fail_<s> newer than .mlml_ok_<s>: 연결 안 됨
      case "$X" in *SQUEUE_OK*) [ $q = 0 ] && { printf '%s\n' "$X" | grep -v -e '^MLML_OK$' -e '^SQUEUE_OK$' -e '^MEM|' > dashboard/.mlml_squeue.tmp; mv dashboard/.mlml_squeue.tmp dashboard/.mlml_squeue; printf '%s %s\n' "$(date +%s)" "$s" > dashboard/.mlml_squeue_at; q=1; } ;; esac
    done
  ) &
  echo $! > dashboard/.fetch_mlml.pid
}
while true; do
  fetch cs103; fetch penguin; fetch_mlml
  sleep 25                                                        # one cycle: the page follows each server's latest answer within about 30 s
  G=$(cat dashboard/.gpus_cs103 2>/dev/null); GP=$(cat dashboard/.gpus_penguin 2>/dev/null)
  (scripts/backup.sh >/dev/null 2>&1 &)                           # results and run logs copied from both servers, at most every ten minutes
  (scripts/dashcheck.sh >/dev/null 2>&1 &)                        # server-versus-page cross-check, written to dashboard/sync_problems.txt
  .venv_dash/bin/python - dashboard/.runs_cs103.json dashboard/.runs_penguin.json "$G" "$GP" <<'PY'
import glob, json, re, sys, time
from datetime import datetime, timedelta, timezone
a, b, g = sys.argv[1:4]
gp = sys.argv[4] if len(sys.argv) > 4 else ""
def load(s, host):
    try:
        rs = json.loads(open(s).read())
    except Exception:
        rs = []
    for r in rs:
        r["host"] = host
    return rs
runs = load(a, "cs103") + load(b, "penguin")
TAG_MAP = {"1.0_A": "0.4_C"}                                       # runs started before the renaming still write to their old log folder
for r in runs:
    if r["tag"] in TAG_MAP:
        r["log_tag"], r["tag"] = r["tag"], TAG_MAP[r["tag"]]
import os as _os
HOSTS = {}
for _h in ("cs103", "penguin"):                                   # last successful contact per server; more than 2 minutes without one = unreachable
    try:
        _t = float(open(f"dashboard/.ok_{_h}").read().strip())
    except Exception:
        try:
            _t = _os.path.getmtime(f"dashboard/.runs_{_h}.json")
        except Exception:
            _t = 0.0
    HOSTS[_h] = dict(ok_ts=int(_t), ok_at=datetime.fromtimestamp(_t, timezone(timedelta(hours=9))).strftime("%H:%M") if _t else "", unreachable=bool(time.time() - _t > 120))
for r in runs:                                                    # a run last seen running on a server that no longer answers is "lost", never "running"
    if HOSTS.get(r.get("host"), {}).get("unreachable") and r.get("status") == "running":
        r["orig_status"], r["status"] = "running", "lost"
if HOSTS["penguin"]["unreachable"]:
    gp = ""
penguin_hw = {}
try:                                                              # "2026-11-28T22:11:34+0900 gpu_temp_c=70 … hottest_zone_c=74.8 …": temperatures and the line's age
    _m = re.search(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d{4}) ([^;]*)", gp)
    if _m:
        _t = datetime.strptime(_m.group(1), "%Y-%m-%dT%H:%M:%S%z").timestamp(); _kv = dict(re.findall(r"(\w+)=([-\w.]+)", _m.group(2)))
        penguin_hw = dict(ts=int(_t), age_s=int(time.time() - _t), hottest_zone_c=float(_kv["hottest_zone_c"]) if "hottest_zone_c" in _kv else None, gpu_temp_c=float(_kv["gpu_temp_c"]) if "gpu_temp_c" in _kv else None)
except Exception:
    penguin_hw = {}
if HOSTS["cs103"]["unreachable"]:
    g = ""
for r in runs:                                                    # v1..., v2... = superseded versions (fixed and rerun under a new group): kept, never counted
    if re.match(r"v\d", r.get("group") or ""):
        r["orig_status"], r["status"] = r["status"], "superseded"
import nbformat
notes, problems = [], []
REQ = {"period": ["version", "status"], "candidate": ["version", "status", "parent"]}
for f in sorted(glob.glob("notes/*/*.md")):
    t = open(f).read()
    fm = dict(re.findall(r'^(\w+): "?([^"\n]*)"?$', t.split("---")[1], re.M)) if t.startswith("---") else {}
    body = t.split("---", 2)[-1] if t.startswith("---") else t
    title = re.search(r"^# (.+)$", body, re.M)
    sec = {}
    for k in ("아이디어", "실험", "결과", "분석", "개선점"):                # text after "**k.**" up to the next "**...**" heading; empty if none
        m = re.search(rf"\*\*{k}\.\*\*[ \t]*(.*?)(?=\n\s*\*\*(?:아이디어|실험|결과|분석|개선점)\.\*\*|\Z)", body, re.S)   # only the five fixed labels split sections
        sec[k] = m.group(1).strip() if m else ""
    kind = fm.get("type", "")
    for k in REQ.get(kind, []):
        if not fm.get(k) and not (k == "parent" and kind == "period"):
            problems.append(f"{f}: frontmatter에 {k}가 없다")
    nb, steps, grid, grid_main, src = None, None, None, None, ""
    if kind == "candidate":
        cands = glob.glob(f"code/{fm.get('version', 'x')[:3]}/{fm.get('version', 'x')} *.ipynb")
        if fm.get("status") not in ("planned", "building") and not cands and fm.get("version", "").split("_")[0] != "0.0":
            problems.append(f"{f}: 같은 버전의 노트북이 code/에 없다")
        if cands:
            nb = cands[0]
            src = "\n".join(c.source for c in nbformat.read(nb, 4).cells if c.cell_type == "code")
            fl = re.search(r'^FLAGS = "(.*)"$', src, re.M)
            if fl:
                m = re.search(r"--steps (\d+)", fl.group(1)); steps = int(m.group(1)) if m else 30000
                gm = re.search(r"^GRID = (.*)$", src, re.M)
                try:
                    gl = eval(gm.group(1)) if gm else None
                    grid = len(gl) if gl else None
                    grid_main = sum(1 for x in gl if x.get("seed", 0) < 5) if gl else None
                except Exception:
                    grid = None
    task, models = None, {}
    try:                                                          # what the notebook trains or measures, from its flags: the page's fallback before any run exists
        if nb:
            if re.search(r'^FLAGS = ""', src, re.M) and not re.search(r"^GRID = ", src, re.M):
                task = "cost"
            elif "--preset" in src:
                task = "lm"
            elif "--square_layers" in src or "--tokens_per_step" in src:
                task = "chain"
            elif "--n_names" in src or re.search(r"--model (tied|gdn|gdp|tf|delta)", src):
                task = "synth"
    except Exception:
        task = None
    try:                                                          # the note's model tables: `code` | plain description | ... (| seed |) -> {code: {desc, seeds}}
        hdr = None
        for l in body.splitlines():
            if not l.lstrip().startswith("|"):
                hdr = None
                continue
            cells = [x.strip() for x in l.strip().strip("|").split("|")]
            if re.match(r"^:?-{2,}", cells[0] or ""):
                continue
            ci = next((i for i, x in enumerate(cells) if re.match(r"^`[\w.\-]+`$", x)), None)   # the code may sit in any column
            m = re.match(r"^`([\w.\-]+)`$", cells[ci]) if ci is not None else None
            if m and len(cells) > 1:
                if m.group(1) not in models:
                    if ci == 0:
                        desc = cells[1]
                    else:                                          # "| Square 층 + ③ | 반복 횟수 흔들기 | `square_rsample` |": the name, its circled number spelled out
                        desc = cells[0]
                        if re.search("[①-⑳]", desc) and ci > 1:
                            desc = re.sub("[①-⑳]+", cells[1], desc, count=1)
                    e = dict(desc=desc[:200])
                    si = next((i for i, h in enumerate(hdr or []) if re.search(r"seed", h, re.I)), None)
                    if si is not None and si < len(cells) and re.match(r"^\d+$", cells[si]):
                        e["seeds"] = int(cells[si])
                    models[m.group(1)] = e
            elif hdr is None:
                hdr = cells
    except Exception:
        models = {}
    try:
        import os as _os
        diagram = _os.path.exists(f"dashboard/figs/{fm.get('version', '')}.svg")
    except Exception:
        diagram = False
    probs = []
    try:                                                          # a notebook that trains one model per problem: its problem codes in order (PROBLEM_NAMES = ["chain"] + list(PROBLEM_GEN)), named by the note's numbered list of the same length
        pm = re.search(r"^PROBLEM_NAMES = \[([^\]]*)\](?:\s*\+\s*list\((\w+)\))?", src, re.M)
        if pm:
            codes = re.findall(r'"(\w+)"', pm.group(1))
            if pm.group(2):
                dm = re.search(r"^" + pm.group(2) + r" = \{(.*?)^\}", src, re.M | re.S)
                codes += re.findall(r'^    "(\w+)":', dm.group(1), re.M) if dm else []
            for blk in re.findall(r"((?:^\d+\. \*\*[^*\n]+\*\*.*\n?)+)", body, re.M):
                names = [x.strip().rstrip(".") for x in re.findall(r"^\d+\. \*\*([^*\n]+)\*\*", blk, re.M)]
                if len(codes) > 1 and len(names) == len(codes):
                    probs = [[a, b] for a, b in zip(codes, names)]
                    break
    except Exception:
        probs = []
    notes.append(dict(file=f, type=kind, version=fm.get("version", ""), status=fm.get("status", ""), parent=fm.get("parent", ""), conds=fm.get("conds", "64:64,32:64"), seeds=fm.get("seeds", "0,1,2,3,4"),
                      title=title.group(1) if title else f, headline=fm.get("headline", ""), verdict=fm.get("verdict", ""), gain_s=fm.get("gain_s", ""), adopt_s=fm.get("adopt_s", ""), idea_s=fm.get("idea_s", ""), exp_s=fm.get("exp_s", ""), analysis_s=fm.get("analysis_s", ""), next_s=fm.get("next_s", ""), wait_s=fm.get("wait_s", ""), idea=sec["아이디어"], exp=sec["실험"],
                      result=sec["결과"], analysis=sec["분석"], next=sec["개선점"], notebook=nb, steps=steps, grid=grid, grid_main=grid_main if grid_main is not None else (int(fm["runs_planned"]) if str(fm.get("runs_planned", "")).isdigit() else None), task=task, models=models, diagram=diagram, problems=probs))
_nbm = {n["version"]: _os.path.getmtime(n["notebook"]) for n in notes if n.get("notebook") and _os.path.exists(n["notebook"])}
for r in runs:                                                    # a run that failed before its notebook was last changed failed under the old code: the fixed notebook reruns it, so it is replaced, never counted
    if r.get("status") == "error" and r.get("kind") != "nb" and r["tag"] in _nbm and r.get("mtime") and r["mtime"] < _nbm[r["tag"]]:
        r["orig_status"], r["status"] = "error", "replaced"
for nbp in sorted(glob.glob("code/*/*.ipynb")):
    v = nbp.split("/")[-1].split(" ")[0]
    if "_" in v and not any(n["version"] == v for n in notes) and not v.startswith("0.0"):
        problems.append(f"{nbp}: 같은 버전의 노트가 notes/에 없다")
import csv, os
KST = timezone(timedelta(hours=9))
LOG = list(csv.DictReader(open("notes/research_log.csv")))
FINAL = {"keep", "best-so-far", "partial", "rejected", "done", "adopted", "replaced"}
for n in notes:                                                   # stage from facts: notebook, verification log, server runs
    if n["type"] != "candidate" or n["status"] in FINAL or n["version"].startswith("0.0"):
        continue
    cur = [r for r in runs if r["tag"] == n["version"] and not re.match(r"v\d", r.get("group", "")) and r.get("status") not in ("idle", "paused", "cancelled", "replaced")]   # v1... = superseded versions, shown but not counted
    ver = [x for x in LOG if x["kind"] == "verify" and x["exp"] == n["version"]]
    inc = [x for x in LOG if x["kind"] == "incident" and x["exp"] == n["version"] and x.get("status") != "done"]   # resolved incidents do not count
    # an incident logged after the last passed verification: the code is being fixed, whatever the old runs say
    reworking = bool(inc) and (not ver or inc[-1]["time_kst"] >= ver[-1]["time_kst"]) and not any(r["status"] == "running" for r in cur)
    if reworking:
        st = "fixing"
    elif cur:
        sts = {r["status"] for r in cur}
        st = "running" if "running" in sts else ("analyzing" if sts <= {"done"} else ("stopped" if sts <= {"stopped", "done", "error"} and "stopped" in sts else "running"))
    elif n["notebook"]:
        st = "verifying"
        if ver:
            t = datetime.strptime(ver[-1]["time_kst"][:16], "%Y-%m-%d %H:%M").replace(tzinfo=KST).timestamp()
            if ver[-1]["status"] == "fail":
                st = "fixing"
            elif os.path.getmtime(n["notebook"]) <= t + 90:
                st = "verified"
    else:
        st = n["status"] if n["status"] in ("planned", "building") else "planned"
    n["status_note"], n["status"] = n["status"], st
import hashlib
STAGE_CLS = {"실행 중": "run", "끝남": "ok", "중간에 멈춤": "stop", "문서만 있음 · 노트북 만드는 중": "idea", "독립 검증 중": "mid", "독립 검증 통과 · 실행 대기": "wait",
             "독립 검증에서 문제가 나와 고치는 중": "fix", "검증 뒤 노트북이 바뀌어 다시 검증하는 중": "mid", "일부 끝남 · 나머지 대기": "wait", "분석 중": "ana", "오류로 멈춤": "bad", "멈춤": "stop",
             "실행 대기": "wait", "측정 중 · 곧 실행": "run", "다음 단계 대기": "wait", "보류": "stop", "준비 중": "gray", "서버 응답 없음": "bad", "다음 기간으로 넘김": "gray", "모델 전체 측정으로 넘김": "gray"}
PERIOD_DONE = {n["version"] for n in notes if n["type"] == "period" and n["status"] == "done"}   # closed periods: a held candidate there was carried to the next period
for r in runs:                                                    # an error of a closed period is history, not a live error: kept as stopped with its message
    if r.get("status") == "error" and str(r.get("tag", "")).split("_")[0] in PERIOD_DONE:
        r["orig_status"], r["status"] = "error", "stopped"
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
FINALV = set()                                                    # candidates with a final standard result record (not interim) on any server
for _f in glob.glob("backup/*/results/result_*.jsonl"):
    try:
        for _l in open(_f, errors="replace").read().splitlines():
            try:
                _r = json.loads(_l)
            except Exception:
                continue
            if isinstance(_r, dict) and _r.get("kind") == "result" and _r.get("version") and not _r.get("interim") and _r.get("value") is not None:
                FINALV.add(_r["version"])
    except Exception:
        pass
for n in notes:                                                   # the note's own status field is only the page's fallback when this fails
    if n["type"] != "candidate":
        continue
    try:
        v = n["version"]
        rs = [r for r in runs if r["tag"] == v and r.get("status") not in ("superseded", "cancelled", "replaced")]
        tr = [r for r in rs if r.get("kind") != "nb"]
        live = any(r.get("status") == "running" for r in rs)
        verdict, note_st = n.get("verdict") or "", n.get("status_note", n["status"])
        decided = bool(verdict and not re.search("진행 중|다시 실행|검증 중|준비 중|실행 중|대기|판정 전|^중간", verdict)) or (not verdict and note_st in FINAL)
        between = False                                           # "실행 중" needs a live process; a notebook between two phases is waiting
        earlier = bool(tr) or any(r.get("kind") == "nb" and (r.get("status") == "done" or r.get("verdict") or r.get("table")) for r in rs)
        okd = lambda r: r.get("status") == "done" or (r.get("kind") == "nb" and bool(r.get("verdict") or r.get("table")))
        vr = None
        if os.path.exists(f"dashboard/verify/{v}.json"):
            try:
                vr = json.load(open(f"dashboard/verify/{v}.json"))
            except Exception:
                vr = None
        nbp = n.get("notebook"); sha = _sha256(nbp) if nbp and os.path.exists(nbp) else None
        vv = str((vr or {}).get("verdict", "")).upper(); same = bool(vr) and vr.get("notebook_sha256") == sha
        lost = [r for r in rs if r.get("status") == "lost"]
        if live:
            st, why = "실행 중", ""
        elif not decided and any(r.get("wait") == "quiet card" for r in rs):   # alive, but waiting for a quiet card before it measures: an existing stage word, with the reason
            st, why = "실행 대기", "노트북은 떠 있고, 측정에 쓸 조용한 카드(다른 실행이 없는 카드)가 빌 때까지 기다린다."
        elif lost and not decided:
            _hs = HOSTS.get(lost[0].get("host"), {})
            st, why = "서버 응답 없음", f"{lost[0].get('host')} 응답 없음 · 마지막 확인 {_hs.get('ok_at', '')}"
        elif str(n.get("headline", "")).startswith("넘김:"):     # closed without a verdict: its question is now measured on the whole model (the headline's first sentence says what was done)
            hl = str(n.get("headline", "")).strip()[3:].strip()
            st, why = "모델 전체 측정으로 넘김", (hl.split(". ")[0].rstrip(".") + "." if hl else "판정 없이 닫고, 같은 질문을 모델 전체 측정에서 잰다.")
        elif decided:
            nd = sum(1 for r in rs if okd(r)); ns_ = sum(1 for r in rs if r.get("status") == "stopped" and not okd(r))
            st, why = ("끝남", "판정이 나서 남은 실행을 멈췄다.") if ns_ > nd else ("끝남", "판정이 났다.")   # judged: the verdict chip speaks; stopped runs only in the reason (08:36 audit)
        elif note_st in ("hold", "on_hold") or str(n.get("headline", "")).startswith("보류"):   # put on hold by decision (the note says why): stopped, with its reason
            hl = str(n.get("headline", "")).strip()
            st, why = ("멈춤" if tr else "보류"), (hl.split(". ")[0].rstrip(".") + "." if hl.startswith("보류") else "보류: 판정 없이 실행을 멈춰 두었다.")   # put on hold before any run started: 보류; runs were started and then stopped: 멈춤
            if v.rsplit("_", 1)[0] in PERIOD_DONE:                  # its period is closed: carried to the next period, not a stop of this board
                st = "다음 기간으로 넘김"
        elif note_st == "stopped" and rs:                            # main stopped the remaining runs on purpose (2026-11-29): the verdict is written from the finished seeds
            st, why = "분석 중", "남은 실행을 일부러 멈췄고, 끝난 seed로 판정을 쓰는 중이다."
        elif note_st == "planned" and sha:                           # a verified notebook deliberately deferred (the note says to what): not waiting for a GPU
            st, why = "준비 중", "검증은 통과했고, 먼저 끝나야 하는 실험의 결과가 나올 때까지 실행을 미뤄 두었다."
        elif tr and not live and v in FINALV and not any(r.get("status") == "error" for r in tr):   # runs are over and the notebook wrote its final result record: the verdict is being written, whatever the verification log says
            st, why = "분석 중", "실행이 모두 끝났고 최종 결과 기록이 나왔다. 판정을 노트에 옮기는 중이다."
        elif sha and not live and not (tr and all(r.get("status") == "done" for r in tr)) and [x for x in LOG if x.get("kind") == "incident" and x.get("status") != "done" and (x.get("exp") == v or str(x.get("title", "")).startswith(v + " ")) and x.get("time_kst", "") >= "2026-11-29 03:30"]:   # a run stopped as invalid (open incident): the stage says why and where the fixed version stands
            _ic = [x for x in LOG if x.get("kind") == "incident" and x.get("status") != "done" and (x.get("exp") == v or str(x.get("title", "")).startswith(v + " "))][-1]
            _vf = [y for y in LOG if y.get("kind") == "verify" and y.get("exp") == v and y.get("time_kst", "") >= _ic.get("time_kst", "")]
            _m = re.search(r"반복 [\d·]+번에서 NaN", str(_ic.get("title", "")) + " " + str(_ic.get("detail", "")))
            _pre = f"앞 판은 {_m.group(0)[:-len(' NaN')]} 손실이 숫자가 아닌 값이 되어 판정에 쓸 수 없어 멈췄고, " if _m else "앞 판은 판정에 쓸 수 없어 멈췄고, "
            if not _m and re.search(r"측정이 막힘|측정을 시작하지 못", str(_ic.get("title", ""))):   # the incident is a blocked memory measurement (0.9_G, 2026-11-29): no run was started, nothing was invalid
                _pre = "앞 판은 메모리 측정을 시작하지 못했고, "
            if not _m and re.search(r"prep 실패|데이터 준비.*(실패|멈)", str(_ic.get("title", ""))):   # the data preparation of the notebook failed (0.9_F, 2026-11-29): no training run was started
                _pre = "앞 판은 데이터 준비에서 멈췄고, "
            if _vf and re.search(r"PASS", str(_vf[-1].get("title", ""))):
                st, why = "독립 검증 통과 · 실행 대기", _pre + "고친 판이 독립 검증을 통과해 실행을 기다린다."
            elif same and vv == "PASS":                               # the notebook is still the verified version that failed: it is being fixed, no new version yet (0.9_F, 2026-11-29)
                st, why = "오류로 멈춤", _pre + "노트북을 고치는 중이다. 고친 판은 다시 독립 검증을 받는다."
            else:
                st, why = "독립 검증 중", _pre + "고친 판을 독립 검증하는 중이다."
        elif not sha and note_st == "planned":                     # no notebook and the note says planned: nobody is building it yet, so the stage follows the note (never "만드는 중")
            st, why = "준비 중", "노트만 있고 노트북은 아직 만들기 시작하지 않았다."
        elif not sha:
            st, why = "문서만 있음 · 노트북 만드는 중", "노트는 있고 노트북 파일은 아직 없다."
        elif vv == "PASS" and not same:
            st, why = "검증 뒤 노트북이 바뀌어 다시 검증하는 중", "독립 검증을 통과한 뒤 노트북 파일이 바뀌어 다시 검증해야 한다."
        elif vv == "FAIL" and same:
            st, why = "독립 검증에서 문제가 나와 고치는 중", "독립 검증에서 문제가 나와 노트북을 고치는 중이다."
        elif vv == "FAIL":
            st, why = "독립 검증 중", "검증에서 나온 문제를 고친 노트북을 다시 검증하는 중이다."
        elif earlier:
            pend = (n.get("grid_main") or 0) - len([r for r in tr if r.get("status") == "done"]) if tr else 1
            if any(r.get("status") == "error" for r in tr):
                st, why = "오류로 멈춤", "실행이 오류로 멈췄다."
            elif pend > 0:
                st, why = "다음 단계 대기", ("실행을 맡은 노트북이 일시 정지되어 있다. 이미 시작한 실행은 끝났고 다음 실행을 기다린다." if any(r.get("status") == "paused" for r in rs)
                                            else "앞 단계 실행은 끝났고 다음 실행을 기다린다. 지금 도는 프로세스는 없다.")
            elif any(r.get("status") == "error" for r in tr):
                st, why = "오류로 멈춤", "실행이 오류로 멈췄다."
            elif all(r.get("status") == "done" for r in tr):
                st, why = "분석 중", "실행이 모두 끝나 결과를 분석하는 중이다."
            else:
                st, why = "멈춤", "실행이 멈췄고 지금 도는 것은 없다."
        elif vv == "PASS" and same and any(r.get("phase_exit") == 0 for r in rs):   # a phase in its own log (data preparation, memory probe) ended with exit 0 and nothing runs now: the next phase waits (0.9_C, 2026-11-29)
            _ph = max((r for r in rs if r.get("phase_exit") == 0), key=lambda r: r.get("mtime") or 0)
            st, why = "다음 단계 대기", "앞 단계(" + {"prep": "데이터 준비", "measure": "측정", "probe": "메모리 측정"}.get(_ph.get("phase"), "준비") + ")는 끝났고 다음 실행을 기다린다. 지금 도는 프로세스는 없다."
        elif vv == "PASS" and [x for x in LOG if x.get("kind") == "launch" and x.get("exp") == v]:   # 2026-11-29 13:45: launched, still in its memory measurement (no run record yet)
            st, why = "측정 중 · 곧 실행", "실행을 띄웠다. 지금은 메모리를 재는 단계이고, 측정이 끝나면 런처가 실행을 시작한다."
        elif vv == "PASS":                                           # waiting to start: the note's headline when it states when and where it starts ("검증을 통과했고 곧 시작한다. …")
            hl = str(n.get("headline", "")).strip()
            st, why = "실행 대기", (hl if hl.startswith("검증을 통과") else "독립 검증을 통과했고 실행을 기다린다.")
        else:
            st, why = "독립 검증 중", "노트북을 독립 검증하는 중이다. 통과하면 실행한다."
        n.update(stage=st, stage_cls=STAGE_CLS.get(st, "gray"), stage_why=why, stage_between=bool(between), nb_sha256=sha)
    except Exception as e:
        problems.append(f"{n.get('version')}: 단계 계산 실패 {e}")
tags = {r["tag"] for r in runs}
for n in notes:
    if n["type"] == "candidate" and n["grid"] and n["version"] in tags:
        k = len({r["name"] for r in runs if r["tag"] == n["version"]})
        if k > n["grid"]:
            problems.append(f"{n['version']}: 실행 로그 {k}개가 노트북 GRID {n['grid']}개보다 많다")
now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")
base = {}
for line in open("results/res_server.jsonl"):
    r = json.loads(line)
    if r.get("tag") == "e10" and r["model"] == "tied":               # 0.0 records of every (lines, state size), with seeds
        base.setdefault(f'{r["n"]}_{r["d"]}', []).append(dict(ind=r["acc_in_dist"], deep=r["acc_deep"], byr=r.get("acc_deep_by_squarings"), seed=r["seed"]))
open("dashboard/problems.txt", "w").write("\n".join(problems))
limits_md = open("notes/한계 현황.md").read() if os.path.exists("notes/한계 현황.md") else ""
def model_cost():
    """Whole-model training-step measurements (bench and probe records copied back from the servers): each model with
    Square layers against the model without them, measured in the same session with the same batch."""
    out = []
    for f in sorted(glob.glob("backup/*/results/*.jsonl")):
        host, groups = f.split("/")[1], {}
        try:
            lines = open(f, errors="replace").read().splitlines()
        except Exception:
            continue
        for l in lines:
            try:
                r = json.loads(l)
            except Exception:
                continue
            if not isinstance(r, dict) or r.get("oom") or r.get("smoke") or "n_square" not in r:
                continue
            try:
                if r.get("kind") == "bench" and r.get("step_ms_median"):
                    key, ms, bs = ("bench", r.get("tag"), r.get("bench_id")), float(r["step_ms_median"]), r.get("bs")
                elif r.get("step_s") and r.get("preset"):
                    key, ms, bs = ("probe", r.get("tag"), r.get("preset"), r.get("micro_bs"), r.get("grad_ckpt")), 1000 * float(r["step_s"]), r.get("micro_bs")
                else:
                    continue
                groups.setdefault(key, []).append(dict(tag=r.get("tag"), host=host, gpu=r.get("gpu"), params=r.get("params"), n_square=int(r.get("n_square") or 0),
                                                       hops_r=r.get("hops_r"), row=str(r.get("row") or r.get("variant") or r.get("square_spec") or ""),
                                                       aux=float(r.get("hop_aux") or 0), bs=bs, ms=round(ms, 2)))
            except Exception:
                continue
        for key, rs in groups.items():
            base = [x for x in rs if x["n_square"] == 0 and x["row"] in ("", "gdn", "none")]
            if not base:
                continue
            for x in rs:
                if x["n_square"] > 0:
                    out.append(dict(x, ratio=round(x["ms"] / base[-1]["ms"], 3), kind=key[0]))
    return out

def bench_recs():
    """Per candidate, its judged measurement run as recorded on the server (backup/<host>/results/cost_<tag>_<host>.jsonl, copied back
    by the backup): the last verdict record, and the whole-model rows (kind model) and one-token generation rows (kind decode, batch 1,
    graph mode) of the same code written up to that verdict. Quick and smoke runs are left out."""
    out = {}
    for f in sorted(glob.glob("backup/*/results/cost_*.jsonl")):
        host = f.split("/")[1]
        try:
            recs = []
            for l in open(f, errors="replace").read().splitlines():
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if isinstance(r, dict) and r.get("tag") and not r.get("quick") and not r.get("smoke"):
                    recs.append(r)
            vs = [r for r in recs if r.get("kind") == "verdict"]
            if not vs:
                continue
            v = vs[-1]
            tag, vt = v["tag"], str(v.get("time", ""))
            if tag in out and out[tag]["time"] >= vt:
                continue
            ch = v.get("code_hash")
            same = [r for r in recs if r.get("tag") == tag and (ch is None or r.get("code_hash") == ch) and str(r.get("time", "")) <= vt]
            model, dec, bench, comp = {}, {}, {}, None
            for r in same:
                if r.get("kind") == "bench" and r.get("fwd_bwd_ms") is not None:          # layer timings: the latest per (heads, width, context, implementation, repetitions)
                    bench[(r.get("H"), r.get("d"), r.get("T"), r.get("method"), r.get("r"))] = {k: r.get(k) for k in ("H", "d", "T", "method", "r", "fwd_bwd_ms")}
                elif str(r.get("kind", "")).endswith("compile_summary"):                     # which implementation steps compiled, and why not
                    comp = {k: r.get(k) for k in ("time", "compile_ok", "why")}
                if r.get("kind") == "model":
                    model[json.dumps([r.get("shape"), r.get("label"), r.get("r"), r.get("impl"), bool(r.get("aux")), r.get("row"), r.get("places"), r.get("T"), r.get("B"), r.get("n"), r.get("when")], ensure_ascii=False, default=str)] = {k: r.get(k) for k in ("shape", "label", "spec", "r", "impl", "aux", "step_ms_median", "error", "time", "row", "places", "T", "B", "n", "when", "ms", "skipped")}   # 0.7_E on: rows named by row/places/T/B and repetitions n, with their median step "ms"
                elif r.get("kind") == "decode" and r.get("B") == 1 and r.get("mode") == "graph":
                    dec[(r.get("method"), r.get("impl"), r.get("n"), r.get("T"))] = {k: r.get(k) for k in ("method", "impl", "n", "T", "ms", "error")}
            vv = {k: x for k, x in v.items() if (not isinstance(x, (dict, list)) or k in ("ratios", "level_ok")) and k not in ("notebook",)}
            out[tag] = dict(host=host, time=vt, verdict=vv, model=list(model.values()), decode=list(dec.values()), bench=list(bench.values()), compile=comp)
        except Exception:
            continue
    return out

try:
    bench = bench_recs()
except Exception:
    bench = {}
try:                                                              # the page file's version: an open tab compares it with the one it loaded and reloads itself once after a deploy
    _st = os.stat("dashboard/index.html"); page_stamp = f"{int(_st.st_mtime)}-{_st.st_size}"
except Exception:
    page_stamp = ""
try:
    mcost = model_cost()
except Exception:
    mcost = []
def std_results():
    """The standard result records (period 0.7 on): results/result_<tag>_<host>.jsonl on the servers, copied back by the backup.
    One line per verdict or interim update: version, limit, metric, value, compare, target, seeds, interim, verdict, time."""
    out = []
    for f in sorted(glob.glob("backup/*/results/result_*.jsonl")):
        host = f.split("/")[1]
        try:
            lines = open(f, errors="replace").read().splitlines()
        except Exception:
            continue
        for l in lines:
            try:
                r = json.loads(l)
            except Exception:
                continue
            if isinstance(r, dict) and r.get("kind") == "result" and r.get("version"):
                out.append(dict({k: r.get(k) for k in ("version", "limit", "metric", "value", "compare", "target", "better", "setting", "seeds", "interim", "verdict", "time", "report_only", "solves_limit")}, host=host))
    return out
try:
    sres = std_results()
except Exception:
    sres = []
def mlml_state():
    """MLML lab servers (hinton, bengio, lecun), from the collector's read-only polls: whether each answered, and my Slurm jobs
    (one squeue of the whole cluster, assigned to a server by its node, or by the requested node while it waits)."""
    tnow, hm = time.time(), lambda t: datetime.fromtimestamp(t, KST).strftime("%H:%M") if t else ""
    def ts(p):
        try:
            return float(open(p).read().split()[0])
        except Exception:
            return 0.0
    out = dict(limit=4, servers={}, total=None, squeue_at="", squeue_from="", other=[])
    for s in ("hinton", "bengio", "lecun"):
        ok, bad = ts(f"dashboard/.mlml_ok_{s}"), ts(f"dashboard/.mlml_fail_{s}")
        out["servers"][s] = dict(reachable=bool(ok and ok >= bad and tnow - ok < 200), ok_at=hm(ok), jobs=None, gpus=None)
    try:
        _a = open("dashboard/.mlml_squeue_at").read().split()
        at, frm = float(_a[0]), (_a[1] if len(_a) > 1 else "")
    except Exception:
        at, frm = 0.0, ""
    if at and tnow - at < 200:                                    # a job list older than about three polls is not shown as current
        jobs = []
        for l in open("dashboard/.mlml_squeue", errors="replace").read().splitlines():
            p = l.strip().split("|")
            if len(p) < 7 or not p[0].strip():
                continue
            m = re.search(r"gpu(?::[\w.-]+)?[:=](\d+)", p[3])
            node = p[5] if p[5] and p[5] not in ("(null)", "n/a") else p[6]
            jobs.append(dict(id=p[0].strip(), name=p[1].strip(), state=p[2].strip(), gpus=int(m.group(1)) if m else 0, elapsed=p[4].strip(), node=node.strip()))
        out.update(total=sum(j["gpus"] for j in jobs), squeue_at=hm(at), squeue_from=frm)
        for s, x in out["servers"].items():
            x["jobs"] = [j for j in jobs if re.search(rf"\b{s}\b", j["node"])]
            x["gpus"] = sum(j["gpus"] for j in x["jobs"])
        out["other"] = [j for j in jobs if not any(re.search(rf"\b{s}\b", j["node"]) for s in out["servers"])]
        for s, x in out["servers"].items():                         # GPU memory the job's own runs log (step lines "mem 6.3GB", runs written in the last 5 minutes): summed per job when the job's version is the only one of its kind on that server
            mem = []
            if x["reachable"] and tnow - ts(f"dashboard/.mlml_ok_{s}") < 200:
                try:
                    mem = [l.split("|") for l in open(f"dashboard/.mlml_mem_{s}", errors="replace").read().splitlines() if l.count("|") == 2]
                except Exception:
                    mem = []
            vers = [(re.match(r"sa_(\d+\.\d+_[A-Z])", j["name"]) or [None, None])[1] for j in x["jobs"]]
            for j, v in zip(x["jobs"], vers):
                if v and j["state"] == "RUNNING" and vers.count(v) == 1:
                    vals = [float(m[2]) for m in mem if re.search(rf"/{re.escape(v)}(?:_[^/]*)?/", m[1]) and re.match(r"^[\d.]+$", m[2])]
                    if vals:
                        j["mem_gb"], j["mem_runs"] = round(sum(vals), 1), len(vals)
    return out
try:
    mlml = mlml_state()
except Exception:
    mlml = None
json.dump(dict(updated=now, gpus=g, gpus_penguin=gp, penguin_hw=penguin_hw, hosts=HOSTS, runs=runs, notes=notes, baseline=base, limits_md=limits_md, model_cost=mcost, bench=bench, std_results=sres, page_stamp=page_stamp, mlml=mlml), open("dashboard/status.json.tmp", "w"), ensure_ascii=False)
import os; os.replace("dashboard/status.json.tmp", "dashboard/status.json")
PY
  sleep 5
done
