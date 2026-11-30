#!/bin/bash
# Live dashboard data: every 60 s, reads run status from cs103 and penguin and the candidate notes, writes dashboard/status.json.
#   dashboard/collect.sh &            (scripts/dashboard.sh starts it together with the web page)
cd "$(dirname "$0")/.."
REMOTE='python3 - <<"PY"
import glob, json, os, re
runs = []
ERR = r"Traceback|Killed|out of memory|OutOfMemoryError|non-finite|\bexit(?: code)? [1-9][0-9]*\b|exited with code [1-9][0-9]*|gate failed"   # a log whose tail carries one of these after its last step line has failed
import time as _t, getpass, subprocess
process_sample_at=_t.time()
try:
    PS = os.environ.get("DASH_PS_FIXTURE") or subprocess.run(["ps", "-u", getpass.getuser(), "-o", "pid=,ppid=,stat=,args="], capture_output=True, text=True, timeout=10).stdout   # DASH_PS_FIXTURE: a fake process list from the dashboard test (dashboard/test/checks.js); never set on the servers
except Exception:
    PS = ""
LIVE, PAUSED, CHILD = set(), set(), set()                           # runner alive / runner stopped (SIGSTOP, state T) / a child process of a runner alive
# DASH_PINNED_WORKER_START
def pinned_worker(command):
    words = command.split()
    if len(words) < 3 or not re.fullmatch(r"python(?:[0-9.]+)?", words[0].rsplit("/", 1)[-1]):
        return None
    script = re.fullmatch(r"(?:.*?/Square_Attention/tmp/nbrun|/data/daehan/tmp/nbrun)/nb_([0-9a-f]{64})_[0-9a-f]+[.]py", words[1])
    if not script or "--train" not in words or "--tag" not in words:
        return None
    flags = dict(zip(words, words[1:]))
    tag = flags.get("--tag", "")
    if not re.fullmatch(r"[0-9]+[.][0-9]+_[A-Z]", tag):
        return None
    if not ("--probe_configs" in words or (flags.get("--row") and
            re.search(r"/Square_Attention/ckpt/[0-9]+[.][0-9]+/" + re.escape(tag) + r"_", flags.get("--save", "")))):
        return None
    return tag, script.group(1)
# DASH_PINNED_WORKER_END
_procs = []
for _l in PS.splitlines():
    _p = _l.strip().split(None, 3)
    if len(_p) == 4:
        _m = re.search(r"nbrun/nb_([0-9]+\.[0-9]+_[A-Z])_\w+\.py", _p[3])
        _pinned = pinned_worker(_p[3]) if not _m else None
        if _m or _pinned:
            _procs.append((_p[0], _p[1], _p[2], _m.group(1) if _m else _pinned[0]))
_pids = {(_pid, _tag) for _pid, _pp, _st, _tag in _procs}
_args = {}                                                          # pid -> its command line, to read the launcher shell of a runner
for _l in PS.splitlines():
    _p = _l.strip().split(None, 3)
    if len(_p) == 4:
        _args[_p[0]] = _p[3]
EVALN = {}                                                          # per candidate: live runners started for evaluation only (their launcher shell sets NB_MODE=eval), e.g. the benchmark evaluations of 0.9_B on penguin (2026-11-29 20:3x: eight ran while the page said only 측정 중)
for _pid, _pp, _st, _tag in _procs:
    if (_pp, _tag) not in _pids and not _st.startswith("T") and re.search(r"\bNB_MODE=eval\b", _args.get(_pp, "")):
        EVALN[_tag] = EVALN.get(_tag, 0) + 1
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
        _pinned = pinned_worker(_p[3]) if not _m else None
        _tag = _m.group(1) if _m else _pinned[0] if _pinned else None
        if _tag:
            TRAINN[_tag] = TRAINN.get(_tag, 0) + 1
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
    txt = re.sub(r"^\d+\.\d+_[A-Z] \S+ (?=step \d+/\d+ (?:\S+ \d+ )*loss )", "", txt, flags=re.M)   # a notebook that starts its step lines with the candidate and the run (0.9_C fine-tuning: "0.9_C 0.8_J/gdn_s1 step 1700/1800 loss ..."): the same step line
    lm = re.search(r"^step \d+/\d+ (?:\S+ \d+ )*loss ", txt, re.M) is not None     # language-model log format
    if lm:
        sl = list(re.finditer(r"^step (\d+)/(\d+) (?:\S+ \d+ )*loss ([\d.]+)(.*)$", txt, re.M))
        last = sl[-1] if sl else None
        tps = re.search(r"([\d,]+) tok/s", last.group(4)) if last else None
        sec = re.search(r" t (\d+)s", last.group(4)) if last else None
        ev = re.findall(r"^[ \t]*eval step (\d+) val loss ([\d.]+) ppl ([\d.]+)([^\n]*)", txt, re.M)
        lm_curve=[]
        for st,loss,ppl,tail in ev:
            point=[int(st),float(loss),float(ppl)]
            score=re.search(r"\(filler 0\) ([\d.]+)",tail)
            if score:point.append(float(score.group(1)))
            lm_curve.append(point)
        tm = re.search(r"--(?:steps|total_steps) (\d+)", txt)
        step, total = (int(last.group(1)), int(last.group(2))) if last else (0, int(tm.group(1)) if tm else None)
    else:
        steps = re.findall(r"^step (\d+) loss ([\d.]+) acc ([\d.]+) t (\d+)s", txt, re.M)
        evals = re.findall(r"^   eval (\d+) in-dist \[([^\]]*)\] deep \[([^\]]*)\]", txt, re.M)
        tm = re.search(r"--steps (\d+)", txt)
        total = int(tm.group(1)) if tm else None
    _starts = [x.start() for x in re.finditer(r"^(?:rank \d+: GPU memory capped|fla version |row \S+.*\bparameters\b|first synthetic sequence)", txt, re.M)]   # a run started again in the same log: its status comes only from the part after its latest start (2026-11-29 08:3x: an old AssertionError above a resumed run flagged it)
    _cur = txt[_starts[-1]:] if _starts else txt
    if "RESULT" in txt or re.search(r"^\d+\.\d+_[A-Z]: \S+: done\s*$", txt, re.M):   # its own end line ("0.9_C: 0.8_J/gdn_s0: done") also means the run is over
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
                         curve=lm_curve, err=err, result=None, lm_result=scal or None, mtime=int(os.path.getmtime(f)), **keys))
    else:
        runs.append(dict(tag=tag, name=(group + "/" if group else "") + name, group=group, status=st, step=int(steps[-1][0]) if steps else 0, loss=float(steps[-1][1]) if steps else None,
                         acc=float(steps[-1][2]) if steps else None, sec=int(steps[-1][3]) if steps else 0,
                         curve=[[int(s), [float(x) for x in a.split(",") if x.strip()], [float(x) for x in b.split(",") if x.strip()]] for s, a, b in evals],
                         err=err, result=res, total=total, mtime=int(os.path.getmtime(f)), **keys))
# Public Qwen SFT writes separate row locks, eight-step progress lines, and one atomic final result.
def sft_queue():
    jobs={}
    root="/data/daehan/tmp/l09/"
    try:
        with open(root+"sched_state.txt") as h: launched={line.split()[0] for line in h if line.split()}
        with open(root+"queue.txt") as h:
            for line in h:
                w=line.split()
                if len(w)<8 or w[1]!="CMD" or not re.fullmatch(r"[0-9a-f]{64}",w[2]):continue
                family=re.fullmatch(r"(\d+\.\d+_[A-Z])([a-z][A-Za-z0-9_]*)?",w[3])
                if not family or not re.fullmatch(r"[A-Za-z0-9_-]+",w[4]):continue
                flags=dict(x.split("=",1) for x in w[7].split(",") if "=" in x)
                if any(k.endswith("_TASK") for k in flags):continue   # independent benchmarks of frozen weights have a separate result and phase
                row,seed,mode=flags.get("NB_ROW",""),flags.get("NB_SEED","0"),flags.get("NB_MODE","")
                if not re.fullmatch(r"[a-z][a-z0-9_]*",row) or not seed.isdigit() or mode not in ("probe","train"):continue
                tag=w[3] if os.path.isdir("results/sft_"+w[3]) else family[1]
                if not (os.path.isdir("results/sft_"+tag) or ("qwen" in w[4].lower() and "sft" in w[4].lower())):continue
                digest=w[2][:8]
                if family[2] and tag!=w[3]:
                    # An alternate optimizer implementation keeps the original logical SFT ID and its checkpoint lock.
                    logical=re.search(r"_sft_"+re.escape(row)+r"_(?:probe|train_s[0-9]+)_([0-9a-f]{8})$",w[4])
                    if not logical:continue
                    digest=logical[1]
                folder="results/sft_"+tag
                arm=flags.get("NB_ARM") or flags.get("NB_LAYOUT")
                if not arm:
                    matches={value for key,value in flags.items() if key!="NB_ROW" and re.fullmatch(r"[a-z][a-z0-9_]*",value) and os.path.isdir(os.path.join(folder,value))}
                    arm=next(iter(matches)) if len(matches)==1 else None
                if arm and re.fullmatch(r"[a-z][a-z0-9_]*",arm):row=row+" / "+arm
                jobs.setdefault(tag,{})[w[4]]=(row,int(seed),mode,digest,"CMD_"+w[4] not in launched)
    except OSError:pass
    return jobs

def qwen_sft_runs(tag,jobs):
    rows={entry[0] for entry in jobs.values()}
    phases = {}
    def record(row, seed, mode, sha, status, stage, when, **extra):
        key = (row, seed, mode)
        if key in phases and when < phases[key].get("mtime", 0):
            return
        phases[key] = dict(tag=tag, name="sft/" + row + "_" + mode + "_s" + str(seed), group="sft",
                           kind="nb" if mode=="probe" else "sft", variant=row, seed=seed, status=status,
                           sft_phase=stage, sft_mode=mode, source_sha=sha, step=0,
                           total=64 if mode=="train" and row!="zero_shot" else None,
                           loss=None, sec=0, err="", result=None, curve=[], verdict=[], table=[],
                           mtime=when)
        phases[key].update(extra)
    records = {}
    folder="results/sft_"+tag
    result_files=glob.glob(folder+"/*.json")+glob.glob(folder+"/*/*.json")+glob.glob("results/sft_offload_validation_"+tag+"/probe_*.json")
    for f in result_files:
        if f.endswith(".partial.json") or os.path.basename(f)=="paired.json":continue
        try:
            with open(f) as h:
                a = json.load(h)
            row,seed,mode,sha = a["row"],a["seed"],a["mode"],a["notebook_sha"]
            if not re.fullmatch(r"[a-z][a-z0-9_]*",row) or not isinstance(seed,int) or seed<0 or mode not in ("probe","train") or a["tag"]!=tag or not re.fullmatch(r"[0-9a-f]{64}", sha) or a.get("host")!=os.uname().nodename:continue
            if os.path.dirname(os.path.dirname(f))==folder:
                arm=os.path.basename(os.path.dirname(f))
                if not re.fullmatch(r"[a-z][a-z0-9_]*",arm):continue
                row=row+" / "+arm
            rows.add(row)
            if mode=="probe" and a.get("reserved_gib") is not None:
                records[row,seed,mode,sha[:8]]=(f,dict(status="idle",stage="probe_done",phase="probe",phase_exit=0,sft_mem=a["reserved_gib"]))
            elif mode=="train" and a.get("items") and len(a["items"])==a.get("dev_questions") and all(isinstance(a.get(k),(int,float)) for k in ("em","f1","bpb")):
                import hashlib
                items=a.get("items",[])
                item_keys=[(q.get("id"),q.get("answer")) for q in items]
                fingerprint=None
                if len(items)==a["dev_questions"] and all(i and ans is not None for i,ans in item_keys) and all(a.get(k) for k in ("revision","weight_sha","train_manifest","dev_manifest","gpu")):
                    fingerprint=hashlib.sha256(json.dumps([a[k] for k in ("revision","weight_sha","notebook_sha","train_manifest","dev_manifest","gpu")]+[item_keys],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
                metrics={k:a[k] for k in ("em","f1","bpb","dev_questions")}
                records[row,seed,mode,sha[:8]]=(f,dict(status="done",stage="evaluated",step=a.get("steps",0),sft_metrics=metrics,sft_pair=fingerprint,sft_gpu=a.get("gpu")))
        except (KeyError,ValueError,TypeError,OSError):
            continue
    paths={}
    queued=set()
    for job,(row,seed,mode,sha,waiting) in jobs.items():
        key=(row,seed,mode,sha)
        if waiting:queued.add(key)
        f="logs/sched/CMD_"+job+".out"
        if os.path.isfile(f) and (key not in paths or os.path.getmtime(f)>os.path.getmtime(paths[key])):paths[key]=f
    held = {}
    try:
        with open("/proc/locks") as h:
            for line in h:
                w=line.split()
                if len(w)>=6 and w[1]=="FLOCK" and w[3]=="WRITE" and w[4] in _args:
                    dev,minor,inode=w[5].split(":")
                    held[int(dev,16),int(minor,16),int(inode)]=w[4]
    except (OSError,ValueError):
        pass
    active=set()
    lock_dir="ckpt/"+tag.split("_")[0]+"/"+tag+"_sft"
    for f in glob.glob(lock_dir+"/*.lock")+glob.glob(lock_dir+"/*/*.lock"):
        m=re.fullmatch(r"(.+)_s([01])_[0-9a-f]{8}_([0-9a-f]{8})_(probe|train)[.]lock",os.path.basename(f))
        if not m:continue
        variant=m[1] if os.path.dirname(f)==lock_dir else m[1]+" / "+os.path.basename(os.path.dirname(f))
        rows.add(variant)
        st=os.stat(f); pid=held.get((os.major(st.st_dev),os.minor(st.st_dev),st.st_ino))
        if pid and (any(pid==p and not stat.startswith("T") for p,pp,stat,ptag in _procs if ptag==tag)
                    or re.search(r"nbrun/nb_"+re.escape(tag)+r"[a-z][A-Za-z0-9]*_[a-f0-9]+[.]py",_args.get(pid,""))):
            active.add((variant,int(m[2]),m[4],m[3]))
    for key in set(paths)|active|set(records)|queued:
        row,seed,mode,sha=key
        if key in records:
            f,fields=records[key]
            record(row,seed,mode,sha,when=os.path.getmtime(f),**fields)
            continue
        f=paths.get(key); txt=""
        if f:
            with open(f,"rb") as h:
                h.seek(max(0,os.fstat(h.fileno()).st_size-65536));txt=h.read().decode(errors="replace")
        step=max([int(x) for x in re.findall(r"(?m)^"+re.escape(row.split(" / ")[0])+r" "+str(seed)+r" (\d+) optimizer steps\s*$",txt)]+[0])
        when=os.path.getmtime(f) if f else 0
        if key in active:
            stage="probe" if mode=="probe" else ("generation" if row=="zero_shot" or step>=64 else "training")
            record(row,seed,mode,sha,"running",stage,_t.time(),step=step)
        elif key in queued:
            record(row,seed,mode,sha,"idle","retry" if f and "LAUNCHER EXIT 1" in txt else "queued",_t.time(),step=step)
        elif re.search(r"^LAUNCHER EXIT [1-9]\d*$|^Traceback \(most recent call last\):",txt,re.M):
            record(row,seed,mode,sha,"error","failed",when,step=step)
        elif f:
            record(row,seed,mode,sha,"idle","waiting",when,step=step)
    return list(phases.values())
sft_jobs=sft_queue()
sft_tags=set(sft_jobs)|{os.path.basename(p)[4:] for p in glob.glob("results/sft_*") if os.path.isdir(p) and re.fullmatch(r"sft_\d+\.\d+_[A-Z](?:[a-z][a-zA-Z0-9_]*)?",os.path.basename(p))}
for tag in sorted(sft_tags):runs.extend(qwen_sft_runs(tag,sft_jobs.get(tag,{})))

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
    runs.append(dict(tag=tag, name="notebook" + ("_" + _sfx if _sfx else ""), group="", kind="nb", status=st, step=0, total=None, err="", result=None, verdict=verdict, table=table[:30], mtime=int(os.path.getmtime(f)), timing=_timing, train_procs=TRAINN.get(tag, 0) if st == "running" else 0, eval_procs=EVALN.get(tag, 0) if st == "running" else 0, wait=_wait))
# 0.19 and later (Qwen insertion notebooks, ops 2026-11-30 13:1x): one notebook process per run, its row/position/seed in its
# environment (NB_MODE train|eval, NB_ROW, NB_POS, NB_SEED) and its progress in its own stdout log ("step N/M"); finished runs
# from results/qwen_<tag>/runs/<name>_<sig>_<host>.json. Shown as runs (kind lm), so the header counts them.
_q_live = set()
for _pid, _pp, _st, _tag in _procs:
    if not re.fullmatch(r"0\.(19|[2-9][0-9])_[A-Z]", _tag) or (_pp, _tag) in _pids:
        continue
    try:
        _env = dict(_x.split("=", 1) for _x in open("/proc/%s/environ" % _pid, "rb").read().decode(errors="replace").split("\0") if "=" in _x)
        _log = os.readlink("/proc/%s/fd/1" % _pid)
    except Exception:
        continue
    _qm = _env.get("NB_MODE", "")
    if _qm not in ("train", "eval"):
        continue
    _qrow, _qpos, _qseed = _env.get("NB_ROW", ""), _env.get("NB_POS", ""), _env.get("NB_SEED", "0")
    _qstep, _qtot, _qloss = 0, None, None
    try:
        with open(_log, errors="replace") as _f:
            _f.seek(max(0, os.path.getsize(_log) - 300000))
            for _l in _f:
                _m2 = re.search(r"\bstep (\d+)/(\d+)(?::\s*(?:relative MSE|loss) ([0-9.]+))?", _l)
                if _m2:
                    _qstep, _qtot = int(_m2.group(1)), int(_m2.group(2))
                    _qloss = float(_m2.group(3)) if _m2.group(3) else _qloss
    except Exception:
        pass
    _qname = ((_qpos + "/") if _qpos else "") + _qrow + "_s" + _qseed + ("" if _qm == "train" else "_eval")
    _q_live.add((_tag, _qname))
    runs.append(dict(tag=_tag, name=_qname, group=_qpos, kind="lm", status="paused" if _st.startswith("T") else "running", variant=_qrow,
                     seed=int(_qseed) if _qseed.isdigit() else 0, step=_qstep, total=_qtot, loss=_qloss, curve=[], err="", result=None,
                     lm_result=None, sec=0, tps=None, val_loss=None, ppl=None, mtime=int(_t.time())))
for _f in glob.glob("results/qwen_0.*_[A-Z]/runs/*.json"):
    _tag = _f.split("/")[1][len("qwen_"):]
    if not re.fullmatch(r"0\.(19|[2-9][0-9])_[A-Z]", _tag):
        continue
    try:
        _rec = json.load(open(_f))
    except Exception:
        continue
    _qpos, _qrow = str(_rec.get("pos") or ""), str(_rec.get("row") or "")
    _qseed = str(_rec.get("seed", (_rec.get("name") or "").rsplit("_s", 1)[-1]))
    _qname = ((_qpos + "/") if _qpos else "") + _qrow + "_s" + _qseed
    if not _qrow or (_tag, _qname) in _q_live:
        continue
    try:
        _qval = float(_rec["eval"]["fw_val"]["loss"])
    except Exception:
        _qval = None
    runs.append(dict(tag=_tag, name=_qname, group=_qpos, kind="lm", status="done", variant=_qrow, seed=int(_qseed) if _qseed.isdigit() else 0,
                     step=1, total=1, loss=None, curve=[], err="", result=None, lm_result=None, sec=0, tps=None, val_loss=_qval, ppl=None,
                     mtime=int(os.path.getmtime(_f))))
for tag in sorted(PAUSED):                                         # a paused launcher: shown as waiting, never as running
    runs.append(dict(tag=tag, name="launcher", group="", kind="nb", status="paused", step=0, total=None, err="", result=None, verdict=[], table=[]))
for tag in sorted(LIVE - {r["tag"] for r in runs if r.get("status") == "running" or r.get("wait")}):   # a live notebook without a running record (a probe, a data preparation, the next phase before its log appears): running
    if tuple(int(x) for x in tag.split("_")[0].split(".")) >= (0, 4):
        runs.append(dict(tag=tag, name="notebook", group="", kind="nb", status="running", step=0, total=None, err="", result=None, verdict=[], table=[], train_procs=TRAINN.get(tag, 0), eval_procs=EVALN.get(tag, 0)))
def measurement_evidence(root):
    import glob, json, os, re
    out={}
    for filename in glob.glob(root+"/result_*.jsonl"):
        try:
            with open(filename,errors="replace") as f:
                for line in f:
                    try: row=json.loads(line)
                    except ValueError: continue
                    version=row.get("version") if isinstance(row,dict) else ""
                    part=str(row.get("part") or "") if version else ""
                    if not part or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}",part) or row.get("kind")!="result" or row.get("interim") or row.get("value") is None: continue
                    key=(version,part);ts=str(row.get("time") or "")
                    if key in out and ts<out[key].get("time",""):continue
                    out[key]=dict(tag=version,part=part,label=part+"부",kind="measurement_artifact",source="results/"+os.path.basename(filename),time=ts,metric=row.get("metric"),value=row.get("value"),verdict=row.get("verdict"),report_only=row.get("report_only"))
        except OSError: continue
    for scope,name,part,label in (("window","summary.json","W","평가 창 변경 (W)"),("window_downstream","downstream.json","downstream","창 변경 후속"),("window_layer_factorial","factorial.json","factorial","7·11번 층 복원")):
        for f in glob.glob(root+"/"+scope+"_*/*/"+name):
            version=os.path.basename(os.path.dirname(os.path.dirname(f)))[len(scope)+1:]
            if not re.fullmatch(r"\d+\.\d+_[A-Z]",version):continue
            try:
                with open(f) as h: report=json.load(h)
                seed_data=report["seeds"];recipe=report["recipe"]
                if not seed_data or not isinstance(recipe,dict):continue
                seed_stats=[]
                for seed,record in sorted(seed_data.items(),key=lambda it:int(it[0])):
                    if part=="factorial":
                        seed_stats.append(dict(seed=int(seed),layer_contrast=record["layer7_minus_layer11_recovery"],joint=record["joint_recovery"]))
                    elif part=="W":
                        seed_stats.append(dict(seed=int(seed),ppl_change=record["ppl_ratio_change_pct"]))
                    else:
                        seed_stats.append(dict(seed=int(seed),recovered=record["recovered"]["mean_nats"],remaining=record["remaining"]["mean_nats"]))
                out[version,part]=dict(tag=version,part=part,label=label,kind="measurement_artifact",source="results/"+os.path.relpath(f,root),seeds=seed_stats,code_hash=recipe.get("code_hash"),interpretation=report.get("interpretation") or report.get("verdict"),interval=report.get("paired_fixed_seeds_ci95"),report_only=True)
                if part=="factorial" and len(seed_stats)==3 and all(r["joint"]>0 for r in seed_stats):
                    import math
                    contrast=[r["layer_contrast"] for r in seed_stats]
                    low,high=report["paired_fixed_seeds_ci95"]
                    chosen=7 if min(contrast)>0 and low>0 else 11 if max(contrast)<0 and high<0 else None
                    if chosen and report.get("verdict")==str(chosen)+"번 층의 복원 효과가 더 큼":
                        estimate=abs(report["primary_mean_nats"]);bounds=sorted(abs(x) for x in [low,high])
                        out[version,part]["adopt"]=str(chosen)+"번 층 복원"
                        out[version,part]["effect_pct"]=100*(-math.expm1(-estimate))
                        out[version,part]["ci_pct"]=[100*(-math.expm1(-x)) for x in bounds]
            except (ValueError,KeyError,TypeError,OSError):continue
    for f in glob.glob(root+"/distractor_*/paired_*.json"):
        try:
            tag=os.path.basename(os.path.dirname(f)).removeprefix("distractor_")
            with open(f) as stream: report=json.load(stream)
            scores=[]; comparisons=report["results"]
            if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag) or set(comparisons)!={"plain","all_lora"}:continue
            for row,m in comparisons.items():
                for metric in ("f1","em","bpb"):
                    raw=m[metric]["raw"]
                    if {r["seed"] for r in raw}!={0,1}:raise ValueError("missing paired seed")
                    ref=sum(r["reference"] for r in raw)/len(raw);cand=sum(r["square"] for r in raw)/len(raw)
                    scores.append(dict(row=row,metric=metric,reference=ref,candidate=cand,ci=m[metric]["paired"]["ci95"]))
            out[tag,"distractor"]=dict(tag=tag,part="distractor",label="방해문단 추가",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),
                code_hash=report["evaluator_sha"],paired_rows=scores,report_only=True,terminal=True,
                interpretation=("두 시드에서 우세" if report["superior"] else "우세 기준 미달")+" · "+("방해문단 강건성 확인" if report["more_robust"] else "강건성 기준 미달"))
        except (TypeError,ValueError,KeyError,OSError):continue
    for folder in glob.glob(root+"/public_recall_*"):
        tag=os.path.basename(folder).removeprefix("public_recall_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        groups={}
        for f in glob.glob(folder+"/*.json"):
            if os.path.basename(f).startswith("probe_"):continue
            try:
                with open(f) as stream:r=json.load(stream)
                if r.get("phase")!="eval" or r.get("count")!=512 or len(r.get("items",[]))!=512:continue
                row,sd=r["row"],r["seed"]
                sample=[i for i in r["items"] if i["size"]==64 and i["hops"]==2]
                if len(sample)!=128 or len({x["id"] for x in sample})!=128 or not all(r.get(k) for k in ("manifest","evaluator_sha","gpu","weight_sha")):continue
                key=r["evaluator_sha"],r["gpu"],r["manifest"]
                groups.setdefault(key,{})[row,sd]=dict(row=row,seed=sd,metric="acc",value=sum(i["closed_correct"] for i in sample)/len(sample),n=len(sample),source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,OSError,ValueError):continue
        expected={("zero_shot",0)}|{(row,i) for row in ("all_lora","plain","square") for i in (0,1)}
        for (digest,gpu,signature),rows in groups.items():
            out[tag,"public_recall"]=dict(tag=tag,part="public_recall",label="64개 사실 · 두 번 건너기",kind="measurement_artifact",
                source="results/"+os.path.relpath(folder,root),code_hash=digest,terminal=expected<=set(rows),planned=len(expected),
                eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),report_only=True)
    for f in glob.glob(root+"/qwen_mc_*/*/progress.json"):
        tag=os.path.basename(os.path.dirname(os.path.dirname(f))).removeprefix("qwen_mc_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        try:
            with open(f) as stream:report=json.load(stream)
            for stage,records in report["stages"].items():
                if not records or stage not in ("poc32","full"):continue
                counts={}
                for r in records:
                    task=r["task"]
                    if r["n"]!=(32 if stage=="poc32" else report["task_sizes"][task]):raise ValueError("task size")
                    counts.setdefault(task,[]).append({k:r[k] for k in ("row","seed","metrics","n","items_sha256","source")})
                key="choices_"+stage
                out[tag,key]=dict(tag=tag,part=key,label="객관식 32문항 예비평가" if stage=="poc32" else "객관식 공식 전체 평가",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),evaluator_sha=report["evaluator_sha"],choices=counts,planned=len(report["task_sizes"])*len(report["rows"])*len(report["seeds"]),report_only=True)
        except (KeyError,ValueError,OSError,TypeError):continue
    for f in glob.glob(root+"/sft_*/paired_*_*.json"):
        tag=os.path.basename(os.path.dirname(f)).removeprefix("sft_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        try:
            with open(f) as stream:r=json.load(stream)
            ds=r["notebook_sha"]; task=os.path.basename(f)[len("paired_"):-len("_"+ds[:8]+".json")]
            planned=("hotpot","twowiki","wikitext")
            if task not in planned or not f.endswith("_"+ds[:8]+".json") or r["fixed_seeds"]!=[0,1]:continue
            if set(r["raw"])!={"content","constant","on","off"} or not r["manifest"] or not r["contrasts"]:continue
            metric="ppl" if task=="wikitext" else "f1"
            rows=[]
            for row,values in sorted(r["raw"].items()):
                for seed in (0,1):
                    src=r["sources"][f"{row}_s{seed}"]
                    if not src["sha"] or not src["path"]: raise ValueError("missing measurement source")
                    with open(os.path.join(os.path.dirname(root),src["path"]),"rb") as measured:payload=measured.read()
                    import hashlib
                    if hashlib.sha256(payload).hexdigest()!=src["sha"]:raise ValueError("stale measurement")
                    original=json.loads(payload)
                    if original.get("manifest",original.get("dev_manifest"))!=r["manifest"] or original["seed"]!=seed:raise ValueError("different measurement")
                    if row in ("content","constant") and (original.get("row"),original.get("notebook_sha"))!=(row,ds):raise ValueError("different trained gate")
                    if any(abs(original[key]-value)>1e-8 for key,value in values[str(seed)].items()):raise ValueError("different score")
                    n=original["tokens"] if task=="wikitext" else len(original["items"])
                    rows.append(dict(row=row,seed=seed,metric=metric,metrics=values[str(seed)],n=n,source=src["path"]))
            name="paired_task_"+task
            out[tag,name]=dict(tag=tag,part=name,label={"hotpot":"HotpotQA","twowiki":"2Wiki","wikitext":"WikiText"}[task]+" 두 시드 짝 비교",
                kind="measurement_artifact",source="results/"+os.path.relpath(f,root),code_hash=ds,eval_rows=rows,terminal=True,
                planned=len(rows),planned_tasks=list(planned),report_only=True)
        except (TypeError,KeyError,OSError,ValueError):continue
    for folder in glob.glob(root+"/frozen_sites_*"):
        tag=os.path.basename(folder).removeprefix("frozen_sites_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        group={}
        for f in glob.glob(folder+"/*.json"):
            if os.path.basename(f).startswith("probe_") or f.endswith("_partial.json"):continue
            try:
                with open(f) as stream:row=json.load(stream)
                if row.get("phase")!="eval" or row["mask"] not in ("neither","only8","only20") or row["seed"] not in (0,1):continue
                task=row["task"]
                if task not in ("hotpot","twowiki","wikitext") or not all(row.get(x) for x in ("adapter_sha","source_sha","weight_sha","evaluator_sha","manifest","gpu")):continue
                metric="ppl" if task=="wikitext" else "f1"
                if task=="wikitext" and not row.get("tokens"):continue
                if task!="wikitext" and (row.get("count")!=len(row.get("items",[])) or not row.get("count")):continue
                key=task,row["evaluator_sha"],row["gpu"],row["source_sha"],row["manifest"]
                group.setdefault(key,{})[row["mask"],row["seed"]]=dict(row={"neither":"둘 다 끔","only8":"8번만","only20":"20번만"}[row["mask"]],seed=row["seed"],value=row[metric],metric=metric,n=row.get("tokens",row.get("count")),source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,ValueError,OSError):continue
        expected={(m,s) for m in ("neither","only8","only20") for s in (0,1)}
        for (task,digest,gpu,source,manifest),rows in group.items():
            name="frozen_"+task
            out[tag,name]=dict(tag=tag,part=name,label={"twowiki":"2Wiki F1","hotpot":"HotpotQA F1","wikitext":"WikiText PPL"}[task]+" · 같은 가중치",kind="measurement_artifact",source="results/"+os.path.relpath(folder,root),code_hash=digest,parent_sha=source,
                terminal=expected<=set(rows),planned=len(expected),eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),report_only=True)
    for folder in glob.glob(root+"/general_*"):
        tag=os.path.basename(folder).removeprefix("general_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        by_task={}
        default_plan=(("zero_shot",0),)+tuple((r,i) for r in ("square","plain","all_lora") for i in (0,1))
        for f in glob.glob(folder+"/*.json"):
            if f.endswith("_partial.json"):continue
            try:
                with open(f) as stream: record=json.load(stream)
                task=record["task"];row=record["row"];sd=record["seed"]
                if task not in ("twowiki","wikitext") or record.get("phase") not in ("probe","eval") or not all(record.get(k) for k in ("host","gpu","revision","evaluator_sha","dataset_sha","manifest")):continue
                plan=tuple(sorted(tuple(v) for v in record.get("planned_rows",default_plan)))
                if (row,sd) not in plan:continue
                key=(task,record["evaluator_sha"],record["host"],record["gpu"],record["dataset_sha"],record["manifest"],plan)
                group=by_task.setdefault(key,{"probe":set(),"eval":{}})
                if record["phase"]=="probe":
                    if record["reserved_gib"]>0:group["probe"].add((row,sd))
                    continue
                metric="f1" if task=="twowiki" else "ppl"
                n=record["count"] if task=="twowiki" else record["tokens"]
                if n<=0 or (task=="twowiki" and n!=len(record["items"])) or (task=="wikitext" and not record["blocks"]):continue
                metrics=("em","f1","bpb") if task=="twowiki" else ("ppl","token_accuracy")
                group["eval"][row,sd]=dict(row=row,seed=sd,value=record[metric],metric=metric,
                    metrics={m:record[m] for m in metrics},n=n,source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,OSError,ValueError):continue
        for (task,digest,host,gpu,dataset,manifest,plan),group in by_task.items():
            rows=group["eval"]
            name="general_"+task
            out[tag,name]=dict(tag=tag,part=name,label="2Wiki 생성 QA" if task=="twowiki" else "WikiText 일반문장 PPL",kind="measurement_artifact",
                source="results/"+os.path.relpath(folder,root),code_hash=digest,eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),
                terminal=set(plan)<=set(rows),probes=len(group["probe"]),planned=len(plan),report_only=True)
    for f in glob.glob(root+"/read6_restore7_*/*/paired.json"):
        try:
            source_path=os.path.relpath(f,root)
            tag=source_path.split("/")[0].removeprefix("read6_restore7_")
            with open(f) as stream: report=json.load(stream)
            seeds=report["seeds"]; paired=report["paired_fixed_3_seeds"]
            if (not re.fullmatch(r"\d+\.\d+_[A-Z]",tag) or set(seeds)!={"0","1","2"}
                or len(set(report["chunk_ids"]))!=64 or not report["token_sha256"]): continue
            effect=paired["specificity"]
            out[tag,"read_restore"]=dict(tag=tag,part="read_restore",label="6번 읽기와 7번 복원",
                kind="measurement_artifact",source="results/"+source_path,
                seeds=[dict(seed=int(s),specificity_nats=seeds[s]["nats"]["specificity"]) for s in sorted(seeds)],
                interpretation=report["verdict"]+" · 6번 제거의 차별 효과 "+format(effect["ppl_ratio_reduction_percent"],".3f")+"% (95% 구간 "+ " ~ ".join(format(x,".3f")+"%" for x in effect["ppl_ratio_reduction_ci95_percent"])+")",
                code_hash=report["recipe"].get("code_hash"),report_only=True)
        except (ValueError,KeyError,TypeError,OSError): continue
    for f in glob.glob(root+"/sft_*/paired.json"):
        try:
            with open(f) as h: paired=json.load(h)
            version=os.path.basename(os.path.dirname(f))[4:]
            if paired.get("tag")!=version or not isinstance(paired.get("comparisons"),dict):continue
            entry=dict(tag=version,part="sft_external",label="공개 모델·같은 문항 대조",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),external=paired["comparisons"],interpretation=paired.get("verdict"),report_only=True,rows=paired.get("rows",0))
            if entry["rows"]:out[version,"sft_external"]=entry
        except (TypeError,ValueError,OSError):continue
    for f in glob.glob(root+"/sites_*/*_paired.json"):
        version=os.path.basename(os.path.dirname(f))[6:]
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",version):continue
        try:
            with open(f) as h: report=json.load(h)
            f1=report["metrics"]["f1"];seed=int(report["seed"])
            if not report.get("identity") or report["N"]<=0:continue
            key="sites_s"+str(seed)
            out[version,key]=dict(tag=version,part=key,label="위치별 읽기 · 시드 "+str(seed),kind="measurement_artifact",code_hash=report["identity"][0],source="results/"+os.path.relpath(f,root),seeds=[dict(seed=seed,only8=f1["raw"]["only8"],only20=f1["raw"]["only20"])],interval=f1["late_minus_early"]["ci95"],report_only=True)
        except (KeyError,TypeError,ValueError,OSError):continue
    import sys
    sys.path.insert(0,"dashboard")
    try:
        module={}
        exec(__import__("base64").b64decode("DASH_RAW_PROGRESS_MODULE"),module)
        progress=module["raw_progress"](root)
    except ImportError:
        progress=[]
    return list(out.values())+progress

seen_aux=set()
for cmd in PS.splitlines():
    if "nbrun.sh" not in cmd or not re.search(r"^[ \t]*\d+\s+\d+\s+[^T\s]",cmd):continue
    task=re.search(r"code/\d+\.\d+/(\d+\.\d+_[A-Z])([a-z][A-Za-z0-9_]*)\b",cmd)
    sha=re.search(r"=\s+([0-9a-f]{64})\b",cmd)
    if task and sha:
        key=(task.group(1),task.group(1)+task.group(2),sha.group(1))
        if key not in seen_aux:
            seen_aux.add(key)
            runs.append(dict(tag=key[0],job=key[1],digest=key[2],kind="companion_notebook"))
def tracked_allocations():
    import hashlib
    items=[]
    try:
        current={l.split()[-1] for l in open("tmp/ops/pqueue.live") if l.split()}
        launched={l.split()[0] for l in open("tmp/ops/pqueue.done") if l.split()}
        for line in open("tmp/ops/pqueue.txt"):
            fields=line.rstrip().split("|",2)
            if len(fields)!=3:continue
            job,_,cmd=fields
            pinned=re.search(r"tmp/ops/(?:[^ /]+/)?([0-9a-f]{64})(?:[.]ipynb|/)",cmd)
            formal=re.search(r"code/(\d+\.\d+)/(\d+\.\d+_[A-Z])(?:[ ]|[.]ipynb)",cmd)
            tag=formal[2] if formal else None
            if not pinned and not formal:continue
            phase="active" if job in current else "dispatched" if job in launched else "queued"
            items.append(dict(kind="allocation",tag=tag,digest=pinned[1] if pinned else None,job=job,phase=phase))
    except OSError:pass
    try:
        sent={fields[0][4:] for ln in open("/data/daehan/tmp/l09/sched_state.txt")
              if len(fields:=ln.split())>=2 and fields[0].startswith("CMD_") and fields[1] in ("started","failed","done")}
        for line in open("/data/daehan/tmp/l09/queue.txt"):
            w=line.split()
            if len(w)<5 or w[1]!="CMD" or not re.fullmatch(r"[0-9a-f]{64}",w[2]) or not re.fullmatch(r"\d+\.\d+_[A-Z](?:[a-z][a-zA-Z0-9_]*)?",w[3]) or not re.fullmatch(r"[A-Za-z0-9_.-]+",w[4]):continue
            items.append(dict(kind="allocation",tag=w[3],digest=w[2],job=w[4],phase="dispatched" if w[4] in sent else "queued"))
    except OSError:pass
    for f in glob.glob("results/window_layer_factorial_*/*")+glob.glob("results/read6_restore7_*/*"):
        names=sorted(os.path.basename(p)[:-5] for p in glob.glob(f+"/*_s[0-9].json"))
        version=os.path.basename(os.path.dirname(f)).split("_")[-2:]
        if names and len(version)==2:
            items.append(dict(kind="measurement_progress",tag="_".join(version),job="6번 읽기와 7번 복원" if "/read6_restore7_" in f else "층별 복원",rows=names))
    # A completed JSON is evidence; an old worker lock file by itself is not.
    for f in glob.glob("results/sites_*"):
        tag=os.path.basename(f).removeprefix("sites_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        for lockpath in glob.glob(f+"/*_s[01]_*_*.lock"):
            stem=lockpath[:-5]
            pieces=[k for k in ("both","only8","only20","neither") if os.path.exists(stem+"_"+k+".json")]
            if os.path.exists(stem+"_paired.json"):continue
            owned=False
            try:
                import fcntl
                with open(lockpath,"rb") as lk:
                    try:fcntl.flock(lk,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(lk,fcntl.LOCK_UN)
                    except BlockingIOError:owned=True
            except OSError:pass
            if pieces or owned:
                sd=re.search(r"_s([01])_",os.path.basename(stem))
                items.append(dict(kind="measurement_progress",tag=tag,job="읽기 위치 · 시드 "+sd[1],rows=pieces,planned=4,active=owned))
    controllers=[row for row in PS.splitlines() if "qwen_sites_after_sft" in row and re.search(r"^\s*\d+\s+\d+\s+[^T\s]\S*\s+\S*python\S*\s+",row)]
    if controllers or os.path.isdir("results/sites_0.11_G"):
        required={1} if os.uname().nodename=="penguin" else {0,1}
        ready=set()
        for path in glob.glob("results/sft_0.11_C/square_s*_*.json"):
            try:
                with open(path) as h: parent=json.load(h)
                checkpoint="ckpt/0.11/0.11_C_sft/"+os.path.basename(path)[:-5]+".pt"
                if parent.get("host")==os.uname().nodename and parent.get("tag")=="0.11_C" and parent.get("mode")=="train" and parent.get("steps")==64 and len(parent.get("items",[]))==128 and os.path.isfile(checkpoint):
                    ready.add(parent["seed"])
            except (OSError,KeyError,ValueError,TypeError):continue
        items.append(dict(kind="dependency",tag="0.11_G",source="0.11_C square",job="Qwen 층별 평가",phase="watching",waiting=sorted(required-ready),ready=sorted(required&ready)))
    return items

runs.append(dict(tag="",kind="process_snapshot",sampled_at=process_sample_at))
runs.extend(tracked_allocations())
runs.extend(measurement_evidence("results"))
print(json.dumps(runs))
PY'
raw_progress_module=$(base64 < dashboard/artifact_progress.py | tr -d '\n')
REMOTE=${REMOTE/DASH_RAW_PROGRESS_MODULE/$raw_progress_module}
G=""                                                              # run lists go through files: they are too large for argv (ARG_MAX)
for h in cs103 penguin; do [ -s dashboard/.runs_$h.json ] || cp dashboard/.last_$h dashboard/.runs_$h.json 2>/dev/null || echo "[]" > dashboard/.runs_$h.json; done
TO() { perl -e 'alarm shift; exec @ARGV' "$@"; }                 # every remote call is cut off after this many seconds, so a hung ssh cannot freeze the loop
G=$(cat dashboard/.gpus_cs103 2>/dev/null); GP=$(cat dashboard/.gpus_penguin 2>/dev/null)
sed -n '/^  .venv_dash\/bin\/python - dashboard\/.runs_cs103.json dashboard\/.runs_penguin.json "$G" "$GP" <<.PY.$/,/^PY$/p' "$0" | sed '1d;$d' > dashboard/.writer.py
[ -s dashboard/.writer.py ] && .venv_dash/bin/python - dashboard/.runs_cs103.json dashboard/.runs_penguin.json "$G" "$GP" < dashboard/.writer.py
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
MLML_ST=120                                                       # my jobs (scripts/mlml.sh <server> status: sq-all) at most every 2 minutes; mlml.sh itself keeps every queue read >= 60 s apart
MLML_M='( cd /work/daehan/Square_Attention 2>/dev/null && find logs -maxdepth 4 -name "*.log" -mmin -5 2>/dev/null | while read -r f; do m=$(tail -c 20000 "$f" | grep -oE " mem [0-9.]+ ?Gi?B" | tail -1 | grep -oE "[0-9.]+" | head -1); [ -n "$m" ] && echo "MEM|$f|$m"; done ); true'   # read only, no Slurm: the GPU memory each live run logs on its step lines ("mem 6.3GB"), runs written in the last 5 minutes
MLML_R='( cd /work/daehan/Square_Attention 2>/dev/null && find logs -maxdepth 4 -name "*.log" -mmin -720 2>/dev/null | while read -r f; do s=$(grep -E "^step [0-9]+/[0-9]+ " "$f" | tail -1 | cut -c1-40); echo "RUN|$f|$s|$(( $(date +%s) - $(stat -c %Y "$f") ))|$(grep -c "^RESULT" "$f")"; grep -E "^ *eval step [0-9]+ val loss" "$f" | sed -E "s#^ *eval step ([0-9]+) val loss ([0-9.]+).*#EV|$f|\1|\2#"; done ); true'   # read only: each run log of the last 12 hours, its last step line, age in seconds, RESULT count, and its evaluation lines (17:18: MLML runs shown as runs with progress and curves)
fetch_mlml() {                                                    # MLML lab servers (hinton, bengio, lecun), read only, at most once a minute, in the background.
  now=$(date +%s); last=$(cat dashboard/.mlml_at 2>/dev/null || echo 0)   # Reachability and run memory: a plain shell command on each server (no Slurm; mlml.sh run refuses squeue).
  [ $((now - last)) -ge 60 ] || return 0                          # My jobs: 'mlml.sh <server> status' (sq-all over every cluster, rate-limited by mlml.sh) on the first server that answers
  if [ -f dashboard/.fetch_mlml.pid ] && kill -0 "$(cat dashboard/.fetch_mlml.pid)" 2>/dev/null; then return 0; fi
  echo "$now" > dashboard/.mlml_at
  (
    sq_last=$(cut -d' ' -f1 dashboard/.mlml_squeue_at 2>/dev/null || echo 0); case "$sq_last" in ''|*[!0-9.]*) sq_last=0 ;; esac
    q=0; [ $((now - ${sq_last%.*})) -ge $MLML_ST ] || q=1
    for s in hinton bengio lecun; do
      X=$(TO 45 scripts/mlml.sh "$s" run "echo MLML_OK; $MLML_M; $MLML_R" 2>/dev/null)
      case "$X" in *MLML_OK*) date +%s > "dashboard/.mlml_ok_$s"; printf '%s\n' "$X" | grep '^MEM|' > "dashboard/.mlml_mem_$s"; printf '%s\n' "$X" | grep -E '^(RUN|EV)\|' > "dashboard/.mlml_runs_$s" ;; *) date +%s > "dashboard/.mlml_fail_$s"; continue ;; esac   # .mlml_fail_<s> newer than .mlml_ok_<s>: 연결 안 됨
      if [ $q = 0 ]; then
        Y=$(TO 150 scripts/mlml.sh "$s" status 2>/dev/null)
        case "$Y" in
          *"my GPUs on the MLML clusters"*/\ 4*)
            case "$Y" in *"(unreadable"*|*"clusters (both projects): ERR"*) ;; *)
              printf '%s\n' "$Y" | awk '/^my jobs on every MLML cluster/ { f = 1; next } /^my GPUs on the MLML clusters/ { f = 0 } f && /\|/ { sub(/^ +/, ""); print }' > dashboard/.mlml_squeue.tmp
              mv dashboard/.mlml_squeue.tmp dashboard/.mlml_squeue; printf '%s %s\n' "$(date +%s)" "$s" > dashboard/.mlml_squeue_at; q=1 ;;
            esac ;;
        esac
      fi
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
  if [ -f notes/인수인계/scripts/rank_refresh.py ]; then
    if .venv_dash/bin/python notes/인수인계/scripts/rank_observations.py --refresh-note > dashboard/.rank_refresh.log 2>&1; then
      echo ok > dashboard/.rank_refresh_status
    else
      echo error > dashboard/.rank_refresh_status
    fi
  fi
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
def measurement_evidence(root):
    import glob, json, os, re
    out={}
    for filename in glob.glob(root+"/result_*.jsonl"):
        try:
            with open(filename,errors="replace") as f:
                for line in f:
                    try: row=json.loads(line)
                    except ValueError: continue
                    version=row.get("version") if isinstance(row,dict) else ""
                    part=str(row.get("part") or "") if version else ""
                    if not part or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}",part) or row.get("kind")!="result" or row.get("interim") or row.get("value") is None: continue
                    key=(version,part);ts=str(row.get("time") or "")
                    if key in out and ts<out[key].get("time",""):continue
                    out[key]=dict(tag=version,part=part,label=part+"부",kind="measurement_artifact",source="results/"+os.path.basename(filename),time=ts,metric=row.get("metric"),value=row.get("value"),verdict=row.get("verdict"),report_only=row.get("report_only"))
        except OSError: continue
    for scope,name,part,label in (("window","summary.json","W","평가 창 변경 (W)"),("window_downstream","downstream.json","downstream","창 변경 후속"),("window_layer_factorial","factorial.json","factorial","7·11번 층 복원")):
        for f in glob.glob(root+"/"+scope+"_*/*/"+name):
            version=os.path.basename(os.path.dirname(os.path.dirname(f)))[len(scope)+1:]
            if not re.fullmatch(r"\d+\.\d+_[A-Z]",version):continue
            try:
                with open(f) as h: report=json.load(h)
                seed_data=report["seeds"];recipe=report["recipe"]
                if not seed_data or not isinstance(recipe,dict):continue
                seed_stats=[]
                for seed,record in sorted(seed_data.items(),key=lambda it:int(it[0])):
                    if part=="factorial":
                        seed_stats.append(dict(seed=int(seed),layer_contrast=record["layer7_minus_layer11_recovery"],joint=record["joint_recovery"]))
                    elif part=="W":
                        seed_stats.append(dict(seed=int(seed),ppl_change=record["ppl_ratio_change_pct"]))
                    else:
                        seed_stats.append(dict(seed=int(seed),recovered=record["recovered"]["mean_nats"],remaining=record["remaining"]["mean_nats"]))
                out[version,part]=dict(tag=version,part=part,label=label,kind="measurement_artifact",source="results/"+os.path.relpath(f,root),seeds=seed_stats,code_hash=recipe.get("code_hash"),interpretation=report.get("interpretation") or report.get("verdict"),interval=report.get("paired_fixed_seeds_ci95"),report_only=True)
                if part=="factorial" and len(seed_stats)==3 and all(r["joint"]>0 for r in seed_stats):
                    import math
                    contrast=[r["layer_contrast"] for r in seed_stats]
                    low,high=report["paired_fixed_seeds_ci95"]
                    chosen=7 if min(contrast)>0 and low>0 else 11 if max(contrast)<0 and high<0 else None
                    if chosen and report.get("verdict")==str(chosen)+"번 층의 복원 효과가 더 큼":
                        estimate=abs(report["primary_mean_nats"]);bounds=sorted(abs(x) for x in [low,high])
                        out[version,part]["adopt"]=str(chosen)+"번 층 복원"
                        out[version,part]["effect_pct"]=100*(-math.expm1(-estimate))
                        out[version,part]["ci_pct"]=[100*(-math.expm1(-x)) for x in bounds]
            except (ValueError,KeyError,TypeError,OSError):continue
    for f in glob.glob(root+"/distractor_*/paired_*.json"):
        try:
            tag=os.path.basename(os.path.dirname(f)).removeprefix("distractor_")
            with open(f) as stream: report=json.load(stream)
            scores=[]; comparisons=report["results"]
            if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag) or set(comparisons)!={"plain","all_lora"}:continue
            for row,m in comparisons.items():
                for metric in ("f1","em","bpb"):
                    raw=m[metric]["raw"]
                    if {r["seed"] for r in raw}!={0,1}:raise ValueError("missing paired seed")
                    ref=sum(r["reference"] for r in raw)/len(raw);cand=sum(r["square"] for r in raw)/len(raw)
                    scores.append(dict(row=row,metric=metric,reference=ref,candidate=cand,ci=m[metric]["paired"]["ci95"]))
            out[tag,"distractor"]=dict(tag=tag,part="distractor",label="방해문단 추가",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),
                code_hash=report["evaluator_sha"],paired_rows=scores,report_only=True,terminal=True,
                interpretation=("두 시드에서 우세" if report["superior"] else "우세 기준 미달")+" · "+("방해문단 강건성 확인" if report["more_robust"] else "강건성 기준 미달"))
        except (TypeError,ValueError,KeyError,OSError):continue
    for folder in glob.glob(root+"/public_recall_*"):
        tag=os.path.basename(folder).removeprefix("public_recall_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        groups={}
        for f in glob.glob(folder+"/*.json"):
            if os.path.basename(f).startswith("probe_"):continue
            try:
                with open(f) as stream:r=json.load(stream)
                if r.get("phase")!="eval" or r.get("count")!=512 or len(r.get("items",[]))!=512:continue
                row,sd=r["row"],r["seed"]
                sample=[i for i in r["items"] if i["size"]==64 and i["hops"]==2]
                if len(sample)!=128 or len({x["id"] for x in sample})!=128 or not all(r.get(k) for k in ("manifest","evaluator_sha","gpu","weight_sha")):continue
                key=r["evaluator_sha"],r["gpu"],r["manifest"]
                groups.setdefault(key,{})[row,sd]=dict(row=row,seed=sd,metric="acc",value=sum(i["closed_correct"] for i in sample)/len(sample),n=len(sample),source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,OSError,ValueError):continue
        expected={("zero_shot",0)}|{(row,i) for row in ("all_lora","plain","square") for i in (0,1)}
        for (digest,gpu,signature),rows in groups.items():
            out[tag,"public_recall"]=dict(tag=tag,part="public_recall",label="64개 사실 · 두 번 건너기",kind="measurement_artifact",
                source="results/"+os.path.relpath(folder,root),code_hash=digest,terminal=expected<=set(rows),planned=len(expected),
                eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),report_only=True)
    for f in glob.glob(root+"/qwen_mc_*/*/progress.json"):
        tag=os.path.basename(os.path.dirname(os.path.dirname(f))).removeprefix("qwen_mc_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        try:
            with open(f) as stream:report=json.load(stream)
            for stage,records in report["stages"].items():
                if not records or stage not in ("poc32","full"):continue
                counts={}
                for r in records:
                    task=r["task"]
                    if r["n"]!=(32 if stage=="poc32" else report["task_sizes"][task]):raise ValueError("task size")
                    counts.setdefault(task,[]).append({k:r[k] for k in ("row","seed","metrics","n","items_sha256","source")})
                key="choices_"+stage
                out[tag,key]=dict(tag=tag,part=key,label="객관식 32문항 예비평가" if stage=="poc32" else "객관식 공식 전체 평가",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),evaluator_sha=report["evaluator_sha"],choices=counts,planned=len(report["task_sizes"])*len(report["rows"])*len(report["seeds"]),report_only=True)
        except (KeyError,ValueError,OSError,TypeError):continue
    for f in glob.glob(root+"/sft_*/paired_*_*.json"):
        tag=os.path.basename(os.path.dirname(f)).removeprefix("sft_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        try:
            with open(f) as stream:r=json.load(stream)
            ds=r["notebook_sha"]; task=os.path.basename(f)[len("paired_"):-len("_"+ds[:8]+".json")]
            planned=("hotpot","twowiki","wikitext")
            if task not in planned or not f.endswith("_"+ds[:8]+".json") or r["fixed_seeds"]!=[0,1]:continue
            if set(r["raw"])!={"content","constant","on","off"} or not r["manifest"] or not r["contrasts"]:continue
            metric="ppl" if task=="wikitext" else "f1"
            rows=[]
            for row,values in sorted(r["raw"].items()):
                for seed in (0,1):
                    src=r["sources"][f"{row}_s{seed}"]
                    if not src["sha"] or not src["path"]: raise ValueError("missing measurement source")
                    with open(os.path.join(os.path.dirname(root),src["path"]),"rb") as measured:payload=measured.read()
                    import hashlib
                    if hashlib.sha256(payload).hexdigest()!=src["sha"]:raise ValueError("stale measurement")
                    original=json.loads(payload)
                    if original.get("manifest",original.get("dev_manifest"))!=r["manifest"] or original["seed"]!=seed:raise ValueError("different measurement")
                    if row in ("content","constant") and (original.get("row"),original.get("notebook_sha"))!=(row,ds):raise ValueError("different trained gate")
                    if any(abs(original[key]-value)>1e-8 for key,value in values[str(seed)].items()):raise ValueError("different score")
                    n=original["tokens"] if task=="wikitext" else len(original["items"])
                    rows.append(dict(row=row,seed=seed,metric=metric,metrics=values[str(seed)],n=n,source=src["path"]))
            name="paired_task_"+task
            out[tag,name]=dict(tag=tag,part=name,label={"hotpot":"HotpotQA","twowiki":"2Wiki","wikitext":"WikiText"}[task]+" 두 시드 짝 비교",
                kind="measurement_artifact",source="results/"+os.path.relpath(f,root),code_hash=ds,eval_rows=rows,terminal=True,
                planned=len(rows),planned_tasks=list(planned),report_only=True)
        except (TypeError,KeyError,OSError,ValueError):continue
    for folder in glob.glob(root+"/frozen_sites_*"):
        tag=os.path.basename(folder).removeprefix("frozen_sites_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        group={}
        for f in glob.glob(folder+"/*.json"):
            if os.path.basename(f).startswith("probe_") or f.endswith("_partial.json"):continue
            try:
                with open(f) as stream:row=json.load(stream)
                if row.get("phase")!="eval" or row["mask"] not in ("neither","only8","only20") or row["seed"] not in (0,1):continue
                task=row["task"]
                if task not in ("hotpot","twowiki","wikitext") or not all(row.get(x) for x in ("adapter_sha","source_sha","weight_sha","evaluator_sha","manifest","gpu")):continue
                metric="ppl" if task=="wikitext" else "f1"
                if task=="wikitext" and not row.get("tokens"):continue
                if task!="wikitext" and (row.get("count")!=len(row.get("items",[])) or not row.get("count")):continue
                key=task,row["evaluator_sha"],row["gpu"],row["source_sha"],row["manifest"]
                group.setdefault(key,{})[row["mask"],row["seed"]]=dict(row={"neither":"둘 다 끔","only8":"8번만","only20":"20번만"}[row["mask"]],seed=row["seed"],value=row[metric],metric=metric,n=row.get("tokens",row.get("count")),source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,ValueError,OSError):continue
        expected={(m,s) for m in ("neither","only8","only20") for s in (0,1)}
        for (task,digest,gpu,source,manifest),rows in group.items():
            name="frozen_"+task
            out[tag,name]=dict(tag=tag,part=name,label={"twowiki":"2Wiki F1","hotpot":"HotpotQA F1","wikitext":"WikiText PPL"}[task]+" · 같은 가중치",kind="measurement_artifact",source="results/"+os.path.relpath(folder,root),code_hash=digest,parent_sha=source,
                terminal=expected<=set(rows),planned=len(expected),eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),report_only=True)
    for folder in glob.glob(root+"/general_*"):
        tag=os.path.basename(folder).removeprefix("general_")
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",tag):continue
        by_task={}
        default_plan=(("zero_shot",0),)+tuple((r,i) for r in ("square","plain","all_lora") for i in (0,1))
        for f in glob.glob(folder+"/*.json"):
            if f.endswith("_partial.json"):continue
            try:
                with open(f) as stream: record=json.load(stream)
                task=record["task"];row=record["row"];sd=record["seed"]
                if task not in ("twowiki","wikitext") or record.get("phase") not in ("probe","eval") or not all(record.get(k) for k in ("host","gpu","revision","evaluator_sha","dataset_sha","manifest")):continue
                plan=tuple(sorted(tuple(v) for v in record.get("planned_rows",default_plan)))
                if (row,sd) not in plan:continue
                key=(task,record["evaluator_sha"],record["host"],record["gpu"],record["dataset_sha"],record["manifest"],plan)
                group=by_task.setdefault(key,{"probe":set(),"eval":{}})
                if record["phase"]=="probe":
                    if record["reserved_gib"]>0:group["probe"].add((row,sd))
                    continue
                metric="f1" if task=="twowiki" else "ppl"
                n=record["count"] if task=="twowiki" else record["tokens"]
                if n<=0 or (task=="twowiki" and n!=len(record["items"])) or (task=="wikitext" and not record["blocks"]):continue
                metrics=("em","f1","bpb") if task=="twowiki" else ("ppl","token_accuracy")
                group["eval"][row,sd]=dict(row=row,seed=sd,value=record[metric],metric=metric,
                    metrics={m:record[m] for m in metrics},n=n,source="results/"+os.path.relpath(f,root))
            except (TypeError,KeyError,OSError,ValueError):continue
        for (task,digest,host,gpu,dataset,manifest,plan),group in by_task.items():
            rows=group["eval"]
            name="general_"+task
            out[tag,name]=dict(tag=tag,part=name,label="2Wiki 생성 QA" if task=="twowiki" else "WikiText 일반문장 PPL",kind="measurement_artifact",
                source="results/"+os.path.relpath(folder,root),code_hash=digest,eval_rows=list(sorted(rows.values(),key=lambda r:(r["row"],r["seed"]))),
                terminal=set(plan)<=set(rows),probes=len(group["probe"]),planned=len(plan),report_only=True)
    for f in glob.glob(root+"/read6_restore7_*/*/paired.json"):
        try:
            source_path=os.path.relpath(f,root)
            tag=source_path.split("/")[0].removeprefix("read6_restore7_")
            with open(f) as stream: report=json.load(stream)
            seeds=report["seeds"]; paired=report["paired_fixed_3_seeds"]
            if (not re.fullmatch(r"\d+\.\d+_[A-Z]",tag) or set(seeds)!={"0","1","2"}
                or len(set(report["chunk_ids"]))!=64 or not report["token_sha256"]): continue
            effect=paired["specificity"]
            out[tag,"read_restore"]=dict(tag=tag,part="read_restore",label="6번 읽기와 7번 복원",
                kind="measurement_artifact",source="results/"+source_path,
                seeds=[dict(seed=int(s),specificity_nats=seeds[s]["nats"]["specificity"]) for s in sorted(seeds)],
                interpretation=report["verdict"]+" · 6번 제거의 차별 효과 "+format(effect["ppl_ratio_reduction_percent"],".3f")+"% (95% 구간 "+ " ~ ".join(format(x,".3f")+"%" for x in effect["ppl_ratio_reduction_ci95_percent"])+")",
                code_hash=report["recipe"].get("code_hash"),report_only=True)
        except (ValueError,KeyError,TypeError,OSError): continue
    for f in glob.glob(root+"/sft_*/paired.json"):
        try:
            with open(f) as h: paired=json.load(h)
            version=os.path.basename(os.path.dirname(f))[4:]
            if paired.get("tag")!=version or not isinstance(paired.get("comparisons"),dict):continue
            entry=dict(tag=version,part="sft_external",label="공개 모델·같은 문항 대조",kind="measurement_artifact",source="results/"+os.path.relpath(f,root),external=paired["comparisons"],interpretation=paired.get("verdict"),report_only=True,rows=paired.get("rows",0))
            if entry["rows"]:out[version,"sft_external"]=entry
        except (TypeError,ValueError,OSError):continue
    for f in glob.glob(root+"/sites_*/*_paired.json"):
        version=os.path.basename(os.path.dirname(f))[6:]
        if not re.fullmatch(r"\d+\.\d+_[A-Z]",version):continue
        try:
            with open(f) as h: report=json.load(h)
            f1=report["metrics"]["f1"];seed=int(report["seed"])
            if not report.get("identity") or report["N"]<=0:continue
            key="sites_s"+str(seed)
            out[version,key]=dict(tag=version,part=key,label="위치별 읽기 · 시드 "+str(seed),kind="measurement_artifact",code_hash=report["identity"][0],source="results/"+os.path.relpath(f,root),seeds=[dict(seed=seed,only8=f1["raw"]["only8"],only20=f1["raw"]["only20"])],interval=f1["late_minus_early"]["ci95"],report_only=True)
        except (KeyError,TypeError,ValueError,OSError):continue
    import sys
    sys.path.insert(0,"dashboard")
    try:
        from artifact_progress import raw_progress
        progress=raw_progress(root)
    except ImportError:
        progress=[]
    return list(out.values())+progress

process_sample={r["host"]:r["sampled_at"] for r in runs if r.get("kind")=="process_snapshot"}
companions=[r for r in runs if r.get("kind")=="companion_notebook"]
allocations=[r for r in runs if r.get("kind") in ("allocation","measurement_progress","dependency")]
metadata={}
for host in ("cs103","penguin"):
    for item in measurement_evidence("backup/"+host+"/results"):
        metadata[item["tag"],item["part"],host]=dict(item,host=host)
for item in runs:
    if item.get("kind")=="measurement_artifact":
        metadata[item["tag"],item["part"],item["host"]]=item
runs=[r for r in runs if r.get("kind") not in ("process_snapshot","measurement_artifact","companion_notebook","allocation","measurement_progress","dependency")]
try:                                                              # MLML Slurm jobs named sa_<candidate>_... that RUNNING in the latest fresh job list (dashboard/.mlml_squeue, under 200 s old): that candidate runs there (0.9_K on bengio, 2026-11-29 17:00); one notebook record per job
    _sq_at = float(open("dashboard/.mlml_squeue_at").read().split()[0])
    if time.time() - _sq_at < 200:
        for _l in open("dashboard/.mlml_squeue", errors="replace").read().splitlines():
            _p = [x.strip() for x in _l.split("|")]
            _m = re.match(r"sa_(\d+\.\d+_[A-Z])_", _p[1]) if len(_p) == 5 else None
            if _m and _p[4] == "RUNNING":
                runs.append(dict(tag=_m.group(1), name="mlml_job_" + _p[0], group="", kind="nb", status="running", host=_p[3] or "mlml", step=0, total=None, err="", result=None, verdict=[], table=[], train_procs=0))
except Exception:
    pass
for _s in ("hinton", "bengio", "lecun"):                          # MLML run logs (dashboard/.mlml_runs_<server>, from the same read-only poll, fresh within 200 s): one language-model run record each, with its step and evaluation curve
    try:
        if time.time() - float(open(f"dashboard/.mlml_ok_{_s}").read().split()[0]) > 200:
            continue
        _R = {}
        for _l in open(f"dashboard/.mlml_runs_{_s}", errors="replace").read().splitlines():
            _p = _l.split("|")
            _m = re.match(r"logs/\d+\.\d+/(\d+\.\d+_[A-Z])_([^/]+)/([^/]+)\.log$", _p[1]) if len(_p) >= 3 else None
            if not _m:
                continue
            _k = _R.setdefault(_p[1], dict(tag=_m.group(1), name=_m.group(2) + "/" + _m.group(3), group=_m.group(2), kind="lm", status="running", host=_s, step=0, total=None, curve=[], err="", result=None, lm_result=None, sec=0, loss=None, tps=None, val_loss=None, ppl=None, mtime=int(time.time())))
            if _p[0] == "RUN" and len(_p) >= 5:
                _sm = re.match(r"step (\d+)/(\d+)", _p[2])
                if _sm:
                    _k["step"], _k["total"] = int(_sm.group(1)), int(_sm.group(2))
                _age = int(_p[3]) if _p[3].isdigit() else 0
                _k["status"] = "skip" if _p[4].strip() not in ("", "0") else ("running" if _age < 600 else "stopped")   # a finished run (RESULT) is left to the result records
                _k["mtime"] = int(time.time()) - _age
            elif _p[0] == "EV" and len(_p) >= 4:
                _k["curve"].append([int(_p[2]), float(_p[3]), round(2.718281828 ** float(_p[3]), 2)])
        for _k in _R.values():
            if _k["status"] == "skip":
                continue
            _sd = re.match(r"[^/]+/(.+?)_s(\d+)$", _k["name"])
            if _sd:
                _k["variant"], _k["seed"] = _sd.group(1), int(_sd.group(2))
            _k["curve"].sort()
            if _k["curve"]:
                _k["val_loss"], _k["ppl"] = _k["curve"][-1][1], _k["curve"][-1][2]
            runs.append(_k)
    except Exception:
        pass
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
    HOSTS[_h] = dict(process_sample_at=process_sample.get(_h),ok_ts=int(_t), ok_at=datetime.fromtimestamp(_t, timezone(timedelta(hours=9))).strftime("%H:%M") if _t else "", unreachable=bool(time.time() - _t > 120))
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
import os
note_files = glob.glob("notes/*/*.md")
for tag in ("0.11_C","0.11_D"):
    if any(r.get("tag")==tag and r.get("sft_mode") for r in runs) and not glob.glob("notes/0.11/"+tag+" *.md"):
        note_files += glob.glob("drafts/"+tag+" *.md")
for f in sorted(note_files):
    t = open(f).read()
    fm = dict(re.findall(r'^(\w+): "?([^"\n]*)"?$', t.split("---")[1], re.M)) if t.startswith("---") else {}
    body = t.split("---", 2)[-1] if t.startswith("---") else t
    title = re.search(r"^# (.+)$", body, re.M)
    sec = {}
    for k in ("아이디어", "실험", "결과", "분석", "개선점"):                # text after "**k.**" up to the next "**...**" heading; empty if none
        m = re.search(rf"\*\*{k}\.\*\*[ \t]*(.*?)(?=\n\s*\*\*(?:아이디어|실험|결과|분석|개선점)\.\*\*|\Z)", body, re.S)   # only the five fixed labels split sections
        sec[k] = m.group(1).strip() if m else ""
    result_heading = re.search(r"^## 결과(?:와 판정)?(?:[ \t]*\([^\n]*\))?[ \t]*$\n(.*?)(?=^## |\Z)", body, re.M | re.S)
    if result_heading and not sec["결과"]:
        sec["결과"] = result_heading.group(1).strip()
    if not sec["결과"] and fm.get("status") in ("rejected","partial","adopted","done"):
        final_result=re.search(r"^\*\*(?:두 시드 공식 생성 판정|최종 판정|최종 결과)\.\*\*[ \t]+([^\n]+)",body,re.M)
        if final_result:
            sec["결과"]=final_result[1].strip()

    if not fm.get("verdict") and sec["결과"]:
        final_word = re.match(r"\*\*판정[:：]\s*(채택|일부 채택|기각|보류)[.]?\*\*", sec["결과"])
        if final_word:
            fm["verdict"] = final_word.group(1)
    kind = fm.get("type", "")
    for k in REQ.get(kind, []):
        if not fm.get(k) and not (k == "parent" and (kind == "period" or f.startswith("drafts/"))):
            problems.append(f"{f}: frontmatter에 {k}가 없다")
    nb, steps, grid, grid_main, src = None, None, None, None, ""
    if kind == "candidate":
        cands = glob.glob(f"code/{fm.get('version', 'x').split('_')[0]}/{fm.get('version', 'x')} *.ipynb")   # the period folder is the part before "_" (0.10_D -> code/0.10, never code/0.1)
        if f.startswith("drafts/") and not cands:
            cands=glob.glob("drafts/"+fm.get("version","x")+" *.ipynb")
        if fm.get("status") not in ("planned", "building") and not cands and fm.get("version", "").split("_")[0] != "0.0":
            problems.append(f"{f}: 같은 버전의 노트북이 code/에 없다")
        if cands:
            cands.sort(key=lambda path: os.path.splitext(os.path.basename(path))[0] != os.path.splitext(os.path.basename(f))[0])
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
                    if ci == 0:                                    # the description column: the first one whose header is not flags, seeds, groups or places ("| 행 | 플래그 | 바꾼 것 |": 바꾼 것; main 21:36: 0.9_S, 0.10_C showed 이름 없는 설정 and raw flags)
                        di = next((i for i, h in enumerate(hdr or []) if i != ci and i < len(cells) and re.search(r"바꾼 것|내용|무엇|쓰임|설명|뜻", h) and len(re.findall("[가-힣]", re.sub(r"`[^`]*`", "", cells[i]))) >= 2), None) if len(hdr or []) > 1 and re.search(r"플래그|flag", (hdr or ["", ""])[1], re.I) else None   # only when the second column is the flags
                        desc = cells[di] if di is not None else cells[1]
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
                      title=title.group(1) if title else f, headline=fm.get("headline", ""), verdict=fm.get("verdict", ""), gain_s=fm.get("gain_s", ""), adopt_s=fm.get("adopt_s", ""), idea_s=fm.get("idea_s", ""), exp_s=fm.get("exp_s", ""), idea_short=fm.get("idea_short", ""), exp_short=fm.get("exp_short", ""), analysis_s=fm.get("analysis_s", ""), next_s=fm.get("next_s", ""), wait_s=fm.get("wait_s", ""), idea=sec["아이디어"], exp=sec["실험"],
                      result=sec["결과"], analysis=sec["분석"], next=sec["개선점"], notebook=nb, steps=steps, grid=grid, grid_main=grid_main if grid_main is not None else (int(fm["runs_planned"]) if str(fm.get("runs_planned", "")).isdigit() else None), task=task, models=models, diagram=diagram, problems=probs))
_nbm = {n["version"]: _os.path.getmtime(n["notebook"]) for n in notes if n.get("notebook") and _os.path.exists(n["notebook"])}
for r in runs:                                                    # a run that failed before its notebook was last changed failed under the old code: the fixed notebook reruns it, so it is replaced, never counted
    if r.get("status") == "error" and r.get("kind") != "nb" and r["tag"] in _nbm and r.get("mtime") and r["mtime"] < _nbm[r["tag"]]:
        r["orig_status"], r["status"] = "error", "replaced"
for nbp in sorted(glob.glob("code/*/*.ipynb")):
    v = nbp.split("/")[-1].split(" ")[0]
    parent=re.fullmatch(r"(\d+\.\d+_[A-Z])[a-z][A-Za-z0-9_]*",v)
    if parent:
        parent_note=next((n for n in notes if n["version"]==parent[1] and n["type"]=="candidate"),None)
        if parent_note:
            parent_note.setdefault("evaluation_notebooks",[]).append({"version":v,"path":nbp})
            continue
    if "_" in v and not any(n["version"] == v for n in notes) and not v.startswith("0.0"):
        problems.append(f"{nbp}: 같은 버전의 노트가 notes/에 없다")
        if re.fullmatch(r"\d+\.\d+_[A-Z]",v) and tuple(map(int,v.split("_")[0].split("."))) >= (0,9):
            title=os.path.splitext(os.path.basename(nbp))[0]
            n=dict.fromkeys(("file","parent","verdict","gain_s","adopt_s","idea_s","exp_s","analysis_s","next_s","wait_s","idea","exp","result","analysis","next","task","diagram"),"")
            n.update(type="candidate",version=v,status="building",title=title,headline="공식 노트북이 등록되어 후보 노트를 기다린다.",seeds="",conds="",notebook=nbp,steps=None,grid=None,grid_main=None,models=[],problems=[],notebook_only=True)
            notes.append(n)
import csv, os
KST = timezone(timedelta(hours=9))
LOG = list(csv.DictReader(open("notes/research_log.csv")))
def _istop(v):                                                    # the latest interim stop of a candidate ("중간 판정 … 멈춤", status stopped) with no later launch of it: its runs were stopped on purpose from mid-run numbers
    _s = [x for x in LOG if x.get("exp") == v and x.get("kind") in ("verdict", "stop", "decision") and "멈춤" in str(x.get("title", "")) and x.get("status") == "stopped"]   # also a deliberate stop for room (0.9_H, 18:08)
    if not _s:
        return None
    _l = [x for x in LOG if (x.get("kind") == "launch" or (x.get("kind") == "decision" and "다시 넣" in str(x.get("title", "")))) and v in str(x.get("exp", "")) and x.get("time_kst", "") > _s[-1].get("time_kst", "")]   # a later launch, or a later decision that puts its runs back in the queue (0.9_L, 19:53: R1~R4 back at low priority)
    return None if _l else _s[-1]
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
STAGE_CLS = {"중간 측정":"ana","실측 완료 · 본실험 대기":"mid","실행 중": "run", "판정 끝 · 분석 파일 쓰는 중": "ana", "끝남": "ok", "중간에 멈춤": "stop", "문서만 있음 · 노트북 만드는 중": "idea", "독립 검증 중": "mid", "독립 검증 통과 · 실행 대기": "wait",
             "독립 검증에서 문제가 나와 고치는 중": "fix", "검증 뒤 노트북이 바뀌어 다시 검증하는 중": "mid", "일부 끝남 · 나머지 대기": "wait", "분석 중": "ana", "오류로 멈춤": "bad", "멈춤": "stop",
             "실행 대기": "wait", "측정 중 · 곧 실행": "run", "다음 단계 대기": "wait", "보류": "stop", "준비 중": "gray", "서버 응답 없음": "bad", "다음 기간으로 넘김": "gray", "모델 전체 측정으로 넘김": "gray"}
for _p in "ABCDEFGH":                                             # an earlier part of a notebook in parts is over and nothing runs (0.10_A)
    STAGE_CLS[f"측정 끝 ({_p}부)"] = "wait"
STAGE_CLS["측정 완료"]="ok"
PERIOD_DONE = {n["version"] for n in notes if n["type"] == "period" and n["status"] == "done"}
_PALL = sorted({tuple(map(int, n["version"].split("."))) for n in notes if n["type"] == "period" and re.fullmatch(r"\d+\.\d+", n["version"])})
_PCUR = max((tuple(map(int, n["version"].split("."))) for n in notes if n["type"] == "period" and n["status"] == "running" and re.fullmatch(r"\d+\.\d+", n["version"])), default=None)
CUR_P = max((p for p in _PALL if _PCUR and p < _PCUR), default=None)   # a waiting candidate older than the current and the previous period is on hold (audit 11:25; the period moves every hour)
STAGE_CLS.setdefault("뺌", "stop"); STAGE_CLS.setdefault("멈춤", "stop"); STAGE_CLS.setdefault("보류", "stop")   # closed periods: a held candidate there was carried to the next period
for r in runs:                                                    # an error of a closed period is history, not a live error: kept as stopped with its message
    if r.get("status") == "error" and str(r.get("tag", "")).split("_")[0] in PERIOD_DONE:
        r["orig_status"], r["status"] = "error", "stopped"
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
PASSED8 = set()                                                   # every verified notebook version (first 8 hex characters of its sha256): dashboard/verify/*.json that passed and the research log's verify rows that passed, as in scripts/dashcheck.sh
for _f in glob.glob("dashboard/verify/*.json"):
    try:
        _r = json.load(open(_f))
        if str(_r.get("verdict", "")).upper() == "PASS" and _r.get("notebook_sha256"):
            PASSED8.add(str(_r["notebook_sha256"])[:8])
    except Exception:
        pass
for _x in LOG:
    if _x.get("kind") == "verify" and "PASS" in str(_x.get("title", "")) + str(_x.get("detail", ""))[:40]:
        PASSED8 |= {s[:8] for s in re.findall(r"\b[0-9a-f]{8,64}\b", str(_x.get("title", "")) + " " + str(_x.get("detail", "")))}
SELFOK = {}                                                       # per candidate: the notebook versions its builder reported as passing the one-minute self-check ("자가 점검 OK (sha …)"), the gate before a run since 2026-11-29 20:2x (user)
sys.path.insert(0, "dashboard")
from version_evidence import self_checked_versions
for _x in LOG:
    for _v, _hash in self_checked_versions(_x):
        SELFOK.setdefault(_v, set()).add(_hash)
    _tt = str(_x.get("title", ""))
    if re.search(r"자가 점검\s*(?:OK|통과)", _tt) and not re.fullmatch(r"\d+\.\d+", _x.get("exp", "")):
        for _v in set(re.findall(r"\d+\.\d+_[A-Z]", str(_x.get("exp", "")) + " " + _tt[:12])):
            SELFOK.setdefault(_v, set()).update(s[:8] for s in re.findall(r"\b[0-9a-f]{8,64}\b", _tt + " " + str(_x.get("detail", ""))))
for n in notes:                                                   # the note's headline that names the version it self-checked ("노트북 v2(sha a512d72f, …)를 만들었고 1분 자가 점검을 마쳤다"; 0.10_D, main 21:36)
    _hl = str(n.get("headline") or "")
    if n.get("type") == "candidate" and re.search(r"자가 점검(?:을)? (?:마쳤|통과|OK)", _hl):
        SELFOK.setdefault(n["version"], set()).update(s[:8] for s in re.findall(r"sha(?:256)?[ :]*([0-9a-f]{8,64})", _hl))
FINALV = set()                                                    # candidates with a final standard result record (not interim) on any server
FINALP = {}                                                       # per candidate: (time, part) of its latest final record; part is the notebook part it closes ("A" of a notebook with parts A and B), or None
for _f in glob.glob("backup/*/results/result_*.jsonl"):
    try:
        for _l in open(_f, errors="replace").read().splitlines():
            try:
                _r = json.loads(_l)
            except Exception:
                continue
            if isinstance(_r, dict) and _r.get("kind") == "result" and _r.get("version") and not _r.get("interim") and _r.get("value") is not None:
                FINALV.add(_r["version"])
                if str(_r.get("time", "")) >= FINALP.get(_r["version"], ("", None))[0]:   # the latest final record decides which part is over
                    FINALP[_r["version"]] = (str(_r.get("time", "")), str(_r.get("part") or "").strip() or None)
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
        decided = bool(verdict and not re.search("진행 중|다시 실행|검증 중|준비 중|실행 중|평가 중|측정 중|분석 중|대기|판정 전|^중간", verdict)) or (not verdict and note_st in FINAL)
        if decided and live and re.search(r"\d\d:\d[\dx]x? 다시 띄움", str(n.get("result") or "")):   # judged, then deliberately launched again (the note's result section says "22:2x 다시 띄움: …"; 0.9_H, main 22:3x): running, not 판정 끝
            decided, n["relaunch"] = False, True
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
        _pd = (FINALP.get(v) or ("", None))[1] if not decided else None   # a notebook in parts (0.10_A: part A measured, then part B): the part its latest final record closes, and the next part the note describes
        _pn = chr(ord(_pd) + 1) if _pd and len(_pd) == 1 and _pd.isalpha() else None
        if not _pn or not re.search(rf"{_pn}부", " ".join(str(n.get(_k) or "") for _k in ("exp_s", "exp", "idea", "headline"))):   # a part name that is not one letter, or a next part the note does not describe: no part stage
            _pd = _pn = None
        if _pd:
            n["part_done"], n["part_next"] = _pd, _pn
        jobs=[r for r in allocations if (r.get("tag")==v or (r.get("digest") and r.get("digest")==sha)) and (not r.get("digest") or r.get("digest")==sha)]
        schedules=[r for r in jobs if r["kind"]=="allocation"]
        n["allocations"]=[{k:r.get(k) for k in ("job","phase","host")} for r in schedules if r["phase"]!="dispatched"]
        n["partial_measurements"]=[r for r in jobs if r["kind"]=="measurement_progress"]
        n["dependencies"]=[r for r in jobs if r["kind"]=="dependency"]
        artifacts=sorted([item for (tag,part,h),item in metadata.items() if tag==v],key=lambda r:(r["part"],r["host"]))
        if artifacts:n["completed_measurements"]=artifacts
        published=next((r["registered_decision"] for r in artifacts if r.get("registered_decision") and r.get("code_hash")==sha and r.get("host")=="cs103"),None)
        if published and same:
            n["registered_decision"]=published
            if not decided:
                label=published["label"]
                n["verdict"]=("확인" if published["confirmed"] else "기각")+f"({label})"
                n["gain_s"]=published["summary"]
                n["result"]=published["summary"]
                n["analysis_s"]=("사전 문항짝 기준 통과." if published["confirmed"] else "사전 문항짝 기준 미달.")
                n["status"]="partial" if published["confirmed"] else "rejected"
                verdict=n["verdict"];note_st=n["status"];decided=True
        adopted=next((r for r in artifacts if r.get("adopt")),None)
        if adopted and not verdict:
            n["verdict"]="채택("+adopted["adopt"]+")"
            n["status"]="adopted"
            n["adopt_s"]=adopted["adopt"]
            ci=adopted["ci_pct"]
            n["gain_s"]=f'{adopted["adopt"]}의 반복 읽기/GDN 상대 PPL이 다른 단독 복원 대비 {adopted["effect_pct"]:.2f}% 낮다(95% 구간 {ci[0]:.2f}~{ci[1]:.2f}%).'
            verdict=n["verdict"];decided=True
        n["companion_jobs"]=[r for r in companions if r["tag"]==v or (r["job"]==v and r["digest"]==sha)]
        n["followup_progress"]=[{"label":r["label"],"host":r["host"],"done":sum(map(len,r["choices"].values())) if r.get("choices") else len(r.get("eval_rows",[])),"planned":r["planned"],"probes":r.get("probes",0)} for r in artifacts if r.get("code_hash")!=sha and r.get("planned") and (r.get("choices") is not None or "eval_rows" in r)]
        sft = [r for r in rs if r.get("sft_mode")]
        if sft and not decided and not lost:
            busy=[r for r in sft if r["status"]=="running"]
            training=[r for r in sft if r.get("sft_phase")=="evaluated"]
            if busy or live:
                stages={"probe":"메모리 실측","training":"미세조정","generation":"생성 평가"}
                words="·".join(dict.fromkeys(stages.get(r["sft_phase"],"시작 준비") for r in busy))
                st,why="실행 중",(words or "시작 준비")+" 중이다."
            elif any(r["status"]=="error" for r in sft):
                st,why="오류로 멈춤","실측 또는 실행이 오류로 끝났다. 행별 상태는 상세 화면에 있다."
            elif any(r.get("sft_phase") in ("queued","retry") for r in sft):
                probes=sum(r.get("sft_mode")=="probe" and r.get("sft_phase") in ("queued","retry") for r in sft)
                retry=sum(r.get("sft_phase")=="retry" for r in sft)
                st,why="실행 대기",(f"실제 대기열에서 {probes}개 행의 메모리 실측 차례를 기다린다." if probes else "실제 대기열에서 미세조정 차례를 기다린다.")+(f" 그중 {retry}개는 앞선 실측을 고쳐 다시 배정했다." if retry else "")
            elif {(r.get("variant"),sd) for r in sft for sd in ((0,) if r.get("variant")=="zero_shot" else (0,1))}.issubset({(r.get("variant"),r.get("seed")) for r in training}):
                st,why="측정 완료","모든 등록 행과 계획한 시드의 생성 평가가 완료됐다."
            else:
                st,why="다음 단계 대기","기록된 단계가 끝나 다음 실측이나 학습을 기다린다."
        elif live and decided:                                       # judged, but the notebook still writes its analysis files (0.8_J: per-token validation losses and a cost measurement after training; main 20:0x)
            st, why = "판정 끝 · 분석 파일 쓰는 중", "판정이 났고, 노트북이 남은 분석 파일(token별 검증 손실, 비용 측정)을 쓰는 중이다."
        elif live and _pd:                                           # the next part runs now (main 21:0x: 0.10_A showed 독립 검증 중 and 0% · 비교 200% although part A had finished)
            st, why = "실행 중", f"{_pd}부 측정이 끝나 결과 기록이 나왔고, 지금은 {_pn}부가 도는 중이다."
        elif live:                                                 # since 2026-11-29 20:2x (user) independent verification is no longer a gate: a run launched after the one-minute self-check is a normal run; the detail view says the verification is still going on
            _txt_only = [x for x in LOG if x.get("kind") == "verify" and x.get("exp") == v and "독립 검증" in str(x.get("title", ""))]   # the latest independent check failed on text only and the text was fixed (0.9_S 20:33 FAIL(글만), v1.1 20:35; main 21:36)
            _txt_only = bool(_txt_only) and "FAIL" in str(_txt_only[-1].get("title", "")) and "글만" in str(_txt_only[-1].get("title", "")) and any(x.get("kind") == "change" and x.get("exp") == v and "글만" in str(x.get("title", "")) and x.get("time_kst", "") >= _txt_only[-1].get("time_kst", "") for x in LOG)
            st, why = "실행 중", ("" if not sha or (sha[:8] in PASSED8 and not (vv == "FAIL" and same)) else "독립 검증은 계산을 통과했고, 지적된 글은 고쳤다." if _txt_only else "독립 검증에서 문제가 나와 노트북을 고치는 중이다. 지금 도는 실행은 계속 돈다." if vv == "FAIL" and same else "1분 자가 점검을 거쳐 띄웠고, 독립 검증은 실행과 함께 진행 중이다.")
        elif n.get("notebook_only") and not live and not earlier:
            st,why="준비 중",n["headline"]
        elif not live and not earlier and not decided and note_st=="verified" and re.search(r"배정기(?:에|에서) 등록|배정기에 등록|대기열에 등록",str(n.get("headline",""))):
            st,why="실행 대기",n["headline"]
        elif not live and not earlier and not decided and note_st=="building" and not nbp and tuple(map(int,v.split("_")[0].split("."))) >= (0,11):
            st,why="준비 중",n.get("headline") or "후보를 검증할 노트북을 작성 중이다."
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
            st, why = ("멈춤" if tr else "보류"), (hl if hl and tuple(map(int,v.split("_")[0].split("."))) >= (0,11) else (hl.split(". ")[0].rstrip(".") + "." if hl.startswith("보류") else "보류: 판정 없이 실행을 멈춰 두었다."))   # put on hold before any run started: 보류; runs were started and then stopped: 멈춤
            if v.rsplit("_", 1)[0] in PERIOD_DONE:                  # its period is closed: carried to the next period, not a stop of this board
                st = "다음 기간으로 넘김"
        elif note_st == "stopped" and rs:                            # main stopped the remaining runs on purpose (2026-11-29): the verdict is written from the finished seeds
            st, why = "분석 중", "남은 실행을 일부러 멈췄고, 끝난 seed로 판정을 쓰는 중이다."
        elif not decided and not live and any(r["phase"]=="active" for r in schedules):
            st,why="평가 중","배정한 작업이 서버에서 평가를 진행 중이다."
        elif not decided and not live and not artifacts and any(r["phase"]=="queued" for r in schedules):
            st,why="실행 대기","배정표에 등록되어 실행을 기다린다."
        elif not decided and not live and not artifacts and n["dependencies"]:
            st,why="부모 결과 대기","같은 장비에서 부모 모델의 학습과 생성 평가가 끝나면 배정한다."
        elif n["companion_jobs"] and not live:
            st,why="후속 평가 중"," · ".join(sorted(set(r["job"] for r in n["companion_jobs"])))+" 평가 노트북이 실행 중이다."
        elif artifacts and not tr and not live and not _pn and not any(r.get("status")=="error" for r in rs):
            st,why="측정 완료"," · ".join(dict.fromkeys(r["label"] for r in artifacts))+" 결과가 나왔다."
        elif _pd and any(r.get("status") == "error" for r in rs):   # the next part failed: an error, never "waiting"
            st, why = "오류로 멈춤", f"{_pd}부 측정은 끝났고, {_pn}부 실행이 오류로 멈췄다."
        elif _pd:                                                  # an earlier part is over and nothing runs: that part is measured, the next one waits (never a verification stage)
            st, why = f"측정 끝 ({_pd}부)", f"{_pd}부 측정이 끝나 결과 기록이 나왔다. {_pn}부는 아직 돌지 않고 차례를 기다린다."
        elif not earlier and not live and note_st in ("verified","ready") and sha:
            st,why="실행 대기","노트북이 준비되었고 실행을 기다린다."
        elif note_st == "planned" and sha:                           # a verified notebook deliberately deferred (the note says to what): not waiting for a GPU
            st, why = "준비 중", "검증은 통과했고, 먼저 끝나야 하는 실험의 결과가 나올 때까지 실행을 미뤄 두었다."
        elif tr and not live and v in FINALV and not any(r.get("status") == "error" for r in tr):   # runs are over and the notebook wrote its final result record: the verdict is being written, whatever the verification log says
            st, why = "분석 중", "실행이 모두 끝났고 최종 결과 기록이 나왔다. 판정을 노트에 옮기는 중이다."
        elif not tr and not live and v in FINALV and not any(r.get("status") == "error" for r in rs):   # (its notebook record is gone once the process exits: 0.10_A part B, 22:11)   # a measuring notebook (no training runs) that wrote its final record and stopped: the same
            st, why = "분석 중", "측정이 끝났고 최종 결과 기록이 나왔다. 판정을 노트에 옮기는 중이다."
        elif not live and _istop(v):
            _r = _istop(v); _rs = re.search(r"\(([^()]*)\)\s*$", str(_r.get("title", "")))
            _mid = "중간 판정" in str(_r.get("title", ""))
            st, why = "멈춤", ("중간 판정으로 남은 실행을 멈췄다" if _mid else "남은 실행을 일부러 멈췄다") + (f"({_rs.group(1)})." if _rs and not re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", _rs.group(1)) else ("(미리 정한 목표에 닿을 수 없음)." if _mid else "."))
        elif sha and not live and not (tr and all(r.get("status") == "done" for r in tr)) and [x for x in LOG if x.get("kind") == "incident" and x.get("status") not in ("done", "fixed") and (x.get("exp") == v or str(x.get("title", "")).startswith(v + " ")) and x.get("time_kst", "") >= "2026-11-29 03:30"]:   # a run stopped as invalid (open incident): the stage says why and where the fixed version stands
            _ic = [x for x in LOG if x.get("kind") == "incident" and x.get("status") not in ("done", "fixed") and (x.get("exp") == v or str(x.get("title", "")).startswith(v + " "))][-1]
            _vf = [y for y in LOG if y.get("kind") == "verify" and y.get("exp") == v and y.get("time_kst", "") >= _ic.get("time_kst", "")]
            _m = re.search(r"반복 [\d·]+번에서 NaN", str(_ic.get("title", "")) + " " + str(_ic.get("detail", "")))
            _pre = f"앞 판은 {_m.group(0)[:-len(' NaN')]} 손실이 숫자가 아닌 값이 되어 판정에 쓸 수 없어 멈췄고, " if _m else "앞 판은 판정에 쓸 수 없어 멈췄고, "
            if not _m and re.search(r"측정이 막힘|측정을 시작하지 못", str(_ic.get("title", ""))):   # the incident is a blocked memory measurement (0.9_G, 2026-11-29): no run was started, nothing was invalid
                _pre = "앞 판은 메모리 측정을 시작하지 못했고, "
            if not _m and re.search(r"prep 실패|데이터 준비.*(실패|멈)", str(_ic.get("title", ""))):   # the data preparation of the notebook failed (0.9_F, 2026-11-29): no training run was started
                _pre = "앞 판은 데이터 준비에서 멈췄고, "
            _km = re.search(r"공유 메모리 (\d+) ?KB 요구, GPU 한도 (\d+) ?KB", str(_ic.get("detail", "")))
            if not _m and re.search(r"커널", str(_ic.get("title", ""))):   # a kernel that runs on none of our GPUs (0.9_N, 2026-11-29 17:22)
                _pre = f"앞 판은 커널이 공유 메모리 {_km.group(1)} KB를 요구해(GPU 한도 {_km.group(2)} KB) 어느 GPU에서도 돌지 않았고, " if _km else "앞 판은 커널이 우리 GPU에서 돌지 않았고, "
            _fx = [y for y in LOG if y.get("kind") in ("build", "change", "code", "notebook") and v in str(y.get("exp", "")) and y.get("time_kst", "") >= _ic.get("time_kst", "")]   # a new version was written after the incident
            if _vf and re.search(r"PASS", str(_vf[-1].get("title", ""))):
                st, why = "독립 검증 통과 · 실행 대기", _pre + "고친 판이 독립 검증을 통과해 실행을 기다린다."
            elif not _fx:                                             # no new version written since the incident: it is being fixed (0.9_F v1, 0.9_N v3, 2026-11-29)
                st, why = "오류로 멈춤", _pre + "노트북을 고치는 중이다. 고친 판은 다시 독립 검증을 받는다."
            else:
                st, why = "독립 검증 중", _pre + "고친 판을 독립 검증하는 중이다."
        elif not sha and note_st == "planned":                     # no notebook and the note says planned: nobody is building it yet, so the stage follows the note (never "만드는 중")
            st, why = "준비 중", "노트만 있고 노트북은 아직 만들기 시작하지 않았다."
        elif not sha:
            st, why = "문서만 있음 · 노트북 만드는 중", "노트는 있고 노트북 파일은 아직 없다."
        elif sha[:8] in SELFOK.get(v, set()) and not earlier and not (vv in ("PASS", "FAIL") and same):   # the notebook as it is now passed the builder's one-minute self-check: it waits for its turn in the queue (independent verification runs alongside, no longer a gate)
            st, why = "실행 대기", "1분 자가 점검을 통과해 대기열에서 차례를 기다린다. 독립 검증은 뒤에서 따로 한다."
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
            st, why = "독립 검증 통과 · 실행 대기", (hl if hl.startswith("검증을 통과") else "독립 검증을 통과했고 실행을 기다린다.")   # the same words as after a fixed version passed (main 18:38: 0.9_M, 0.9_N, 0.9_O read alike)
        else:
            st, why = "독립 검증 중", "노트북을 독립 검증하는 중이다. 통과하면 실행한다."
        if st in ("다음 단계 대기", "독립 검증 통과 · 실행 대기") and not live and not decided:   # paused on purpose to make room (main 20:0x~20:3x: 0.9_M, 0.9_R, 0.9_O, 0.9_E, 0.9_P): the log row that paused it, never "waiting for the next stage"
            _lt = v.split("_")[1]
            def _paused_by(x):                                     # the candidate is the one stopped: named before the stop word in its clause, outside parentheses ("…를 멈춤(0.9_T 측정 자리)" pauses 0.9_E, not 0.9_T)
                _tt = str(x.get("title", ""))
                if x.get("kind") not in ("decision", "ops") or not re.search(r"잠시|자리", _tt):
                    return False
                for _seg in re.split(r"[;,]", _tt):
                    if "멈" not in _seg:
                        continue
                    _pre = re.sub(r"\([^()]*\)", "", _seg.split("멈")[0])
                    if v in _pre or (v in re.findall(r"\d+\.\d+_[A-Z]", str(x.get("exp", ""))) and re.search(rf"(?<![A-Za-z0-9_.]){_lt}(?=\s)", _pre)):
                        return True
                return False
            _pz = [x for x in LOG if _paused_by(x)]
            _pz = [x for x in _pz if v in str(x.get("title", ""))] or _pz   # a row that names the candidate itself first (0.9_L 19:41), then one that names it by letter
            if _pz:
                st, why = "멈춤", f"자리를 내주려고 잠시 멈췄다({str(_pz[-1].get('time_kst', ''))[11:16]} 기록). 기각이 아니고, 다시 돌 차례를 기다린다."
        if tuple(map(int,v.split("_")[0].split("."))) >= (0,9) and not live and st in ("측정 중 · 곧 실행","독립 검증 통과 · 실행 대기"):
            st,why="실행 대기","다음 실행을 기다린다."
        supplied=[r for r in artifacts if r.get("code_hash")==sha]
        final_eval=[r for r in supplied if r.get("terminal") and r.get("paired_rows")]
        general=[r for r in supplied if r.get("eval_rows") and r["part"].startswith("general_")]
        frozen=[r for r in supplied if r.get("eval_rows") and r["part"].startswith("frozen_")]
        sites=[r for r in n["partial_measurements"] if r.get("planned")==4]
        site_scope={(dep["host"],sd) for dep in n["dependencies"] if dep.get("job")=="Qwen 층별 평가" for sd in dep["ready"]+dep["waiting"]}
        site_done={(r["host"],s["seed"]) for r in supplied if r["part"].startswith("sites_s") for s in r.get("seeds",[])}
        if site_scope and site_scope<=site_done and not sites:
            st,why="측정 완료","계획한 장비와 시드에서 네 위치 조합의 짝지은 평가가 끝났다."
        elif final_eval and not decided and not live:
            st,why="측정 완료",final_eval[0]["label"]+"의 짝지은 결과와 사전 판정이 나왔다."
        elif any(r.get("part")=="public_recall" for r in supplied) and not decided:
            record=next(r for r in supplied if r.get("part")=="public_recall")
            if record["terminal"]:st,why="측정 완료","계획한 모든 가중치와 시드의 문맥 회상 평가가 끝났다."
            else:st,why=("실행 중" if live else "일부 끝남 · 나머지 대기"),f'64개 사실의 두 번 건너기에서 {len(record["eval_rows"])}/{record["planned"]}개 가중치·시드의 평가가 끝났다.'
        elif not decided and any(r["part"].startswith("paired_task_") for r in supplied):
            paired=[r for r in supplied if r["part"].startswith("paired_task_")]
            expected=set(paired[0]["planned_tasks"])
            done={r["part"].removeprefix("paired_task_") for r in paired}
            if expected<=done:st,why="측정 완료","모든 과제의 같은 장비·두 시드 짝지은 비교가 끝났다."
            else:
                names={"hotpot":"HotpotQA","twowiki":"2Wiki","wikitext":"WikiText"}
                have="·".join(names[t] for t in sorted(done));wait="·".join(names[t] for t in sorted(expected-done))
                st,why=("실행 중" if live else "일부 끝남 · 나머지 대기"),f"{have} 두 시드 짝 비교 완료. {wait} 평가를 기다린다."
        elif frozen and not decided:
            ready=sum(len(r["eval_rows"]) for r in frozen)
            stages={r["part"] for r in frozen if r.get("terminal")}
            if stages=={"frozen_hotpot","frozen_twowiki","frozen_wikitext"}:
                st,why="측정 완료","같은 학습 가중치에서 세 과제의 모든 읽기 제거 조합을 평가했다."
            else:
                st,why=("실행 중" if live else "일부 끝남 · 나머지 대기"),f"같은 학습 가중치에서 읽기를 끈 {ready}/18개 과제·조건·시드의 평가가 끝났다."
        elif general and not decided:
            tasks={r["part"] for r in general if r.get("terminal")}
            ready=sum(len(r["eval_rows"]) for r in general)
            if tasks=={"general_twowiki","general_wikitext"}:
                st,why="측정 완료","2Wiki와 WikiText의 계획한 모든 행·시드가 끝났다."
            else:
                st,why=("실행 중" if live else "일부 끝남 · 나머지 대기"),f"2Wiki·WikiText의 고정 가중치 평가 {ready}/14개 행·시드가 끝났다."
        elif sites and not decided:
            labels=[f'{r["host"]} {r["job"]} {len(r["rows"])}/{r["planned"]}개 조건 완료' for r in sites]
            st,why=("실행 중" if any(r.get("active") for r in sites) else "일부 끝남 · 나머지 대기")," · ".join(labels)+" 상태이다."
        raw=[r for r in supplied if "completed_outputs" in r]
        outputs=sum(r["completed_outputs"] for r in raw)
        probes=sum(r["completed_probes"] for r in raw)
        n["completed_outputs"]=outputs
        n["completed_probes"]=probes
        n["analysis_complete"]=bool(decided)
        if decided and not live and st=="측정 완료":
            st,why="끝남",str(n["verdict"] or note_st)+" · "+why
        if not decided and (outputs or probes) and st in ("실행 대기","독립 검증 중","독립 검증 통과 · 실행 대기","준비 중","부모 결과 대기","측정 완료"):
            if outputs:
                st,why="중간 측정",f"현재 판의 실행 결과 {outputs}건을 수집했다. 전체 판정은 아직 진행 중이다."
            else:
                st,why="실측 완료 · 본실험 대기",f"최대 입력 측정 {probes}건을 마치고 본실험을 기다린다."
        if not decided and st=="실행 대기" and sft:
            completed=sum(r.get("sft_phase")=="evaluated" for r in sft)
            measured=sum(r.get("sft_phase")=="probe_done" for r in sft)
            if completed:st,why="일부 끝남 · 나머지 대기",f"생성 평가 {completed}행 완료. "+why
            elif measured:st,why="일부 끝남 · 나머지 대기",f"최대 입력 실측 {measured}행 완료. "+why
        if decided and note_st == "dropped":
            st, why = "뺌", str(n.get("verdict") or "실행하기 전에 뺐다.")
        elif decided and note_st == "stopped":
            st, why = "멈춤", str(n.get("verdict") or "판정이 나서 남은 실행을 멈췄다.")
        elif note_st in ("hold", "on_hold") and not live and st not in ("보류", "멈춤", "다음 기간으로 넘김"):
            st, why = "보류", str(n.get("verdict") or n.get("headline") or "보류")
        elif st == "실행 대기" and CUR_P and tuple(map(int, v.split("_")[0].split("."))) < CUR_P:
            st, why = "보류", "지난 기간의 후보라 실행하지 않고 보류한다."
        n.update(stage=st, stage_cls=STAGE_CLS.get(st, "gray"), stage_why=why, stage_between=bool(between), nb_sha256=sha, stop_mid=bool(_istop(v)))
        if not decided and tuple(map(int,v.split("_")[0].split("."))) >= (0,9):
            source_status={"중간 측정":"collecting","실측 완료 · 본실험 대기":"measured_probe","평가 중":"evaluating","부모 결과 대기":"waiting_parent","후속 평가 중":"evaluating","측정 완료":"measured","일부 끝남 · 나머지 대기":"queued","다음 기간으로 넘김":"carried","모델 전체 측정으로 넘김":"carried","독립 검증 통과 · 실행 대기":"queued","측정 중 · 곧 실행":"queued","보류":"hold","실행 대기":"queued","다음 단계 대기":"queued","준비 중":"building","분석 중":"analyzing","멈춤":"stopped","오류로 멈춤":"error"}
            if st in source_status:
                n["status"]=source_status[st]
            elif st=="실행 중":
                phases={r.get("sft_phase") for r in sft if r["status"]=="running"}
                n["status"]="measuring" if phases=={"probe"} else "evaluating" if phases=={"generation"} else "running"

    except Exception as e:
        problems.append(f"{n.get('version')}: 단계 계산 실패 {e}")
for n in notes:                                                   # the candidate's latest verdict row of the research log: the detail view shows it when the note's result section was written before the verdict (0.9_A, main 21:0x)
    if n["type"] == "candidate":
        _vl = [x for x in LOG if x.get("kind") == "verdict" and (x.get("exp") == n["version"] or str(x.get("title", "")).startswith(n["version"] + " "))]
        if _vl:
            n["verdict_log"] = {k: str(_vl[-1].get(k) or "") for k in ("time_kst", "title", "detail")}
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
situation_md = open("notes/현 상황 정리.md").read() if os.path.exists("notes/현 상황 정리.md") else ""   # the 현 상황 정리 window (user request 2026-11-29 18:45)
monitor_last = {}   # the newest monitoring report (audit 11:25): an 분석 note of the running period or a decision/result row of the research log; empty when none
try:
    _runp = sorted((n["version"] for n in notes if n["type"] == "period" and n["status"] == "running"), key=lambda x: tuple(map(int, x.split("."))))
    _cands = []
    if _runp:
        for _f in glob.glob(f"notes/{_runp[-1]}/분석*.md"):
            _cands.append((datetime.fromtimestamp(os.path.getmtime(_f), timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"), "분석 노트 " + os.path.basename(_f)[:-3]))
    for _row in csv.DictReader(open("notes/research_log.csv")):
        if _row.get("kind") in ("decision", "result") and re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d", _row.get("time_kst") or ""):
            _cands.append((_row["time_kst"][:16], "연구 기록 " + ("판단" if _row["kind"] == "decision" else "결과")))
    if _cands:
        _t, _src = max(_cands)
        monitor_last = dict(time=_t, src=_src)
except Exception as _e:
    problems.append(f"monitor_last: {_e}")
critic_md = {}   # the external critic prompt (user request 2026-11-30 10:35): raw markdown and its file time, shown in a collapsed panel with a copy button
_crf = "notes/인수인계/외부 방향 크리틱 프롬프트.md"
if os.path.exists(_crf):
    critic_md = dict(file=_crf, text=open(_crf).read(), mtime=datetime.fromtimestamp(os.path.getmtime(_crf), timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"))
top_comparison = None
top_file = "notes/후보 상위 비교.md"
if os.path.isfile(top_file):
    with open(top_file) as h:
        content = h.read()
    expected = ["종합","비용","표현 용량","정답률","다른 구조와 비교","언어 모델 안에서 이득"]
    lines = content.splitlines()
    def top_cells(line):
        return [x.strip().replace("\\|","|") for x in re.split(r"(?<!\\)\|",line.strip().strip("|"))]
    for ix,line in enumerate(lines):
        if not line.lstrip().startswith("|") or top_cells(line)!=expected:continue
        body=[]
        for line in lines[ix+2:]:
            if not line.lstrip().startswith("|"):break
            body.append(top_cells(line))
        if len(body)==3 and all(len(row)==6 and all(row) for row in body):
            stamp=re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d(?::\d\d)?)\s*KST",content)
            details={m.group(1).strip():m.group(2).strip() for m in re.finditer(r"^## (\d+\.\d+_[A-Z](?:[ \t]+[\w.-]+)?)[^\n]*\n(.*?)(?=^## |\Z)",content,re.M|re.S)}
            ref_section=re.search(r"^## 그래프 비교 기준\s*\n(.*?)(?=^## |\Z)",content,re.M|re.S)
            references={}
            if ref_section:
                for row in ref_section.group(1).splitlines():
                    cells=top_cells(row) if row.startswith("|") else []
                    if len(cells)==3 and all(re.fullmatch(r"\d+\.\d+_[A-Z] [\w.-]+",c) for c in cells[:2]):
                        references[cells[0]]={"baseline":cells[1],"control":cells[2] if re.fullmatch(r"\d+\.\d+_[A-Z] [\w.-]+",cells[2]) else None}
            stage_section=re.search(r"^## 단계별 대조\s*\n(.*?)(?=^## |\Z)",content,re.M|re.S)
            latest_section=re.search(r"^## 최신 짝지은 측정\s*\n(.*?)(?=^## |\Z)",content,re.M|re.S)
            archive=[]
            for section in ("이전 상위 후보","상위 후보의 직접 대조군"):
                match=re.search(r"^## "+section+r"\s*\n(.*?)(?=^## |\Z)",content,re.M|re.S)
                if not match:continue
                for line in match.group(1).splitlines():
                    if not line.startswith("|"):continue
                    cells=top_cells(line)
                    if len(cells)==6 and re.match(r"^(이전 후보|대조군)\s*·\s*\d+\.\d+_[A-Z] ",cells[0]):
                        archive.append(cells)
            _intro=re.search(r"근거 확인 시각[^\n]*\n+(.+?)\n\s*\n",content,re.S)   # the sentence(s) under the stamp: how the board is ranked (audit 11:25)
            top_comparison=dict(intro=" ".join(_intro.group(1).split()) if _intro else "",archive=archive,latest=latest_section.group(1).strip() if latest_section else "",stages=stage_section.group(1).strip() if stage_section else "",headers=expected,rows=body,source=top_file,asof=stamp.group(1) if stamp else "",details=details,references=references)
        break
cost_notes = []
for title in ("비용_소형모델", "비용_0.10_C", "비용_Qwen"):
    file = "notes/인수인계/agent_reports/" + title + ".md"
    if os.path.isfile(file):
        with open(file) as h:
            text = h.read().strip()
        section = re.search(r"^## 대시보드[ \t]*\n(.*?)(?=^## |\Z)",text,re.M|re.S)
        cost_notes.append(dict(file=file,title=title,text=section.group(1).strip() if section else text))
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
                                                       aux=float(r.get("hop_aux") or 0), bs=bs, ms=round(ms, 2), quiet=r.get("quiet")))   # quiet False: measured on a busy card
            except Exception:
                continue
        for key, rs in groups.items():
            base = [x for x in rs if x["n_square"] == 0 and x["row"] in ("", "gdn", "none")]
            if not base:
                continue
            for x in rs:
                if x["n_square"] > 0:
                    out.append(dict(x, ratio=round(x["ms"] / base[-1]["ms"], 3), kind=key[0], busy=bool(x.get("quiet") is False or base[-1].get("quiet") is False)))   # either side measured on a busy card (main 21:36)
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
                e = dict({k: r.get(k) for k in ("version", "limit", "metric", "value", "compare", "target", "better", "setting", "seeds", "interim", "verdict", "time", "report_only", "solves_limit", "part")}, host=host)
                try:                                              # answer-in-context recall bpb per task and seed (0.10_A part B, field m3): (new − old) / old in %, negative = the new layer is better (main 22:1x)
                    m3 = r.get("m3")
                    if isinstance(m3, dict):
                        e["m3pct"] = {t: [round(100 * (p_ - g_) / g_, 2) for g_, p_ in zip(x["bpb"]["gdn"]["in"], x["bpb"]["plain"]["in"]) if g_] for t, x in m3.items() if isinstance(x, dict) and isinstance(x.get("bpb"), dict)}
                except Exception:
                    pass
                try:                                              # the notebook's own summary next to the record (0.10_H: results/h_<tag>/<part>/summary.json): the new − old pair (P1) per group of places, nats, per seed
                    for sf in glob.glob(f"backup/{host}/results/h_{r['version']}/*/summary.json"):
                        pp = (json.load(open(sf)).get("pairs") or {}).get("P1") or {}
                        e["p1"] = {gk: dict(point=gv.get("point"), seeds=[q[0] for q in (gv.get("per_seed") or {}).values() if isinstance(q, list) and q]) for gk, gv in pp.items() if isinstance(gv, dict) and isinstance(gv.get("point"), (int, float))}
                except Exception:
                    pass
                out.append(e)   # part: the notebook part a record belongs to ("A", "B"; 0.10_A, 2026-11-29 21:0x)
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
            if len(p) != 5 or not p[0].strip():                   # scripts/mlml.sh status: id|name|gres|partition|state (the partition is the server's name)
                continue
            m = re.search(r"gpu(?::[\w.-]+)?[:=](\d+)", p[2])
            jobs.append(dict(id=p[0].strip(), name=p[1].strip(), state=p[4].strip(), gpus=int(m.group(1)) if m else 0, elapsed="", node=p[3].strip()))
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
from candidate_overview import overview_cells
board_metrics=overview_cells(notes,top_comparison,sres,mcost)
json.dump(dict(stage_schema=2,board_metrics=board_metrics,updated=now, gpus=g, gpus_penguin=gp, penguin_hw=penguin_hw, hosts=HOSTS, runs=runs, notes=notes, baseline=base, limits_md=limits_md, cost_notes=cost_notes, top_comparison=top_comparison, situation_md=situation_md, critic_md=critic_md, monitor_last=monitor_last, model_cost=mcost, bench=bench, std_results=sres, page_stamp=page_stamp, mlml=mlml), open("dashboard/status.json.tmp", "w"), ensure_ascii=False)
import os; os.replace("dashboard/status.json.tmp", "dashboard/status.json")
PY
  sleep 5
done
