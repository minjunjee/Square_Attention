"""Evaluate each genuinely completed checkpoint on the exact original 512 recall prompts."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

SCHED=Path("/data/daehan/tmp/l09")
EVAL="bcb6d1b6ffb6be8945161da47f89886c441775cd939ec9616d8d25b2b554484d"
PARENTS={"0.12_K":("c5e789dc55335eb1289ee06a59b5361a2663de9df803c5118ec537f25cd54a52",("content","constant")),
         "0.13_C":("d997fc87f42959ceb0135edc5e0bc3254b05a197e888723d7a233e0b30a3e432",("shift_two","sham_two","shift_one","sham_one"))}
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
HOST=os.uname().nodename
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]


def refresh():
    finished=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={v[4] for line in f if len(v:=line.split())==8 and v[1]=="CMD"}
        for parent,(sha,rows) in PARENTS.items():
            for row in rows:
                for seed in (0,1):
                    stem=f"{row}_s{seed}_{TOKEN}_{sha[:8]}"
                    prefix="hotpot_" if parent=="0.12_K" else ""
                    source=Path("results")/("sft_"+parent)/(prefix+stem+".json")
                    if not source.is_file():continue
                    src=json.loads(source.read_bytes())
                    assert (src["notebook_sha"],src["mode"],src["seed"],src["row"],len(src["items"]))==(sha,"train",seed,row,128)
                    dest=Path("results/public_recall_0.13_D")/parent
                    key=f"{row}_s{seed}_{TOKEN}_{EVAL[:8]}"
                    if (dest/(key+".json")).exists():
                        finished+=1;continue
                    marker=dest/("probe_"+key+".json");mode="probe";cap=3.5
                    if marker.exists():
                        m=json.loads(marker.read_bytes())
                        assert (m["evaluator_sha"],m["source_sha"],m["host"],m["gpu"],m["phase"])==(EVAL,sha,HOST,GPU,"probe")
                        mode="train";cap=math.ceil(10*1.2*m["reserved_gib"])/10
                    ident=f"transferrecall_{parent}_{row}_s{seed}_{EVAL[:8]}_{mode}"
                    if ident in known:continue
                    env=f"NB_CAPACITY_PARENT={parent},NB_MODE={mode},NB_ROW={row},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1"
                    f.write(f"-1 CMD {EVAL} 0.13_D {ident} {cap+2:.1f} 93 {env}\n");f.flush();known.add(ident)
                    print(ident,flush=True)
    return finished==12


if __name__=="__main__":
    assert HOST=="aiclass" and hashlib.sha256(next(Path("code/0.13").glob("0.13_D *.ipynb")).read_bytes()).hexdigest()==EVAL
    with (SCHED/"qwen_capacity_013d.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not refresh():time.sleep(20)
