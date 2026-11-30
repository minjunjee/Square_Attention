"""Launch scored Qwen benchmarks after measuring each actual task and frozen model."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT=Path.cwd()
SCHED=Path("/data/daehan/tmp/l09")
NB=ROOT/"code/0.12/0.12_E 두 번째 다단계 QA와 일반 문서 평가.ipynb"
SHA="4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca"
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
HOST=os.uname().nodename
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]
TASKS=("twowiki","wikitext")
ROWS=("all_lora","square","plain","zero_shot")

def fill():
    complete=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        queued={parts[4] for line in f if len(parts:=line.split())==8 and parts[1]=="CMD"}
        for seed in (0,1):
            for task in TASKS:
                for row in ROWS:
                    if row=="zero_shot" and seed:continue
                    key=f"{task}_{row}_s{seed}_{TOKEN}_{SHA[:8]}"
                    marker=ROOT/"results/general_0.12_E"/("probe_"+key+".json")
                    mode="probe"; cap=4.5 if task=="wikitext" else 3.5
                    if marker.is_file():
                        rec=json.loads(marker.read_text())
                        assert (rec["task"],rec["row"],rec["seed"],rec["gpu"],rec["host"],rec["evaluator_sha"],rec["phase"])==(task,row,seed,GPU,HOST,SHA,"probe")
                        assert 0<rec["reserved_gib"]<=cap
                        mode="train";cap=math.ceil(1.2*rec["reserved_gib"]*10)/10
                        complete+=1
                    job=f"gen_{key}_{mode}"
                    if job in queued:continue
                    env=(f"NB_E_TASK={task},NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},"
                         "NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1")
                    pri=-2 if seed==0 and row in ("square","all_lora") else 0
                    f.write(f"{pri} CMD {SHA} 0.12_E {job} {cap+2:.1f} 93 {env}\n")
                    print(job,flush=True)
    return complete==14

if __name__=="__main__":
    assert hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_general_012e.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fill():time.sleep(20)
