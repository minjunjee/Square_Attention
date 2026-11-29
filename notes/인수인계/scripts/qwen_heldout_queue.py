"""Use the existing cs103 ledger for disjoint, preregistered QA comparisons."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT=Path.cwd()
SHA="7393ca3a6aaa296150c4a02371445b75d3d6c26bfb13ca0a6ca3393c4864c4e7"
HOST=os.uname().nodename
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]
SCHED=Path("/data/daehan/tmp/l09")

def fill():
    ready=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={v[4] for line in f if len(v:=line.split())==8 and v[1]=="CMD"}
        for arm in ("all_lora","square","off","plain"):
            row="square" if arm=="off" else arm
            for task in ("hotpot","twowiki"):
                for seed in (0,1):
                    stem=f"{task}_{arm}_s{seed}_{TOKEN}_{SHA[:8]}"
                    marker=ROOT/"results/heldout_0.12_L"/("probe_"+stem+".json")
                    cap=3.5;mode="probe"
                    if marker.is_file():
                        m=json.loads(marker.read_bytes())
                        assert (m["arm"],m["row"],m["task"],m["seed"],m["evaluator_sha"],m["phase"],m["host"],m["gpu"])==(arm,row,task,seed,SHA,"probe",HOST,GPU)
                        assert 0<m["reserved_gib"]<=cap
                        cap=math.ceil(1.2*m["reserved_gib"]*10)/10;mode="train";ready+=1
                    key=f"newqa_{stem}_{mode}"
                    if key in known:continue
                    env=(f"NB_MODE={mode},NB_ROW={row},NB_L_ARM={arm},NB_L_TASK={task},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},"
                         "HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,NB_QA_ROOT=/data/daehan/qa_data")
                    f.write(f"1 CMD {SHA} 0.12_L {key} {cap+2:.1f} 93 {env}\n")
                    print(key,flush=True)
    return ready==16

if __name__=="__main__":
    assert HOST=="aiclass" and hashlib.sha256(next((ROOT/"code/0.12").glob("0.12_L *.ipynb")).read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_heldout_012l.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fill():time.sleep(20)
