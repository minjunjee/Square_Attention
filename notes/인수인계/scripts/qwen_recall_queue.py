"""Book a measured slot for each frozen Qwen memory evaluation."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT=Path.cwd()
SHA="68f13cad2d6574e8391bad6ccd0e3444a99a36d69342109044f2b92c3f17e64f"
HOST=os.uname().nodename
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]
SCHED=Path("/data/daehan/tmp/l09")

def fill():
    ready=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={v[4] for line in f if len(v:=line.split())==8 and v[1]=="CMD"}
        for row in ("all_lora","square","plain","zero_shot"):
            for seed in ((0,) if row=="zero_shot" else (0,1)):
                stem=f"{row}_s{seed}_{TOKEN}_{SHA[:8]}"
                marker=ROOT/"results/public_recall_0.12_J"/("probe_"+stem+".json")
                cap=4.5;mode="probe"
                if marker.is_file():
                    m=json.loads(marker.read_bytes())
                    assert (m["row"],m["seed"],m["evaluator_sha"],m["phase"],m["host"],m["gpu"])==(row,seed,SHA,"probe",HOST,GPU)
                    assert 0<m["reserved_gib"]<=cap
                    cap=math.ceil(1.2*m["reserved_gib"]*10)/10;mode="train";ready+=1
                key=f"capacity_{stem}_{mode}"
                if key in known:continue
                env=(f"NB_MODE={mode},NB_ROW={row},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},"
                     "HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,NB_QA_ROOT=/data/daehan/qa_data")
                f.write(f"0 CMD {SHA} 0.12_J {key} {cap+2:.1f} 93 {env}\n")
                print(key,flush=True)
    return ready==7

if __name__=="__main__":
    assert HOST=="aiclass" and hashlib.sha256(next((ROOT/"code/0.12").glob("0.12_J *.ipynb")).read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_recall_012j.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fill():time.sleep(20)
