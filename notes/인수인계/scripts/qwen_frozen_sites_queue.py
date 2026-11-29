"""Register the same trained Square adapter with either selected layer disabled."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT=Path.cwd()
NB=next((ROOT/"code/0.12").glob("0.12_H *.ipynb"))
SHA="4642ce7a3c165e1fa94a9f32473deedde7f996197c8c0731d424d68ec03d274f"
HOST=os.uname().nodename
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]
SCHED=Path("/data/daehan/tmp/l09")


def fill():
    ready=0
    with (SCHED/"queue.txt").open("a+") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX);fp.seek(0)
        known={v[4] for line in fp if len(v:=line.split())==8 and v[1]=="CMD"}
        for mask in ("neither","only8","only20"):
            for seed in (0,1):
                for task in ("wikitext","hotpot","twowiki"):
                    key=f"{task}_{mask}_s{seed}_{TOKEN}_{SHA[:8]}"
                    marker=ROOT/"results/frozen_sites_0.12_H"/("probe_"+key+".json")
                    mode="probe";cap=4.5 if task=="wikitext" else 3.5
                    if marker.is_file():
                        m=json.loads(marker.read_bytes())
                        assert (m["task"],m["mask"],m["seed"],m["host"],m["gpu"],m["evaluator_sha"],m["phase"])==(task,mask,seed,HOST,GPU,SHA,"probe")
                        assert 0<m["reserved_gib"]<=cap
                        cap=math.ceil(1.2*m["reserved_gib"]*10)/10;mode="train";ready+=1
                    job=f"frozen_{key}_{mode}"
                    if job in known:continue
                    env=(f"NB_H_TASK={task},NB_H_MASK={mask},NB_ROW=square,NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},"
                         "NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1")
                    priority=-1 if mask=="neither" else 1
                    fp.write(f"{priority} CMD {SHA} 0.12_H {job} {cap+2:.1f} 93 {env}\n")
                    print(job,flush=True)
    return ready==18


if __name__=="__main__":
    assert HOST=="aiclass" and hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_frozen_012h.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fill():time.sleep(20)
