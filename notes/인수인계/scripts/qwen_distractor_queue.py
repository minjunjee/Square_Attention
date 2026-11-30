"""Queue matched frozen-adapter trials for the 128-question distractor assessment."""
from pathlib import Path
import hashlib
import json
import math
import os
import time
import fcntl

ROOT=Path.cwd()
SCHED=Path("/data/daehan/tmp/l09")
NB=ROOT/"code/0.12/0.12_C 일반 LoRA와 Square의 방해문단 비교.ipynb"
SHA="b1897b81a79d0e593858d0ea30a608f91bfee15a68fc8d2e6657a79180120d34"
C="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D="794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
DATA="f7dcfae5dd19bc7a2691e9d672a4367171b69662762d60786637d7e1790713c7"

def prepare():
    host=os.uname().nodename
    token=hashlib.sha256((host+"/"+GPU).encode()).hexdigest()[:8]
    full=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        queued={words[4] for line in f if len(words:=line.split())==8 and words[1]=="CMD"}
        for seed in (0,1):
            for row in ("all_lora","square","plain"):
                base,tag=(C,"0.11_C") if row=="all_lora" else (D,"0.11_D")
                source=ROOT/f"results/sft_{tag}"/f"{row}_s{seed}_{token}_{base[:8]}.json"
                if not source.is_file():continue
                record=json.loads(source.read_text())
                assert record["steps"]==64 and record["notebook_sha"]==base and len(record["items"])==128
                prod=f"{source.stem}_a0_{SHA[:8]}"
                result=ROOT/"results/distractor_0.12_C"
                mode,cap="probe",3.5
                marker=result/f"probe_{prod}.json"
                if marker.is_file():
                    m=json.loads(marker.read_text())
                    assert m["identity"]==record["identity"]+[SHA,DATA,False] and 0<m["reserved_gib"]<=3.5
                    mode,cap="train",math.ceil(1.2*m["reserved_gib"]*10)/10
                    full+=1
                job=f"distractor_{row}_s{seed}_{mode}_{SHA[:8]}"
                if job in queued:continue
                env=(f"NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},"
                     "NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1")
                f.write(f"0 CMD {SHA} 0.12_C {job} {cap+2:.1f} 93 {env}\n")
                print(job,flush=True)
    return full==6

if __name__=="__main__":
    assert hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_distractor_012c.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not prepare():time.sleep(20)
