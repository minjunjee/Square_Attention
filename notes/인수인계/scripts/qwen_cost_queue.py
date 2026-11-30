"""Register the per-layer and full SFT timing after an on-device maximum shape probe."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import time

sha="3a25dffd171a5839db184d67503d744d0fbb6dcb50bdaa74aeb246176bbbeef7"
root=Path("/data/daehan/Square_Attention")
sched=Path("/data/daehan/tmp/l09")
device="NVIDIA RTX PRO 6000 Blackwell Server Edition"
host=os.uname().nodename
assert host=="aiclass"
os.chdir(root)
file=next(Path("code/0.11").glob("0.11_Dcost *.ipynb"))
assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
token=hashlib.sha256((host+"/"+device).encode()).hexdigest()[:8]
out=Path("results/qwen_cost_0.11_D")
probe=out/f"probe_{token}_{sha[:8]}.json"
done=out/f"time_{token}_{sha[:8]}.json"
with (sched/"d_qwen_cost_3a25dffd.lock").open("a") as singleton:
    fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not done.is_file():
        mode="time" if probe.is_file() else "probe"
        if mode=="probe":cap=4.2
        else:
            rec=json.loads(probe.read_bytes())
            assert (rec["host"],rec["gpu"],rec["evaluator_sha"],rec["mode"],rec["cycles"])==(host,device,sha,"probe",1)
            assert len(rec["checkpoint_sha256"])==3 and rec["lengths"]==[383]*4 and 0<rec["reserved_gib"]<=rec["cap_gib"]
            cap=math.ceil((1.2*rec["reserved_gib"]+.15)*10)/10
        name="qwen_layer_cost_"+mode+"_"+sha[:8]
        with (sched/"queue.txt").open("a+") as queue:
            fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0)
            seen={v[4] for line in queue if len(v:=line.split())==8}
            if name not in seen:
                queue.write(f"0 CMD {sha} 0.11_Dcost {name} {cap+2:.1f} 93 NB_COST_PHASE={mode},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1\n");queue.flush()
                print("registered",name,cap,flush=True)
        time.sleep(15)
    print("timings complete",done,flush=True)
