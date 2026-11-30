"""Register matched 2Wiki/WikiText evaluations with the existing GB10 safety scheduler."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import shlex
import time

ROOT=Path("/home/penguin/Square_Attention")
OPS=ROOT/"tmp/ops"
SHA="dfb296a5cc360293ab6bd66b1d54b2a8a55da09c128321eed1f49a4a34dcfbba"
NB=next((OPS/SHA).glob("0.11_Cgeneral *.ipynb"))
TOKEN="1ded13fd"
GPU_UUID="GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc"
OUT=ROOT/"results/general_0.11_C"
PAIRS=[(row,0 if row=="zero_shot" else 1,task) for task in ("twowiki","wikitext") for row in ("square","all_lora","plain","zero_shot")]
assert os.uname().nodename=="penguin" and hashlib.sha256(NB.read_bytes()).hexdigest()==SHA

def register(row,seed,task):
    key=f"{task}_{row}_s{seed}_{TOKEN}_{SHA[:8]}"
    target=OUT/(key+".json")
    marker=OUT/("probe_"+key+".json")
    def verified(path,phase):
        d=json.loads(path.read_bytes())
        assert (d["task"],d["row"],d["seed"],d["host"],d["gpu"],d["evaluator_sha"],d["phase"])==(task,row,seed,"penguin","NVIDIA GB10",SHA,phase)
        return d
    if target.exists():
        verified(target,"eval")
        return True
    mode="probe"
    cap=3.5 if task=="twowiki" else 4.5
    if marker.exists():
        m=verified(marker,"probe")
        assert 0<m["reserved_gib"]<=cap
        mode="train"
        cap=math.ceil((1.2*m["reserved_gib"]+.15)*10)/10
    assert 0<cap<=6 and cap+6<=12
    name=("probe_" if mode=="probe" else "")+f"qwen_c_general_{key}_{mode}"
    env=dict(NB_MODE=mode,NB_E_TASK=task,NB_ROW=row,NB_SEED=str(seed),NB_MEM_CAP_GB=str(cap),NB_HOST="penguin",
        NB_GPU_LIMIT_GB="93",NB_GPU_IGNORE_PIDS="4605",CUDA_VISIBLE_DEVICES=GPU_UUID,NB_QA_ROOT=str(ROOT/"tmp/qwen-public-data"),
        HF_HUB_CACHE=str(ROOT/"tmp/qwen-hub"),HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TMPDIR=str(ROOT/"tmp"),
        TRITON_CACHE_DIR=str(ROOT/"tmp/triton_cache"),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd=f"cd {ROOT} && export PATH={ROOT}/.venv/bin:$PATH && "
    hash_line=shlex.quote(f"{SHA}  {NB}")
    cmd+=f"test -d /proc/4605 && echo {hash_line} | sha256sum -c - && "
    cmd+=" ".join(f"{k}={shlex.quote(v)}" for k,v in env.items())+" scripts/nbrun.sh "+shlex.quote(str(NB))
    with (OPS/"pqueue.txt").open("a+") as queue:
        fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0)
        names={line.split("|",1)[0] for line in queue}
        if name not in names:
            queue.write(f"{name}|12|{cmd}\n");queue.flush()
            print("registered",name,"cgroup 12 GiB; allocator",cap,flush=True)
    return False

if __name__=="__main__":
    with (OPS/("qwen_c_general_"+SHA[:8]+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            # Let the first maximum prompt validate shared GB10 runtime before adding any other job.
            first=PAIRS[0]
            register(*first)
            marker=OUT/f"probe_{first[2]}_{first[0]}_s{first[1]}_{TOKEN}_{SHA[:8]}.json"
            if marker.exists() and all([register(*pair) for pair in PAIRS]):
                break
            time.sleep(12)
