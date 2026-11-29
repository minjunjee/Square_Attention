"""Register matched real-document residual and attention-value delivery with the existing GB10 safety scheduler."""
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
SHA="b456d442fbe5ceaae878097b3a957a5b097c5c2f9a7b3f58188d6a93ab64b676"
NB=next((OPS/SHA).glob("0.14_T *.ipynb"))
TOKEN="1ded13fd"
GPU_UUID="GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc"


assert os.uname().nodename=="penguin" and hashlib.sha256(NB.read_bytes()).hexdigest()==SHA



OUT=ROOT/"results/sft_0.14_T"
def register(delivery):
    row="two"
    folder=OUT/delivery
    probe=next(iter(folder.glob("probe_"+row+"_*.json")),None)
    result=folder/f"{row}_s1_{TOKEN}_{SHA[:8]}.json"
    if result.exists():
        r=json.loads(result.read_bytes());assert r['steps']==64 and r['notebook_sha']==SHA and r['host']=='penguin' and r['address_source']==delivery
        return True
    if probe is None:
        mode="probe";seed=0;cap=5.8;name=f"probe_hotpot_value_{delivery}_{row}_gb10_s0_{SHA[:8]}"
    else:
        r=json.loads(probe.read_bytes());assert (r['host'],r['notebook_sha'],r['row'],r['steps'])==('penguin',SHA,row,2) and r['address_source']==delivery
        cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
        assert r['trainable']==r['grad_params']==2822500 and 0<cap<=5.8 and cap+6<=12
        mode="train";seed=1;name=f"hotpot_value_{delivery}_{row}_gb10_s1_{SHA[:8]}"
    env=dict(NB_T_DELIVERY=delivery,NB_MODE=mode,NB_ROW=row,NB_SEED=str(seed),NB_MEM_CAP_GB=str(cap),NB_GPU_LIMIT_GB="93",
             NB_HOST="penguin",NB_GPU_IGNORE_PIDS="4605",CUDA_VISIBLE_DEVICES=GPU_UUID,NB_QA_ROOT=str(ROOT/"tmp/qwen-public-data"),
             HF_HUB_CACHE=str(ROOT/"tmp/qwen-hub"),HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TMPDIR=str(ROOT/"tmp"),
             TRITON_CACHE_DIR=str(ROOT/"tmp/triton_cache"),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd=f"cd {ROOT} && export PATH={ROOT}/.venv/bin:$PATH && test -d /proc/4605 && "
    cmd+="echo "+shlex.quote(f"{SHA}  {NB}")+" | sha256sum -c - && "
    cmd+=" ".join(f"{k}={shlex.quote(v)}" for k,v in env.items())+" scripts/nbrun.sh "+shlex.quote(str(NB))
    with (OPS/"pqueue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        if all(line.split("|",1)[0]!=name for line in f):
            f.write(f"{name}|12|{cmd}\n");f.flush();print(name,cap,flush=True)
    return False
assert (ROOT/"results/sft_0.11_C/all_lora_s1_1ded13fd_feb734fa.json").is_file()
with (OPS/('hotpot_delivery_'+SHA[:8]+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not all([register(row) for row in ('value','residual')]):time.sleep(8)
