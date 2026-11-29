"""Schedule the fixed-weight Qwen site comparison on the same host as its trained adapter."""
import fcntl
import hashlib
import json
import math
import os
import shlex
import time
from pathlib import Path

PROJECT = Path.cwd()
C_SHA = "feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
G_SHA = "594fc42d2afed669d552882ab976a1be8d71fe0d70ec251b1f97067c9f5d12f8"
G_NB = Path("code/0.11/0.11_G 공개 Qwen 두 위치의 읽기 분리.ipynb")
QUEUE = Path("/data/daehan/tmp/l09/queue.txt")
REV = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"

def register(queue, job, line, penguin):
    with queue.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        for entry in stream:
            fields = entry.rstrip().split("|") if penguin else entry.split()
            existing = fields[0] if penguin else (fields[4] if len(fields) == 8 else None)
            if existing == job:
                return
        stream.write(line + "\n")
        print(job, flush=True)

def queue_site(source, penguin):
    r = json.loads(source.read_text())
    host = os.uname().nodename
    gpu = "NVIDIA GB10" if penguin else "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    if not (r.get("host") == host and r.get("gpu") == gpu and r.get("mode") == "train"
            and r.get("row") == "square" and r.get("notebook_sha") == C_SHA
            and r.get("revision") == REV and r.get("steps") == 64 and len(r.get("items",[])) == 128):
        return False
    token=hashlib.sha256((host+"/"+gpu).encode()).hexdigest()[:8]
    seed = r["seed"]
    checkpoint = PROJECT/"ckpt/0.11/0.11_C_sft"/(source.stem+".pt")
    if not checkpoint.is_file():return False
    out = PROJECT/"results/sites_0.11_G"
    probe = out/(source.stem+"_"+G_SHA[:8]+"_probe.json")
    cap=3.5
    mode="probe"
    if probe.is_file():
        pr=json.loads(probe.read_text())
        assert pr["identity"][:9] == [G_SHA,*r["identity"]]
        with checkpoint.open("rb") as stream: ck_digest=hashlib.file_digest(stream,"sha256").hexdigest()
        assert pr["identity"][-1] == ck_digest and pr["reserved_gib"]>0
        mode="eval"
        cap=math.ceil(1.2*pr["reserved_gib"]*10)/10
    job=f"qwen_sites_{mode}_s{seed}_{token}_{G_SHA[:8]}"
    data=PROJECT/"tmp/qwen-public-data" if penguin else Path("/data/daehan/qa_data")
    cache=PROJECT/"tmp/qwen-hub" if penguin else Path("/data/daehan/hf_home/hub")
    flags=[f"NB_MODE={mode}","NB_ROW=square",f"NB_SEED={seed}",f"NB_MEM_CAP_GB={cap}",
           f"NB_QA_ROOT={data}",f"HF_HUB_CACHE={cache}","HF_HUB_OFFLINE=1"]
    if penguin:
        assert cap<=6
        flags.extend(["NB_HOST=penguin","NB_GPU_LIMIT_GB=93","NB_GPU_IGNORE_PIDS=4605",
                      "CUDA_VISIBLE_DEVICES=GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc",
                      f"TMPDIR={PROJECT}/tmp",f"TRITON_CACHE_DIR={PROJECT}/tmp/triton_cache",
                      "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"])
        cmd="cd "+shlex.quote(str(PROJECT))+" && export PATH="+shlex.quote(str(PROJECT/".venv/bin"))+':$PATH && '
        cmd+=" ".join(map(shlex.quote,flags))+" scripts/nbrun.sh "+shlex.quote(str(G_NB))
        register(PROJECT/"tmp/ops/pqueue.txt",job,f"{job}|12|{cmd}",True)
    else:
        register(QUEUE,job,f"0 CMD {G_SHA} 0.11_G {job} {cap+2:.1f} 93 "+",".join(flags),False)
    return mode=="eval"

if __name__=="__main__":
    assert hashlib.sha256((PROJECT/G_NB).read_bytes()).hexdigest()==G_SHA
    penguin=os.uname().nodename=="penguin"
    seeds={1} if penguin else {0,1}
    lockdir=PROJECT/"tmp/ops" if penguin else QUEUE.parent
    with (lockdir/"qwen_sites_after_sft.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            submitted=set()
            for src in (PROJECT/"results/sft_0.11_C").glob("square_s*_*.json"):
                if queue_site(src,penguin): submitted.add(json.loads(src.read_text())["seed"])
            if seeds<=submitted:break
            time.sleep(20)
