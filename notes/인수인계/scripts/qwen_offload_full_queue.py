"""Switch only the unlaunched logical full-SFT probe, then queue the measured equivalent implementation once."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import time

ROOT=Path("/data/daehan/Square_Attention")
D=Path("/data/daehan/tmp/l09")
BASE="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
SHA="64cc09dd34e73d823865ad7d7274183dfd40896e59f8a3f9d6d8bc3ebdc91832"
HOST=os.uname().nodename;assert HOST=="aiclass"
NB=next((ROOT/"code/0.11").glob("0.11_Cfull *.ipynb"))
assert hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
PROBE="qwen_sft_full_sft_probe_"+BASE[:8]
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TAG=hashlib.sha256(f"{HOST}/{GPU}/{BASE}".encode()).hexdigest()[:12]
MARKER=ROOT/"results/sft_offload_validation_0.11_C"/f"probe_full_sft_{TAG}_{SHA[:8]}.json"
def started():
    return {l.split()[0].removeprefix("CMD_") for l in (D/"sched_state.txt").read_text().splitlines() if l.startswith("CMD_")}
def script_env(mode,seed,cap):
    return f"NB_MODE={mode},NB_ROW=full_sft,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1"
def convert():
    with (D/"queue.txt").open("r+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        lines=f.readlines();rows=[(i,l) for i,l in enumerate(lines) if len(w:=l.split())==8 and w[4].decode()==PROBE]
        assert len(rows)==1
        i,old=rows[0];w=old.split()
        if w[2].decode()==SHA:return True
        assert w[2].decode()==BASE and float(w[5])==26 and w[3]==b"0.11_C"
        if PROBE in started() or (ROOT/"logs/sched"/f"CMD_{PROBE}.out").exists():return False
        canonical=ROOT/"results/sft_0.11_C"/f"probe_full_sft_{TAG}.json"
        assert not canonical.exists()
        new=f"-2 CMD {SHA} 0.11_Cfull {PROBE} 14 93 {script_env('probe',0,12)}\n".encode()
        # Editing the identical byte span preserves other concurrent writers and the scheduler's final exact-line check.
        assert len(new)<=len(old),(len(new),len(old))
        new=new.replace(b" CMD",b" "*(1+len(old)-len(new))+b"CMD",1)
        assert len(new)==len(old)
        os.pwrite(f.fileno(),new,sum(map(len,lines[:i])));os.fsync(f.fileno())
        print("replaced unlaunched booking",PROBE,"26 to 14 GiB",flush=True)
        return True
def train():
    r=json.loads(MARKER.read_bytes())
    assert (r["host"],r["gpu"],r["row"],r["seed"],r["steps"],r["mode"],r["implementation_sha"],r["notebook_sha"])==(HOST,GPU,"full_sft",0,2,"probe",SHA,BASE)
    assert r["identity"][4:6]==["7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416","24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552"]
    assert len(r["two_step_parity"])==2 and all(x["full_parameter_f32_master_and_moments_bitwise_equal"] and x["global_gradient_norm_bitwise_equal"] and x["compared_elements"]==r["grad_params"] for x in r["two_step_parity"])
    assert 0<r["reserved_gib"]<=r["cap_gib"]==12
    cap=math.ceil((1.15*r["reserved_gib"]+.2)*10)/10
    with (D/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        jobs={w[4]:w for l in f if len(w:=l.split())==8}
        for seed in (0,1):
            name=f"qwen_sft_full_sft_train_s{seed}_{BASE[:8]}"
            if name in jobs:
                assert jobs[name][2]==SHA
                continue
            assert name not in started()
            f.write(f"-1 CMD {SHA} 0.11_Cfull {name} {cap+2:.1f} 93 {script_env('train',seed,cap)}\n");f.flush()
            print("registered",name,"cap",cap,"actual probe",r["reserved_gib"],flush=True)
if __name__=="__main__":
    with (D/("full_offload_"+SHA[:8]+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not convert():print("original already active; left intact",flush=True)
        else:
            while not MARKER.is_file():time.sleep(12)
            train()
