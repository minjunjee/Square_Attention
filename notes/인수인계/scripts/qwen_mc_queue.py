"""Schedule and compare six frozen Qwen adapters on the same host, tasks, seeds and official document IDs."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT=Path("/data/daehan/Square_Attention")
SCHED=Path("/data/daehan/tmp/l09")
NB=Path("code/0.11/0.11_Dmc 학습한 Qwen의 공식 객관식 네 과제.ipynb")
SHA="1edc47bcab35bd6092f5adb0a3f15a1e20627f4f59e3ea2801189f7e902a899c"
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
HOST=os.uname().nodename
OUT=Path("results/qwen_mc_0.11_D")/HOST
TASKS={"piqa":1838,"arc_easy":2376,"arc_challenge":1172,"hellaswag":10042}
ROWS=("square","all_lora","plain")
STAGES=("poc32","full")
C="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D="794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"
PYTHONPATH="/data/daehan/tmp/square-eval-0.4.12/lib/python3.12/site-packages"

def read(path,row,seed,mode):
    if not path.is_file():return None
    d=json.loads(path.read_bytes())
    assert (d["evaluator_sha"],d["row"],d["seed"],d["host"],d["gpu"],d["mode"])==(SHA,row,seed,HOST,GPU,mode)
    assert d["source_notebook_sha"]==(C if row=="all_lora" else D) and len(d["checkpoint_sha256"])==64
    assert d["harness"]=="0.4.12" and 0<d["reserved_gib"]<=d["cap_gib"]
    return d

def rowpath(stage,row,seed,task):
    return OUT/stage/f"{row}_s{seed}__{task}.json"

def register(stream,ids,row,seed,mode,task,cap):
    job=f"qwen_choices_{row}_s{seed}_{mode}_{task}_{SHA[:8]}"
    if job in ids:return
    env=f"NB_MC_MODE={mode},NB_MC_ROW={row},NB_SEED={seed},NB_MC_TASK={task},NB_MEM_CAP_GB={cap:.1f},PYTHONPATH={PYTHONPATH},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1"
    assert math.isfinite(cap) and cap+2<=93
    stream.write(f"0 CMD {SHA} 0.11_Dmc {job} {cap+2:.1f} 93 {env}\n");stream.flush()
    ids.add(job);print("registered",job,cap,flush=True)

def schedule():
    levels={}; sampled={}
    for row in ROWS:
        pr=read(OUT/"probe"/(row+"_s0.json"),row,0,"probe")
        if pr:levels[row]=math.ceil((pr["reserved_gib"]*1.2+.15)*10)/10
    for task in TASKS:
        docs=[]
        for row in ROWS:
            for seed in (0,1):
                x=read(rowpath("poc32",row,seed,task),row,seed,"poc32")
                if x:
                    assert x["n"]==32 and x["task"]==task
                    docs.append((x["items_sha256"],x["installed_task_files"],x["task_version"]))
        if len(docs)==6:
            assert all(x==docs[0] for x in docs)
            sampled[task]=True
    with (SCHED/"queue.txt").open("a+") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);stream.seek(0)
        ids={v[4] for line in stream if len(v:=line.split())>=8 and v[1]=="CMD"}
        for row in ROWS:
            if row not in levels:register(stream,ids,row,0,"probe","piqa",5.5)
        for task in TASKS:
            for row in ROWS:
                if row not in levels:continue
                for seed in (0,1):
                    if not rowpath("poc32",row,seed,task).is_file():
                        register(stream,ids,row,seed,"poc32",task,levels[row])
                    if task in sampled and not rowpath("full",row,seed,task).is_file():
                        register(stream,ids,row,seed,"full",task,levels[row])

def differences(values):
    # Resample common question IDs for both fixed seeds; paired randomization tests conditional symmetry.
    pooled=np.mean(values,axis=0)
    rng=np.random.default_rng(876)
    draws=[]
    for _ in range(30):
        ix=rng.integers(0,len(pooled),size=(100,len(pooled)))
        draws.extend(pooled[ix].mean(axis=1))
    sign_rng=np.random.default_rng(876)
    center=abs(float(pooled.mean()))
    exceed=0
    for _ in range(100):
        signs=2*sign_rng.integers(0,2,size=(100,len(pooled)),dtype=np.int8)-1
        exceed+=int(np.count_nonzero(np.abs((pooled*signs).mean(axis=1))>=center-1e-12))
    return dict(delta=float(pooled.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),
                per_seed=[float(v.mean()) for v in values],paired_p_two_sided=(exceed+1)/10001)

def summary(stage):
    dest=OUT/stage/"paired.json"
    if dest.exists():return True
    if not all(rowpath(stage,row,seed,task).is_file() for task in TASKS for row in ROWS for seed in (0,1)):return False
    outputs={};primary=[]
    for task,nfull in TASKS.items():
        data={(row,seed):read(rowpath(stage,row,seed,task),row,seed,stage) for row in ROWS for seed in (0,1)}
        anchor=data["square",0]
        for (_,seed),x in data.items():
            assert x["n"]==(32 if stage=="poc32" else nfull)
            assert all(x[k]==anchor[k] for k in ("items_sha256","items","task_version","installed_task_files","revision","weight_sha","train_manifest","dev_manifest"))
            assert x["order_sha"]==data["square",seed]["order_sha"]
        comparisons={}
        for ref in ("all_lora","plain"):
            for metric in ("acc_norm","acc"):
                vals=[np.asarray([i[metric]-j[metric] for i,j in zip(data["square",s]["samples"],data[ref,s]["samples"])]) for s in (0,1)]
                d=differences(vals);comparisons[ref+"_"+metric]=d
                d["reference"]=np.mean([data[ref,s]["metrics"][metric] for s in (0,1)]).item()
                d["square"]=np.mean([data["square",s]["metrics"][metric] for s in (0,1)]).item()
                if metric=="acc_norm":primary.append(d)
        outputs[task]=dict(n=anchor["n"],items_sha256=anchor["items_sha256"],task_version=anchor["task_version"],
                          installed_task_files=anchor["installed_task_files"],comparisons=comparisons,
                          checkpoints={f"{r}_s{s}":x["checkpoint_sha256"] for (r,s),x in data.items()})
    highest=0.
    for i,d in enumerate(sorted(primary,key=lambda d:d["paired_p_two_sided"])):
        highest=max(highest,min(1.,d["paired_p_two_sided"]*(len(primary)-i)))
        d["holm_adjusted_p"]=highest
        d["confirmed_gain"]=stage=="full" and highest<.05 and d["ci95"][0]>0 and min(d["per_seed"])>0
    out=dict(stage=stage,host=HOST,gpu=GPU,evaluator_sha=SHA,source_notebooks={"all_lora":C,"plain":D,"square":D},
             task_results=outputs,macro={ref:{m:sum(x["comparisons"][ref+"_"+m]["delta"] for x in outputs.values())/len(outputs) for m in ("acc","acc_norm")} for ref in ("all_lora","plain")})
    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(out,indent=2,allow_nan=False));tmp.replace(dest)
    return True

if __name__=="__main__":
    os.chdir(ROOT)
    assert HOST=="aiclass" and hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_official_mc_011d.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            schedule();summary("poc32")
            if summary("full"):break
            time.sleep(20)
