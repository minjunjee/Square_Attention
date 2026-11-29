"""Graph-paired recall with fixed training seeds and exact prompt/target correspondence."""
import fcntl
import os
import time
from pathlib import Path
import numpy as np
from qwen_frozen_reports import J, HOST, GPU, TOKEN, RESULTS, compare, read, save, sha
from qwen_capacity_transfer_queue import EVAL, PARENTS

SIG="9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc"
STANDARD=("0.12_J","all_lora");ONE=("0.12_J","plain");TWO=("0.12_J","square")


def observe(arm,seed):
    parent,row=arm
    old=parent=="0.12_J";digest=J if old else EVAL
    folder=RESULTS/(f"public_recall_{parent}" if old else "public_recall_0.13_D")
    if not old:folder=folder/parent
    p=folder/f"{row}_s{seed}_{TOKEN}_{digest[:8]}.json"
    if not p.is_file():return None
    d=read(p)
    assert (d["phase"],d["host"],d["gpu"],d["seed"],d["row"],d["evaluator_sha"],d["manifest"],len(d["items"]))==("eval",HOST,GPU,seed,row,digest,SIG,512)
    if not old:assert (d["parent"],d["source_sha"])==(parent,PARENTS[parent][0])
    return d,sha(p)


def groups(items,size,hops):
    data=sorted([x for x in items if (x["size"],x["hops"])==(size,hops)],key=lambda x:(x["graph"],x["variant"]))
    assert [(x["graph"],x["variant"]) for x in data]==[(g,v) for g in range(64) for v in (0,1)]
    pairs=list(zip(data[::2],data[1::2]))
    arr={k:(np.array([sum(x[k] for x in pair) for pair in pairs]),np.full(64,2))
         for k in ("closed_correct","open_correct","rank","nll")}
    arr["both_correct"]=(np.array([all(x["closed_correct"] for x in pair) for pair in pairs]),np.ones(64))
    return arr


def refresh():
    folder=RESULTS/"public_recall_0.13_D"
    if not folder.is_dir():return False
    pairs=[]
    for parent,main,ctrl in (("0.12_K","content",("constant",)),("0.13_C","shift_two",("sham_two","shift_one"))):
        left=(parent,main)
        pairs.extend((left,(parent,row)) for row in ctrl)
        pairs.extend((left,r) for r in (STANDARD,ONE,TWO))
    complete=True
    for left,right in pairs:
        dest=folder/("paired_"+"_".join(left)+"_vs_"+"_".join(right)+".json")
        if dest.is_file():continue
        raw={};proof={}
        for idx,arm in enumerate((left,right)):
            for s in (0,1):
                item=observe(arm,s)
                if item is not None:raw[idx,s],proof[f"{idx}/{s}"]=item
        if len(raw)<4:
            complete=False;continue
        frame=None
        for row in raw.values():
            obj=(row["bank"],[(x["id"],x["target"]) for x in row["items"]])
            assert frame is None or obj==frame
            frame=obj
        scores={}
        for n in (16,64):
            for h in (1,2):
                scores[f"size{n}_hop{h}"]=compare({i:[groups(raw[i,s]["items"],n,h) for s in (0,1)] for i in (0,1)},0,1)
        main=scores["size64_hop2"]["closed_correct"]
        save(dest,dict(evaluator_sha=EVAL,manifest=SIG,left=left,right=right,original_files=proof,scores=scores,
                       gate=bool(min(main["each_seed"])>0 and main["ci95"][0]>0)))
    return complete


if __name__=="__main__":
    assert os.uname().nodename==HOST and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    with (Path("/data/daehan/tmp/l09")/"transfer_recall_paired.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not refresh():time.sleep(20)
