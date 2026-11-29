"""Score the predeclared 512-question checks without mixing in the earlier questions."""
import fcntl
import os
from pathlib import Path
import time

import numpy as np
from qwen_frozen_reports import GPU,HOST,RESULTS,TOKEN,compare,read,save,sha,training

SHA="7393ca3a6aaa296150c4a02371445b75d3d6c26bfb13ca0a6ca3393c4864c4e7"
FRAMES={"hotpot":"d632e3be99c7551f1dd53020363f2f475d6bab74ab176f7cd93847f1e0158c47",
        "twowiki":"849009b3cd5f5f14500b1e668b4355863034cb6df28b8fefa9a38ee13bba8f0d"}


def report():
    folder=RESULTS/"heldout_0.12_L"
    if not folder.exists():return False
    for task,manifest in FRAMES.items():
        for ref in ("all_lora","off","plain"):
            dest=folder/f"paired_{task}_square_vs_{ref}.json"
            if dest.is_file():continue
            paths=[[folder/f"{task}_{arm}_s{seed}_{TOKEN}_{SHA[:8]}.json" for seed in (0,1)] for arm in ("square",ref)]
            if not all(p.is_file() for row in paths for p in row):continue
            scores={};sources={};frame=None;orders={}
            for arm,rows in zip(("square",ref),paths):
                scores[arm]=[];sources[arm]=[]
                for seed,path in enumerate(rows):
                    data=read(path);row="square" if arm=="off" else arm
                    base,source_hash,adapter=training(row,seed)
                    assert (data["row"],data["arm"],data["seed"],data["manifest"],data["evaluator_sha"],data["phase"])==(row,arm,seed,manifest,SHA,"eval")
                    assert (data["host"],data["gpu"],data["source_file_sha"],data["adapter_sha"],data["order_sha"])==(HOST,GPU,source_hash,adapter,base["order_sha"])
                    if seed in orders:assert data["order_sha"]==orders[seed]
                    orders[seed]=data["order_sha"]
                    items=data["items"];ids=[(x["id"],x["answer"],x["answer_bytes"]) for x in items]
                    assert len(items)==data["count"]==512 and len({x[0] for x in ids})==512
                    assert (frame is None or frame==ids) and not {x[0] for x in ids}&{x["id"] for x in base["items"]}
                    frame=ids
                    scores[arm].append({k:(np.array([x[k] for x in items]),np.ones(512)) for k in ("f1","em","bpb")})
                    sources[arm].append(dict(seed=seed,adapter_sha=adapter,file_sha=sha(path)))
            metrics=compare(scores,"square",ref)
            f1=metrics["f1"]
            save(dest,dict(task=task,reference=ref,n=512,seeds=[0,1],manifest=manifest,sources=sources,scores=metrics,
                           f1_gate=bool(min(f1["each_seed"])>0 and f1["ci95"][0]>0)))
    return all((folder/f"paired_{task}_square_vs_{ref}.json").is_file() for task in FRAMES for ref in ("all_lora","off","plain"))


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.uname().nodename==HOST
    with (Path("/data/daehan/tmp/l09")/"qwen_heldout_012l_report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not report():time.sleep(20)
