"""Pair measured frozen-checkpoint interventions and recall trials on identical examples."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT=Path.cwd()
C="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D="794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"
E="4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca"
H="4642ce7a3c165e1fa94a9f32473deedde7f996197c8c0731d424d68ec03d274f"
J="68f13cad2d6574e8391bad6ccd0e3444a99a36d69342109044f2b92c3f17e64f"
HOST="aiclass"
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]
RESULTS=ROOT/"results"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path, d):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+"\n")
    tmp.replace(path)


def training(row,seed):
    source=C if row in ("all_lora","zero_shot") else D
    tag="0.11_C" if source==C else "0.11_D"
    stem=f"{row}_s{seed}_{TOKEN}_{source[:8]}"
    track=RESULTS/f"sft_{tag}"/(stem+".json")
    r=read(track)
    assert r["mode"]=="train" and (row=="zero_shot" or r["steps"]==64)
    assert (r["host"],r["gpu"],r["notebook_sha"],r["row"],r["seed"])==(HOST,GPU,source,row,seed)
    ck=ROOT/"ckpt/0.11"/(tag+"_sft")/(stem+".pt")
    return r,sha(track),sha(ck) if row!="zero_shot" else None


def score_arrays(r,task):
    if task!="wikitext":
        items=r["items"]
        assert len(items)==128 and len({v["id"] for v in items})==128
        frame=[(v["id"],v["answer"],v["answer_bytes"]) for v in items]
        return frame,{m:(np.array([v[m] for v in items]),np.ones(len(items))) for m in ("f1","em","bpb")}
    blocks=r["blocks"];count=[b["count"] for b in blocks];ix=np.arange(0,len(blocks),16)
    frame=[(b["first"],b["end"]) for b in blocks]
    assert frame[0][0]==1 and frame[-1][1]==261410 and sum(count)==261409
    assert all(y-x==n for (x,y),n in zip(frame,count)) and all(a[1]==b[0] for a,b in zip(frame,frame[1:]))
    den=np.add.reduceat(count,ix)
    return frame,{name:(np.add.reduceat([v[key] for v in blocks],ix),den)
                  for name,key in (("ppl","nll"),("token_accuracy","correct"))}


def compare(arms,left,right):
    """Keep both training seeds fixed and resample the same example group in every arm."""
    scores={}
    for m in arms[left][0]:
        groups=len(arms[left][0][m][0]);indices=np.random.default_rng(4108).integers(0,groups,(4000,groups))
        def raw(rows):
            draws=[]
            for entry in rows:
                num,den=entry[m];assert len(num)==len(den)==groups
                draws.append(np.r_[num.sum()/den.sum(),num[indices].sum(1)/den[indices].sum(1)])
            return np.stack(draws)
        a,b=raw(arms[left]),raw(arms[right])
        x,y=a.mean(0),b.mean(0)
        if m=="ppl":x,y=np.exp(x),np.exp(y)
        dif=x-y
        scores[m]=dict(left=float(x[0]),right=float(y[0]),delta=float(dif[0]),
            relative_pct=float(100*(x[0]/y[0]-1)) if y[0] else None,
            ci95=np.quantile(dif[1:],[.025,.975]).tolist(),
            each_seed=(np.exp(a[:,0])-np.exp(b[:,0]) if m=="ppl" else a[:,0]-b[:,0]).tolist())
    return scores


def frozen():
    folder=RESULTS/"frozen_sites_0.12_H"
    if not folder.is_dir():return False
    for task in ("wikitext","twowiki","hotpot"):
        for mask in ("neither","only8","only20"):
            dest=folder/f"paired_{task}_both_vs_{mask}.json"
            if dest.exists():continue
            raw=[folder/f"{task}_{mask}_s{s}_{TOKEN}_{H[:8]}.json" for s in (0,1)]
            if not all(f.exists() for f in raw):continue
            arms={"both":[],"mask":[]};sources=[];frame=None
            for seed,f in enumerate(raw):
                r=read(f);base,source_hash,adapter=training("square",seed)
                assert (r["evaluator_sha"],r["task"],r["mask"],r["seed"],r["gpu"],r["host"],r["phase"])==(H,task,mask,seed,GPU,HOST,"eval")
                assert (r["source_sha"],r["source_file_sha"],r["adapter_sha"],r["weight_sha"])==(D,source_hash,adapter,base["weight_sha"])
                if task=="hotpot":
                    original=base;assert base["dev_manifest"]==r["manifest"]
                else:
                    file=RESULTS/"general_0.12_E"/f"{task}_square_s{seed}_{TOKEN}_{E[:8]}.json"
                    if not file.is_file():break
                    original=read(file)
                    assert original["evaluator_sha"]==E and original["phase"]=="eval"
                    for key in ("seed","gpu","host","manifest","weight_sha","source_sha","source_file_sha"):
                        assert original[key]==r[key]
                f1,s1=score_arrays(original,task);f2,s2=score_arrays(r,task)
                assert f1==f2 and (frame is None or frame==f1);frame=f1
                arms["both"].append(s1);arms["mask"].append(s2)
                sources.append(dict(seed=seed,source_file_sha=source_hash,adapter_sha=adapter,mask_sha=sha(f),manifest=r["manifest"]))
            if len(arms["both"])==2:
                save(dest,dict(task=task,left="both",right=mask,evaluator_sha=H,seeds=[0,1],sources=sources,
                               scores=compare(arms,"both","mask")))
    return all((folder/f"paired_{t}_both_vs_{m}.json").exists() for t in ("wikitext","twowiki","hotpot") for m in ("neither","only8","only20"))


def recall():
    folder=RESULTS/"public_recall_0.12_J"
    dest=folder/"paired.json"
    if dest.is_file():return True
    rows=("all_lora","plain","square")
    files={(s,r):folder/f"{r}_s{s}_{TOKEN}_{J[:8]}.json" for s in (0,1) for r in rows}
    if not all(p.is_file() for p in files.values()):return False
    groups={};sources={};frame=None
    for (seed,row),path in files.items():
        run=read(path);base,source_hash,adapter=training(row,seed)
        assert (run["evaluator_sha"],run["host"],run["gpu"],run["row"],run["seed"],run["phase"])==(J,HOST,GPU,row,seed,"eval")
        assert (run["source_file_sha"],run["adapter_sha"],run["weight_sha"])==(source_hash,adapter,base["weight_sha"])
        items=run["items"];assert len(items)==run["count"]==512
        checksum=(run["manifest"],run["bank"],[(v["id"],v["target"]) for v in items])
        assert frame is None or frame==checksum;frame=checksum
        sources[f"{row}_s{seed}"]=dict(sha=sha(path),adapter_sha=adapter,order=base["order_sha"])
        for size in (16,64):
            for hops in (1,2):
                part=sorted((v for v in items if v["size"]==size and v["hops"]==hops),key=lambda x:(x["graph"],x["variant"]))
                assert [(v["graph"],v["variant"]) for v in part]==[(g,a) for g in range(64) for a in (0,1)]
                pairs=[part[i:i+2] for i in range(0,len(part),2)]
                assert all(a["target"]!=b["target"] for a,b in pairs)
                d={m:(np.array([sum(v[m] for v in pair) for pair in pairs]),np.full(64,2))
                   for m in ("closed_correct","open_correct","nll","rank")}
                d["both_correct"]=(np.array([all(x["closed_correct"] for x in pair) for pair in pairs]),np.ones(64))
                groups.setdefault(f"size{size}_hop{hops}",{}).setdefault(row,[]).append(d)
    for seed in (0,1):assert len({sources[f"{r}_s{seed}"]["order"] for r in rows})==1
    scores={k:{r:compare(arms,"square",r) for r in ("all_lora","plain")} for k,arms in groups.items()}
    save(dest,dict(evaluator_sha=J,manifest=frame[0],seeds=[0,1],sources=sources,scores=scores))
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("study",choices=("frozen","recall"));parser.add_argument("--watch",action="store_true")
    args=parser.parse_args();fn={"frozen":frozen,"recall":recall}[args.study]
    assert os.uname().nodename==HOST and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    with (Path("/data/daehan/tmp/l09")/f"{args.study}_paired_results.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fn() and args.watch:time.sleep(20)
