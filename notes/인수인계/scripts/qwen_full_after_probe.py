"""Register measured 0.11_I runs and recalculate same-host, matched-question comparisons."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path.cwd()
SCHED = Path("/data/daehan/tmp/l09")
TAG = "0.11_I"
SHA = "39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e"
REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
WEIGHT = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
PARENT_SHA = "feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
PARENT_WEIGHT = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
OWN_DATA = ["231b5f996d0ade4cc46ef1d47f1f8bfb73756fbda6d6bba2687fb21ce26a47db","1dcec89b23ab188765313adaa52f190450465834ed3c8548156477db0d46350e"]
PARENT_DATA = ["7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416","24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552"]
OUT = ROOT/"results"/("sft_"+TAG)
ROWS = ("zero_shot","all_lora")
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def load_records(tag, sha, weight, data):
    folder = ROOT/"results"/("sft_"+tag)
    records = {}
    for path in folder.glob("*_s[01]_*.json"):
        obj = json.loads(path.read_text())
        row,seed = obj.get("row"),obj.get("seed")
        if row not in ROWS or obj.get("mode") != "train" or obj.get("tag") != tag:
            continue
        if (obj["notebook_sha"],obj["weight_sha"],obj["host"],obj["gpu"]) != (sha,weight,os.uname().nodename,DEVICE):
            continue
        if [obj["train_manifest"],obj["dev_manifest"]]!=data or len(obj["items"])!=128:continue
        if row=="all_lora" and obj["steps"]!=64:continue
        if (row,seed) in records:raise ValueError(f"Duplicate result for {tag} {row} {seed}")
        records[row,seed]=obj
    return records


def submit(own):
    with (SCHED/"queue.txt").open("a+") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.seek(0)
        existing={w[4] for line in stream if len(w:=line.split())>=8 and w[1]=="CMD"}
        for row in ROWS:
            probe=None
            for path in OUT.glob("probe_"+row+"_*.json"):
                obj=json.loads(path.read_text())
                if obj.get("identity")==[SHA,REV,os.uname().nodename,DEVICE,*OWN_DATA,row,0] and obj.get("mode")=="probe" and obj.get("weight_sha")==WEIGHT:
                    assert 0<obj["reserved_gib"]<=obj["cap_gib"]
                    if row=="all_lora":assert obj["steps"]==2
                    probe=obj
            mode="train" if probe else "probe"
            cap=math.ceil(11*probe["reserved_gib"])/10 if probe else 6.
            for seed in ((0,1) if mode=="train" and row=="all_lora" else (0,)):
                job=f"qwen_full_{row}_{mode}_s{seed}_{SHA[:8]}"
                if job in existing or (row,seed) in own:continue
                assert cap+2<=93
                env=f"NB_MODE={mode},NB_ROW={row},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data"
                stream.write(f"0 CMD {SHA} {TAG} {job} {cap+2:.1f} 93 {env}\n")
                stream.flush()
                print("queued",job,"allocator",cap,"GiB",flush=True)


def paired(name, pairs):
    if not pairs:return None
    deltas = {k:[] for k in ("em","f1")}
    baseline={k:[] for k in deltas};candidate={k:[] for k in deltas}
    reference_ids=None
    for seed,(a,b) in pairs:
        av,bv=a["items"],b["items"]
        ids=[(r["id"],r["answer"],r["answer_bytes"]) for r in av]
        assert len(set(x[0] for x in ids))==128 and ids==[(r["id"],r["answer"],r["answer_bytes"]) for r in bv]
        assert all(r["answer_bytes"]==len((" "+r["answer"]).encode()) for r in av+bv)
        assert a["host"]==b["host"] and a["gpu"]==b["gpu"]
        if a["row"]!="zero_shot" and b["row"]!="zero_shot":assert a["order_sha"]==b["order_sha"] and a["seed"]==b["seed"]==seed
        if reference_ids is not None:assert reference_ids==ids
        reference_ids=ids
        for k in deltas:
            left=np.asarray([x[k] for x in av]);right=np.asarray([x[k] for x in bv])
            baseline[k].append(left);candidate[k].append(right);deltas[k].append(right-left)
    draws=np.random.default_rng(876).integers(0,128,(3000,128))
    answer_digest=hashlib.sha256(json.dumps(reference_ids,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    result={"comparison":name,"seeds":[s for s,_ in pairs],"question_answer_sha":answer_digest,"n":128,"metrics":{}}
    for k in deltas:
        diff=np.mean(deltas[k],axis=0)
        a=float(np.mean(baseline[k]));b=float(np.mean(candidate[k]))
        result["metrics"][k]={"reference":a,"candidate":b,"change_pp":100*(b-a),"relative_pct":100*(b/a-1) if a>0 else None,
            "per_seed_change_pp":[100*float(np.mean(x)) for x in deltas[k]],"ci95_pp":(100*np.quantile(diff[draws].mean(1),[.025,.975])).tolist()}
    return result


def refresh():
    own=load_records(TAG,SHA,WEIGHT,OWN_DATA);other=load_records("0.11_C",PARENT_SHA,PARENT_WEIGHT,PARENT_DATA);submit(own)
    comparisons={}
    def add(key,pairs):
        result=paired(key,pairs)
        if result:comparisons[key]=result
    for tag,runs in ((TAG,own),("0.11_C",other)):
        add(tag+" zero_shot → all_lora",[(s,(runs["zero_shot",0],runs["all_lora",s])) for s in (0,1) if ("zero_shot",0) in runs and ("all_lora",s) in runs])
    for row in ROWS:
        add("0.11_C → 0.11_I "+row,[(s,(other[row,s],own[row,s])) for s in ((0,) if row=="zero_shot" else (0,1)) if (row,s) in own and (row,s) in other])
    primary=comparisons.get(TAG+" zero_shot → all_lora")
    verdict="미측정" if not primary else "두 번째 시드 대기"
    if primary and len(primary["seeds"])==2:
        f1=primary["metrics"]["f1"];verdict="원본 대비 생성 F1 이득 확인" if min(f1["per_seed_change_pp"])>0 and f1["ci95_pp"][0]>0 else "원본 대비 생성 F1 이득 기준 미달"
    obj={"tag":TAG,"sha":SHA,"host":os.uname().nodename,"gpu":DEVICE,"rows":len(own),"comparisons":comparisons,"verdict":verdict}
    out=OUT/"paired.json";text=json.dumps(obj,ensure_ascii=False,indent=1)+"\n"
    if not out.exists() or out.read_text()!=text:
        tmp=out.with_suffix(".tmp");tmp.write_text(text);tmp.replace(out)
    return len(own)==3 and len(other)==3


if __name__=="__main__":
    path=next((ROOT/"code"/"0.11").glob(TAG+" *.ipynb"))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    OUT.mkdir(exist_ok=True,parents=True)
    with (SCHED/"full_attention_011I_after_probe.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not refresh():time.sleep(20)
