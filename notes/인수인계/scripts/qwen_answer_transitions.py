"""Decompose paired QA F1 differences by whether the first generated line contains the full gold answer."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import statistics
import string

ROOT=Path("results")
C="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D="794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"
E="4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca"

def words(s):
    clean="".join(ch for ch in s.lower() if ch not in string.punctuation)
    return [w for w in clean.split() if w not in {"a","an","the"}]

def contains(guess,gold):
    a,b=words(guess),words(gold)
    return bool(b) and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1))

def validate(item):
    a,b=words(item["prediction"]),words(item["answer"]);count=sum((Counter(a)&Counter(b)).values())
    exact=a==b
    f1=(2*count/(len(a)+len(b))) if a and b else 0.
    if not exact and (" ".join(a) in {"yes","no","noanswer"} or " ".join(b) in {"yes","no","noanswer"}):f1=0.
    assert abs(f1-item["f1"])<1e-7 and abs(float(exact)-item["em"])<1e-7
    lines=item["raw_generation"].strip().splitlines()
    assert item["prediction"]==(lines[0].strip() if lines else "")

def load(task,arm,row,sd):
    family,digest=("0.11_C",C) if arm=="C" else ("0.11_D",D)
    if task=="twowiki":
        path=ROOT/"general_0.12_E"/f"twowiki_{row}_s{sd}_e00f3ace_{E[:8]}.json"
    else:
        path=ROOT/("sft_"+family)/f"{row}_s{sd}_e00f3ace_{digest[:8]}.json"
    r=json.loads(path.read_bytes())
    assert (r["host"],r["row"],r["seed"])==("aiclass",row,sd)
    if task=="twowiki":
        assert r["source_sha"]==digest and r["evaluator_sha"]==E and r["phase"]=="eval"
    else:
        assert r["notebook_sha"]==digest and r["mode"]=="train" and r["steps"]==64
    for item in r["items"]:validate(item)
    r["artifact_sha"]=hashlib.sha256(path.read_bytes()).hexdigest()
    return r

def compare(task,base,cand):
    counts=Counter();changes=Counter();score={"reference":Counter(),"candidate":Counter()}
    checksums=[];n=0
    for sd in (0,1):
        a,b=load(task,*base,sd),load(task,*cand,sd)
        assert a["gpu"]==b["gpu"] and a["weight_sha"]==b["weight_sha"] and a["revision"]==b["revision"]
        if task=="twowiki":assert a["manifest"]==b["manifest"]
        else:assert all(a[k]==b[k] for k in ("order_sha","train_manifest","dev_manifest"))
        checksums.append([a["artifact_sha"],b["artifact_sha"]])
        assert len(a["items"])==len(b["items"])==128
        for u,v in zip(a["items"],b["items"]):
            assert (u["id"],u["answer"])==(v["id"],v["answer"])
            for role,item in (("reference",u),("candidate",v)):
                s=score[role];s["em"]+=item["em"];s["f1"]+=item["f1"];s["bpb"]+=item["bpb"]
                s["gold_in_first_line"]+=contains(item["prediction"],item["answer"])
                s["gold_anywhere_24tokens"]+=contains(item["raw_generation"],item["answer"])
                s["first_line_words"]+=len(words(item["prediction"]))
            presence=(contains(u["prediction"],u["answer"]),contains(v["prediction"],v["answer"]))
            category={(False,True):"new_gold",(True,False):"lost_gold",(True,True):"kept_gold",(False,False):"neither_gold"}[presence]
            counts[category]+=1;changes[category]+=v["f1"]-u["f1"];n+=1
    result={role:{k:v/n for k,v in metrics.items()} for role,metrics in score.items()}
    assert abs(sum(changes.values())/n-result["candidate"]["f1"]+result["reference"]["f1"])<1e-7
    return dict(task=task,reference=base,candidate=cand,question_count=n//2,seeds=[0,1],sources=checksums,
                scores=result,transitions={k:{"pairs":counts[k],"f1_pp":100*changes[k]/n} for k in ("new_gold","lost_gold","kept_gold","neither_gold")})

if __name__=="__main__":
    assert os.uname().nodename=="aiclass"
    results=[compare("hotpot",("C","plain"),("C","square"))]
    for task in ("hotpot","twowiki"):
        for ref in (("C","all_lora"),("D","plain")):results.append(compare(task,ref,("D","square")))
    print(json.dumps(results,ensure_ascii=False,indent=2))
