"""Compare trained cache interventions across architectures on identical graph IDs."""

from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import time

import numpy as np


ARMS = {
    "0.13_E_square_vs_standard": (("0.13_E","answer","square"),("0.13_E","answer","all_lora")),
    "0.13_H_square_vs_standard": (("0.13_H","pair","square"),("0.13_H","pair","all_lora")),
    "0.13_H_correct_vs_unrelated": (("0.13_H","pair","square"),("0.13_H","unrelated","square")),
    "0.13_G_two_vs_one": (("0.13_G","answer","two"),("0.13_G","answer","one")),
    "0.13_G_two_vs_rotated": (("0.13_G","answer","two"),("0.13_G","answer","rotated")),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete(folder, notebook_sha):
    files=[folder/f"s{seed}.json" for seed in (0,1)]
    paired=folder/"paired.json"
    if not paired.is_file() or not all(p.is_file() for p in files):
        return None
    status=json.loads(paired.read_bytes())
    hashes=[digest(p) for p in files]
    if status.get("source_hashes")!=hashes or status.get("notebook_sha")!=notebook_sha:
        return None
    seeds=[json.loads(p.read_bytes()) for p in files]
    if any(r["info"]["seed"]!=s or len(r["graphs"])!=64 for s,r in enumerate(seeds)):
        return None
    return seeds,status,hashes


def compare(left,right):
    arms,refs=left[0],right[0]
    for candidate,reference in zip(arms,refs):
        attrs=("graph","base_weight","revision","seed","tag","notebook_sha","device","dtype","host")
        if any(candidate["info"][k]!=reference["info"][k] for k in attrs):
            raise ValueError("Unmatched model or assessment identity")
    result={}
    draws=np.random.default_rng(4319).integers(0,64,(4000,64))
    for hop in (1,2):
        score={}
        for name in arms[0]["info"]["conditions"]:
            if name in ("recipient","all") or name not in refs[0]["info"]["conditions"]:
                continue
            changes=[]
            for a,b in zip(arms,refs):
                group=[]
                for g in range(64):
                    arows=[row for row in a["graphs"][g] if row["hops"]==hop]
                    brows=[row for row in b["graphs"][g] if row["hops"]==hop]
                    if len(arows)!=2 or len(brows)!=2:raise ValueError("Missing counterfactual")
                    values=[]
                    for x,y in zip(arows,brows):
                        if any(x[k]!=y[k] for k in ("graph","hops","recipient","id","own","donor")):
                            raise ValueError("Unmatched donor/recipient edge")
                        def effect(row):
                            cond=row["conditions"]
                            return cond[name]["margin"]-cond["recipient"]["margin"]
                        values.append(effect(x)-effect(y))
                    group.append(np.mean(values))
                changes.append(group)
            changes=np.array(changes)
            point=changes.mean(0);lo,hi=np.quantile(point[draws].mean(1),[.025,.975])
            per_seed=changes.mean(1)
            score[name]=dict(delta_logit=float(point.mean()),ci95=[float(lo),float(hi)],each_seed=per_seed.tolist(),
                             improves_both_seeds=bool(np.all(per_seed>0) and lo>0))
        result[hop]=score
    return result


def refresh(results_root, notebook_sha):
    folder=results_root/"cache_transfer_0.14_B"
    if not folder.is_dir():
        return
    for label,(a,b) in ARMS.items():
        arms=[complete(folder.joinpath(*arm),notebook_sha) for arm in (a,b)]
        if any(x is None for x in arms):
            continue
        first,second=arms
        path=folder/("contrast_"+label+".json")
        if path.is_file():
            prior=json.loads(path.read_bytes())
            if prior.get("notebook_sha")==notebook_sha and prior.get("source_hashes")==[first[2],second[2]]:
                continue
        payload={"notebook_sha":notebook_sha,"candidate":a,"reference":b,"source_hashes":[first[2],second[2]],"seeds":[0,1],"graphs":64,
                 "native_fidelity":{h:all(p[1]["scores"][str(h)]["comparable_to_native"] for p in arms) for h in (1,2)},
                 "scores":compare(first,second)}
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False)
        if not path.is_file() or path.read_text()!=raw:
            temp=path.with_name(path.name+".tmp")
            temp.write_text(raw);temp.replace(path)


if __name__=="__main__":
    notebook=next(Path("code/0.14").glob("0.14_B *.ipynb"))
    args=argparse.ArgumentParser()
    args.add_argument("--watch",action="store_true")
    watch=args.parse_args().watch
    target=Path("results/cache_transfer_0.14_B")
    target.mkdir(parents=True,exist_ok=True)
    with (target/"comparisons.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        while True:
            refresh(Path("results"),digest(notebook))
            if not watch or all((target/("contrast_"+key+".json")).is_file() for key in ARMS):
                break
            time.sleep(60)
