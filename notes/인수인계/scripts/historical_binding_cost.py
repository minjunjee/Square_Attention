"""Recompute the first tied-layer result at matched steps, wall-clock caps and inference depth."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RAW=ROOT/"results/res_server.jsonl"
OUT=ROOT/"notes/인수인계/agent_reports/0.0_B_동일시간_읽기.json"


def accuracy(row):
    return mean(row[str(i)] for i in range(2,9))


def milestones(run):
    # Use the actual next training log as an upper bound for an evaluation step between two log entries.
    times={int(step):elapsed for step,_,_,elapsed in run["log"]}
    times[run["steps"]]=max(run["train_seconds"],times.get(run["steps"],0))
    out=[]
    for step,_,deep,_ in run["curve"]:
        before=max((v for s,v in times.items() if s<=step),default=0.)
        after=min(v for s,v in times.items() if s>=step)
        out.append(dict(step=step,seconds_low=before,seconds_high=after,accuracy=accuracy(deep)))
    return out


def paired_stats(a,b):
    a=np.array(a);b=np.array(b);ix=np.random.default_rng(1130).integers(0,len(a),(5000,len(a)))
    delta=a-b
    return dict(candidate=float(a.mean()),reference=float(b.mean()),relative_pct=float(100*(a.mean()/b.mean()-1)),
                delta_pp=float(100*delta.mean()),seed_delta_pp=(100*delta).tolist(),
                seed_bootstrap_ci_pp=(100*np.quantile(delta[ix].mean(1),[.025,.975])).tolist())


def main():
    candidates=[x for line in RAW.open() if (x:=json.loads(line)).get("tag")=="e1fix" and x["lr"]==.001]
    by={(x["read"],x["seed"]):x for x in candidates}
    assert len(by)==len(candidates)==20
    assert all(x["params"]==53541 and x["bs"]==64 and x["steps"]==30000 for x in candidates)
    fixed=range(5)
    modes=("once","square","iter")
    caps={}
    for sec in (300,600,900):
        picked={}
        for mode in modes:
            picked[mode]=[max((v for v in milestones(by[mode,sd]) if v["seconds_high"]<=sec),
                              key=lambda v:v["step"]) for sd in fixed]
        caps[sec]=dict(picked=picked,comparisons={m:paired_stats([v["accuracy"] for v in picked["square"]],
                                      [v["accuracy"] for v in picked[m]]) for m in ("once","iter")})
    cap_final={}
    for mode in ("square","iter"):
        rows=[]
        for sd in fixed:
            reference=by["once",sd]
            limit=reference["train_seconds"]
            record=max((v for v in milestones(by[mode,sd]) if v["seconds_high"]<=limit),key=lambda v:v["step"])
            rows.append(dict(seed=sd,limit=limit,reference_acc=accuracy(reference["acc_deep"]),**record))
        cap_final[mode]=dict(rows=rows,contrast=paired_stats([v["accuracy"] for v in rows],[v["reference_acc"] for v in rows]))
    depth={r:[accuracy(by["square",sd]["acc_deep_by_squarings"][str(r)]) for sd in range(10)] for r in range(7)}
    summaries={m:dict(all_seed_accuracy=mean(accuracy(x["acc_deep"]) for x in candidates if x["read"]==m),
                      shared_seeds_seconds=[by[m,sd]["train_seconds"] for sd in fixed],
                      shared_seeds_median_seconds=median(by[m,sd]["train_seconds"] for sd in fixed)) for m in modes}
    info=dict(raw_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),filter=dict(tag="e1fix",lr=.001),
              summaries=summaries,within_training_seed_fixed_step={m:paired_stats([accuracy(by["square",sd]["acc_deep"]) for sd in fixed],
                [accuracy(by[m,sd]["acc_deep"]) for sd in fixed]) for m in ("once","iter")},
              results_by_seconds=caps,as_long_as_one_read=cap_final,inference_dose_accuracy=depth,
              frozen_64_vs_1=paired_stats(depth[6],depth[0]),cost_comment="Historical run elapsed time. Evaluation is restricted to logged checkpoints and same wall-clock cap. Training profiles include shared-system conditions. No equal-FLOP claim.")
    OUT.write_text(json.dumps(info,indent=1,ensure_ascii=False,allow_nan=False)+"\n")
    for k,v in caps.items():print(k,{m:(round(v["comparisons"][m]["candidate"],5),round(v["comparisons"][m]["reference"],5),round(v["comparisons"][m]["relative_pct"],2)) for m in ("once","iter")})
    print('same end',cap_final['square']['contrast'],'same weights',info['frozen_64_vs_1'])


if __name__=="__main__":
    main()
