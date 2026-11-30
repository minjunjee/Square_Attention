"""Make matched comparisons for each partial-layer SFT as its two seeds finish."""
import fcntl
import os
import time
from pathlib import Path

from qwen_frozen_reports import C, D, E, GPU, HOST, RESULTS, TOKEN, compare, read, save, score_arrays, sha

MSHA = "691e8132df3a3e4425b98b4b018ec1861c79febc7ee7234950fcdc98cff93490"
ASHA = "45545e88cf7be0de835101c1335967673f0f6ad4b54f8a2891370ef1b13d16fa"
BSHA = "e243a1d1e71fe96337a44869759d3e5fe258ff02012b675aafcac720fc660c71"
CSHA = "d997fc87f42959ceb0135edc5e0bc3254b05a197e888723d7a233e0b30a3e432"
SHAS = {"0.12_M": MSHA, "0.13_A": ASHA, "0.13_B": BSHA, "0.13_C": CSHA, "0.11_C": C, "0.11_D": D}
TRAIN = "7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416"
DEV = "24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552"

# The re-trained single-read control, standard LoRA, and same-cost controls each answer a different question.
STANDARD = ("0.11_C", "", "all_lora")
ONE = ("0.11_D", "", "plain")
TWO = ("0.11_D", "", "square")


def pairs(ver):
    def arm(row, kind=""):
        return (ver, kind, row)
    if ver == "0.12_M":
        square, plain, std = arm("square"), arm("plain"), arm("all_lora")
        return [(square,r) for r in (std,plain,STANDARD,TWO)] + [(std,STANDARD),(plain,ONE)]
    if ver == "0.13_A":
        return [(arm("matched"), r) for r in (arm("rolled"),STANDARD,ONE,TWO)]
    if ver == "0.13_B":
        square, plain, std = (arm(row,"true") for row in ("square","plain","all_lora"))
        return [(square,r) for r in (std,plain,arm("square","shuffled"),STANDARD,TWO)] + [
            (plain,arm("plain","shuffled")),(std,STANDARD)]
    return [(arm("shift_two"),r) for r in (arm("sham_two"),arm("shift_one"),STANDARD,TWO)] + [
        (arm("shift_one"),arm("sham_one")),(arm("shift_one"),ONE)]


def observe(arm, seed, task):
    ver,kind,row = arm
    src = SHAS[ver]
    stem = f"{row}_s{seed}_{TOKEN}_{src[:8]}"
    train_path = RESULTS/("sft_"+ver)/kind/(stem+".json")
    if not train_path.is_file():
        return None
    rec = read(train_path)
    assert (rec["host"],rec["gpu"],rec["notebook_sha"],rec["row"],rec["seed"],rec["steps"],rec["mode"]) == (HOST,GPU,src,row,seed,64,"train")
    assert (rec["train_manifest"],rec["dev_manifest"]) == (TRAIN,DEV)
    if kind:
        assert rec["bridge_kind"] == kind and rec["identity"][-3:] == [kind,row,seed]
    ident = (rec["revision"],rec["weight_sha"],rec["train_manifest"],rec["dev_manifest"])
    order = (rec["order_sha"],rec["total_train_tokens"],rec["train_answer_tokens"])
    if task == "hotpot":
        run,raw_path,manifest = rec,train_path,DEV
    else:
        old = ver in ("0.11_C","0.11_D")
        ev = E if old else src
        folder = RESULTS/("general_0.12_E" if old else "general_"+ver)/kind
        raw_path = folder/f"{task}_{row}_s{seed}_{TOKEN}_{ev[:8]}.json"
        if not raw_path.is_file():
            return None
        run = read(raw_path)
        assert (run["host"],run["gpu"],run["source_sha"],run["source_file_sha"],run["evaluator_sha"],run["row"],run["seed"],run["phase"],run["task"]) == (HOST,GPU,src,sha(train_path),ev,row,seed,"eval",task)
        assert (run["revision"],run["weight_sha"],run["tokenizer_revision"]) == (ident[0],ident[1],ident[0])
        if kind:
            assert run["bridge_kind"] == kind
        manifest = (run["manifest"],run["dataset_sha"])
    frame,values = score_arrays(run,task)
    return (ident,order,manifest,frame),values,dict(train_sha=sha(train_path),eval_sha=sha(raw_path),arm=arm,seed=seed)


def label(arm):
    return "_".join(x for x in arm if x)


def refresh(ver,task):
    folder = RESULTS/("contrasts_"+ver)
    folder.mkdir(exist_ok=True)
    completed = True
    for left,right in pairs(ver):
        dest=folder/f"{task}_{label(left)}_vs_{label(right)}.json"
        if dest.exists():
            continue
        arms={"candidate":[],"reference":[]}
        proof=[]
        for seed in (0,1):
            a,b=observe(left,seed,task),observe(right,seed,task)
            if a is None or b is None:
                completed=False
                break
            assert a[0]==b[0]
            if seed:
                assert ident==a[0][0] and manifest==a[0][2] and frame==a[0][3]
            ident,_,manifest,frame=a[0]
            arms["candidate"].append(a[1])
            arms["reference"].append(b[1])
            proof.append([a[2],b[2]])
        if len(proof)==2:
            metrics=compare(arms,"candidate","reference")
            metric=metrics["ppl" if task=="wikitext" else "f1"]
            gate=(max(metric["each_seed"])<0 and metric["ci95"][1]<0) if task=="wikitext" else (min(metric["each_seed"])>0 and metric["ci95"][0]>0)
            save(dest,dict(task=task,left=left,right=right,sources=proof,manifest=manifest,metrics=metrics,gate=bool(gate),unit="fixed-seed paired 95% interval"))
    return completed


if __name__=="__main__":
    assert os.uname().nodename==HOST and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    with (Path("/data/daehan/tmp/l09")/"sft_matching_contrasts.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all([refresh(v,t) for v in ("0.12_M","0.13_A","0.13_B","0.13_C") for t in ("hotpot","twowiki","wikitext")]):
            time.sleep(30)
