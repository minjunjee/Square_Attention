"""Read the two-seed comparisons of the residual-query candidate and its matched controls."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path


def residual_scores(mirror, c_sha, d_sha):
    def notebook(tag):
        paths = list(Path("code", tag.split("_")[0]).glob(tag + " *.ipynb"))
        return hashlib.sha256(paths[0].read_bytes()).hexdigest() if len(paths) == 1 else ""

    a_sha, e_sha = notebook("0.13_A"), notebook("0.12_E")
    if not a_sha or not e_sha:
        return {}
    result = mirror / "results"
    host = "aiclass"
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    token = hashlib.sha256((host + "/" + gpu).encode()).hexdigest()[:8]
    studies = {"0.13_A": a_sha, "0.11_D": d_sha, "0.11_C": c_sha}

    @lru_cache(maxsize=None)
    def artifact(path):
        if not path.is_file():
            return {}, ""
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    def frame(arm, seed, task, proof):
        tag, _, row = arm
        sha = studies[tag]
        train = result / ("sft_" + tag) / f"{row}_s{seed}_{token}_{sha[:8]}.json"
        rec, digest = artifact(train)
        if (proof.get("arm"),proof.get("seed"),proof.get("train_sha")) != (arm,seed,digest):
            return None
        if (rec.get("host"),rec.get("gpu"),rec.get("seed"),rec.get("row"),rec.get("notebook_sha"),
            rec.get("mode"),rec.get("steps")) != (host,gpu,seed,row,sha,"train",64):
            return None
        train_key = tuple(rec.get(k) for k in ("revision","weight_sha","train_manifest","dev_manifest","order_sha","total_train_tokens"))
        if not all(train_key):
            return None
        if task == "hotpot":
            return (train_key,rec["dev_manifest"],len(rec["items"])) if digest == proof.get("eval_sha") else None
        ev_tag, ev_sha = ("0.12_E",e_sha) if tag != "0.13_A" else (tag,sha)
        path = result / ("general_" + ev_tag) / f"{task}_{row}_s{seed}_{token}_{ev_sha[:8]}.json"
        run, ev_digest = artifact(path)
        if ev_digest != proof.get("eval_sha") or (run.get("source_file_sha"),run.get("source_sha"),run.get("evaluator_sha"),
            run.get("host"),run.get("gpu"),run.get("row"),run.get("seed"),run.get("phase"),run.get("task")) != (digest,sha,ev_sha,host,gpu,row,seed,"eval",task):
            return None
        return train_key,[run["manifest"],run["dataset_sha"]],run.get("tokens") if task=="wikitext" else len(run["items"])

    left = ["0.13_A","","matched"]
    scores = {}
    for task,dataset in (("hotpot","HotpotQA"),("twowiki","2Wiki"),("wikitext","WikiText-2")):
        for right,reference in ((["0.11_C","","all_lora"],"표준 LoRA"),(["0.13_A","","rolled"],"같은 비용 좌표 회전")):
            pair = result / "contrasts_0.13_A" / f"{task}_0.13_A_matched_vs_{right[0]}_{right[2]}.json"
            rec,_ = artifact(pair)
            if (rec.get("left"),rec.get("right"),rec.get("task")) != (left,right,task) or len(rec.get("sources",[]))!=2:
                continue
            size = 0
            for seed,proof in enumerate(rec["sources"]):
                if not isinstance(proof,list) or len(proof)!=2:
                    break
                first,second = (frame(arm,seed,task,source) for arm,source in zip((left,right),proof))
                if first is None or first != second or first[1]!=rec.get("manifest") or (size and first[2]!=size):
                    break
                size = first[2]
            else:
                for metric,title in (("ppl","PPL"),("token_accuracy","다음 토큰 정답률")) if task=="wikitext" else (("f1","F1"),("em","EM"),("bpb","정답 bpb")):
                    data = rec["metrics"][metric]
                    value,base = data["left"],data["right"]
                    if not (base>0 and math.isclose(100*(value/base-1),data["relative_pct"],abs_tol=1e-7)):
                        continue
                    col,name = (4,reference+" 대비 "+dataset+" "+title) if right[0]=="0.13_A" else (3 if metric in ("f1","em") else 5,dataset+" "+title)
                    scores[col,name] = (2,metric,value,base,size,"토큰" if task=="wikitext" else "문항",reference)
    return scores
