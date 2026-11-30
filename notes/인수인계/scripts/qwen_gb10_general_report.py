"""Report narrow Qwen comparisons on GB10 as the mirrored, immutable evaluation files arrive."""
import argparse
import json
import time
from pathlib import Path

from qwen_general_report import DRAWS, METRICS, checked_scores, sha, summarize

SOURCE="feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
EVALUATOR="dfb296a5cc360293ab6bd66b1d54b2a8a55da09c128321eed1f49a4a34dcfbba"
TOKEN="1ded13fd"

def gb10_member(mirror,evaluator,task,row,seed):
    if row=="zero_shot":seed=0
    stem=f"{row}_s{seed}_{TOKEN}"
    output=mirror/"results/general_0.11_C"/f"{task}_{stem}_{evaluator[:8]}.json"
    origin=mirror/"results/sft_0.11_C"/f"{stem}_{SOURCE[:8]}.json"
    if not output.is_file() or not origin.is_file():return None
    r=json.loads(output.read_bytes());s=json.loads(origin.read_bytes())
    assert (r["host"],r["gpu"],r["row"],r["seed"],r["task"],r["phase"],r["source_sha"],r["evaluator_sha"])==("penguin","NVIDIA GB10",row,seed,task,"eval",SOURCE,evaluator)
    assert r["training_family"]=="0.11_C" and sha(origin)==r["source_file_sha"]
    assert all(s[k]==r[k] for k in ("host","gpu","row","seed","weight_sha","revision"))
    assert s["revision"]==r["tokenizer_revision"] and s["mode"]=="train" and s["notebook_sha"]==SOURCE
    assert row=="zero_shot" or (s["steps"]==64 and len(r["checkpoint_sha256"])==64)
    scored=checked_scores(r);assert scored is not None
    frame,values=scored
    ident=tuple(r[k] for k in ("host","gpu","manifest","dataset_sha","weight_sha","revision"))
    return r,(ident,frame),(s.get("order_sha"),s["total_train_tokens"]),str(output),values

def report(mirror):
    tasks={t:{r:summarize(mirror,EVALUATOR,t,r,reader=gb10_member,seeds=(1,),reference_trained=r!="zero_shot") for r in ("plain","all_lora","zero_shot")} for t in METRICS}
    return dict(evaluator_sha=EVALUATOR,training_sha=SOURCE,host="penguin",gpu="NVIDIA GB10",fixed_training_seeds=[1],zero_shot_seed=0,
                paired_resamples=DRAWS,sampling="same questions or consecutive 4096 targets; fixed seed 1",tasks=tasks)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--watch",action="store_true")
    a=parser.parse_args()
    dest=Path("notes/인수인계/agent_reports/0.11_C_GB10_다른과제_문항짝.json")
    assert sha(next(Path("code/0.11").glob("0.11_Cgeneral *.ipynb")))==EVALUATOR
    while True:
        result=report(Path("backup/penguin"));text=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
        if not dest.exists() or text!=dest.read_text():
            tmp=dest.with_suffix(".tmp");tmp.write_text(text);tmp.replace(dest)
        if not a.watch or all(v for task in result["tasks"].values() for v in task.values()):break
        time.sleep(45)
