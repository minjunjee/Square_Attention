"""Schedule matched SFT and both transfer evaluations from their measured peaks."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

SHA="45545e88cf7be0de835101c1335967673f0f6ad4b54f8a2891370ef1b13d16fa"
SCHED=Path("/data/daehan/tmp/l09")
ROWS=("matched","rolled")
HOST=os.uname().nodename
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
TOKEN=hashlib.sha256((HOST+"/"+GPU).encode()).hexdigest()[:8]


def schedule():
    finished=0
    with (SCHED/"queue.txt").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={v[4] for line in f if len(v:=line.split())==8 and v[1]=="CMD"}
        for row in ROWS:
            folder=Path("results/sft_0.13_A")
            probes=[p for p in folder.glob("probe_*.json") if (r:=json.loads(p.read_bytes())).get("row")==row and r.get('notebook_sha')==SHA and r.get('gpu')==GPU and r.get('host')==HOST]
            requests=[]
            if not probes:requests.append(("sft","probe",0,6.6))
            else:
                pr=json.loads(probes[0].read_bytes())
                assert pr["steps"]==2 and pr["trainable"]==2705696 and pr["route"]==row
                cap=math.ceil((1.25*pr["reserved_gib"]+.25)*10)/10
                assert cap<=6.6
                for seed in (0,1):
                    end=folder/f"{row}_s{seed}_{TOKEN}_{SHA[:8]}.json"
                    if not end.exists():
                        requests.append(("sft","train",seed,cap));continue
                    trained=json.loads(end.read_bytes())
                    assert trained["notebook_sha"]==SHA and trained["steps"]==64 and trained["route"]==pr["route"]
                    for task in ("twowiki","wikitext"):
                        stem=f"{task}_{row}_s{seed}_{TOKEN}_{SHA[:8]}.json"
                        eva=Path("results/general_0.13_A");marker=eva/("probe_"+stem)
                        if (eva/stem).exists():
                            v=json.loads((eva/stem).read_bytes());assert v["phase"]=="eval" and v["source_sha"]==SHA
                            finished+=1
                        elif not marker.exists():requests.append((task,"probe",seed,4.5 if task=="wikitext" else 3.5))
                        else:
                            v=json.loads(marker.read_bytes())
                            assert (v["task"],v["seed"],v["row"],v["source_sha"],v["evaluator_sha"])==(task,seed,row,SHA,SHA)
                            requests.append((task,"train",seed,math.ceil(1.2*v["reserved_gib"]*10)/10))
            for task,mode,seed,cap in requests:
                job=f"resq_{task}_{row}_s{seed}_{SHA[:8]}_{mode}"
                if job in known:continue
                env=(f"NB_ROW={row},NB_SEED={seed},NB_A_PHASE={'sft' if task=='sft' else 'transfer'},NB_E_TASK={'twowiki' if task=='sft' else task},"
                     f"NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1")
                f.write(f"-1 CMD {SHA} 0.13_A {job} {cap+2:.1f} 93 {env}\n");print(job,flush=True)
    return finished==8


if __name__=="__main__":
    assert HOST=="aiclass" and hashlib.sha256(next(Path("code/0.13").glob("0.13_A *.ipynb")).read_bytes()).hexdigest()==SHA
    with (SCHED/"qwen_residual_013a.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not schedule():time.sleep(20)
        from subprocess import run
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",NB_ROW="matched",NB_MODE="report",OPENBLAS_NUM_THREADS="1")
        run(["scripts/nbrun.sh",str(next(Path("code/0.13").glob("0.13_A *.ipynb")))],env=env,check=True)
