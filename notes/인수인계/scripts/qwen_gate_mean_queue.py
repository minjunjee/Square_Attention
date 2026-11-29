"""Run the token-gate ablation on the original device with a per-seed measured budget."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import time
import numpy as np

tag='0.12_Kmean'
sha='0b1080b4972dde2310b653cfa0e23c39c11e2100a6013f6d7dbe218982c43d83'
spool=Path('/data/daehan/tmp/l09')
out=Path('results/mean_'+tag)
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.12').glob(tag+' *.ipynb')).read_bytes()).hexdigest()==sha
with (spool/'qwen_gate_mean.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        finished={}
        with (spool/'queue.txt').open('a+') as queue:
            fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0)
            known={w[4] for line in queue if len(w:=line.split())==8 and w[1]=='CMD'}
            for seed in (0,1):
                seed_path=out/f'train_s{seed}_{sha[:8]}.json'
                if seed_path.exists():
                    d=json.loads(seed_path.read_bytes());assert d['sha']==sha and d['seed']==seed
                    finished[seed]=d
                    continue
                mode='probe';cap=4.
                probe=out/f'probe_s{seed}_{sha[:8]}.json'
                if probe.exists():
                    d=json.loads(probe.read_bytes());assert d['sha']==sha and d['seed']==seed and len(d['rows']['mean'])==1
                    mode='train';cap=math.ceil(10*(1.25*d['reserved_gib']+.25))/10
                name=f'gate_mean_{mode}_s{seed}_{sha[:8]}'
                if name not in known:
                    env=f'NB_K_TASK=twowiki,NB_ROW=content,NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1,HF_HUB_CACHE=/data/daehan/hf_home/hub'
                    queue.write(f'-3 CMD {sha} {tag} {name} {cap+2:.1f} 93 {env}\n');queue.flush()
        if len(finished)==2:break
        time.sleep(11)
    ids=[r['id'] for r in finished[0]['rows']['mean']]
    assert len(ids)==len(set(ids))==128
    for data in finished.values():
        assert all([r['id'] for r in rows]==ids for rows in data['rows'].values())
    samples=np.random.default_rng(12601).integers(0,128,(10000,128))
    metrics={}
    for name in ('f1','em','bpb'):
        arms={k:np.array([[r[name] for r in finished[s]['rows'][k]] for s in (0,1)]) for k in ('content','mean')}
        diff=arms['content']-arms['mean']
        ci=np.quantile(diff[:,samples].mean((0,2)),[.025,.975]).tolist()
        metrics[name]=dict(means={k:float(v.mean()) for k,v in arms.items()},seed_diff=diff.mean(1).tolist(),ci95=ci)
    result=dict(sha=sha,metrics=metrics,passed=min(metrics['f1']['seed_diff'])>0 and metrics['f1']['ci95'][0]>0)
    path=out/'paired.json';temp=path.with_suffix('.writing');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
