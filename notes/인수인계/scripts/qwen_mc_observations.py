"""Cache compact dashboard observations once per completed official benchmark artifact."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path('/data/daehan/Square_Attention')
EVALUATOR='1edc47bcab35bd6092f5adb0a3f15a1e20627f4f59e3ea2801189f7e902a899c'
N={'piqa':1838,'arc_easy':2376,'arc_challenge':1172,'hellaswag':10042}
SEEDS=(0,1)
ROWS=('all_lora','plain','square')
HOST=os.uname().nodename
BASE=ROOT/'results/qwen_mc_0.11_D'/HOST
TRACK=BASE/'progress.json'
def reduce(path,stage):
    r=json.loads(path.read_bytes());task=r['task'];row=r['row'];seed=r['seed']
    assert task in N and row in ROWS and seed in SEEDS and r['mode']==stage and r['host']==HOST
    assert r['n']==(32 if stage=='poc32' else N[task]) and r['harness']=='0.4.12'
    assert r['evaluator_sha']==EVALUATOR and len(r['samples'])==len(r['items'])==r['n']
    assert hashlib.sha256(json.dumps(r['items'],separators=(',',':')).encode()).hexdigest()==r['items_sha256']
    for name in ('acc','acc_norm'):
        assert abs(sum(s[name] for s in r['samples'])/r['n']-r['metrics'][name])<1e-10
    return {k:r[k] for k in ('task','row','seed','gpu','n','source_notebook_sha','checkpoint_sha256','weight_sha','order_sha','items_sha256','installed_task_files','metrics')}|dict(source=str(path.relative_to(ROOT)))
def run():
    BASE.mkdir(parents=True,exist_ok=True);assert HOST=='aiclass'
    cache={};previous=None
    while True:
        stages={}
        for stage in ('poc32','full'):
            outputs=[]
            for p in sorted((BASE/stage).glob('*__*.json')):
                stamp=(p.stat().st_size,p.stat().st_mtime_ns)
                if p not in cache or cache[p][0]!=stamp:cache[p]=(stamp,reduce(p,stage))
                outputs.append(cache[p][1])
            for task in N:
                records=[r for r in outputs if r['task']==task]
                if not records:continue
                anchor=records[0]
                for r in records:
                    assert all(r[k]==anchor[k] for k in ('gpu','weight_sha','items_sha256','installed_task_files','n'))
                for sd in SEEDS:
                    assert len({r['order_sha'] for r in records if r['seed']==sd})<=1
            stages[stage]=outputs
        text=json.dumps(dict(evaluator_sha=EVALUATOR,host=HOST,rows=ROWS,seeds=SEEDS,task_sizes=N,stages=stages),ensure_ascii=False,sort_keys=True)
        if text!=previous:
            tmp=TRACK.with_suffix('.tmp');tmp.write_text(text);tmp.replace(TRACK);previous=text
        if len(stages['full'])==24 and (BASE/'full/paired.json').exists():return
        time.sleep(20)
if __name__=='__main__':
    with Path('/data/daehan/tmp/l09/official_choices_dashboard.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
