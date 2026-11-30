"""Schedule one frozen real-language ablation per model/seed and score paired question-order effects."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from qwen_capacity_sft_report import atomic, paired, sha
SHA='4b45295580bf704a2e300c50bde697f6a1fba6e9fcd4fdf01195494f9a221d2e'
OUT=Path('results/order_0.14_R')
SPOOL=Path('/data/daehan/tmp/l09')
def tick():
    rows={};version='0.14_R';ids=None
    with (SPOOL/'queue.txt').open('a+') as q:
        fcntl.flock(q,fcntl.LOCK_EX);q.seek(0)
        known={w[4] for l in q if len(w:=l.split())==8 and w[1]=='CMD'}
        for arm in ('standard','ridge'):
            for seed in (0,1):
                dest=OUT/arm/f's{seed}_{SHA[:8]}.json';mark=dest.with_name('probe_'+dest.name)
                if dest.exists():
                    r=json.loads(dest.read_bytes())
                    assert r['sha']==SHA and r['phase']=='train' and r['seed']==seed and len(r['rows'])==128
                    signature=[(x['id'],x['answer'],x['input']) for x in r['rows']]
                    if ids is not None:assert ids==signature
                    ids=signature;rows[arm,seed]=r['rows'];continue
                cap=4.5;mode='probe'
                if mark.exists():
                    r=json.loads(mark.read_bytes());assert r['sha']==SHA and len(r['rows'])==1 and r['phase']=='probe' and r['seed']==seed
                    cap=math.ceil((1.25*r['reserved_gib']+.25)*10)/10;mode='train'
                name=f'order_hotpot_{arm}_{mode}_s{seed}_{SHA[:8]}'
                if name in known:continue
                env=f'NB_ORDER_FAMILY={arm},NB_ROW=two,NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                q.write(f'-3 CMD {SHA} {version} {name} {cap+2:.1f} 93 {env}\n');q.flush();known.add(name);print(name,flush=True)
    out={'completed':[f'{a}/{s}' for a,s in rows],'sha':SHA,'scores':{}}
    for m in ('f1','em','bpb'):
        improvements={}
        for arm in ('standard','ridge'):
            if not all((arm,s) in rows for s in (0,1)):continue
            a,b=[np.array([[x[order][m] for x in rows[arm,s]] for s in (0,1)]) for order in ('early','late')]
            out['scores'][arm+'/'+m]=paired(a,b,lower=m=='bpb')
            improvements[arm]=(a-b)*(-1 if m=='bpb' else 1)
        if len(improvements)==2:
            d=paired(improvements['ridge'],improvements['standard'])
            d.pop('relative_percent');d.pop('per_seed_relative_percent');out['scores']['interaction/'+m]=d
    atomic(OUT/'paired.json',out)
    return len(rows)==4
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.14').glob('0.14_R *.ipynb')))==SHA
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'order_hotpot_014r.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(15)
