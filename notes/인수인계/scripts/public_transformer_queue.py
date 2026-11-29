"""Submit a public 1.3B Transformer baseline on the existing scheduler and compare identical questions."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from qwen_capacity_sft_report import atomic, paired, sha

VERSION='0.14_M'
DIGEST='f408db5b79444a43915efe288a7c7a6df27bbf8dd5bb12146b520b05aae0da94'
REVISION='d6f66f4181fa669e5863327815b44533e3a395e7'
WEIGHT='780b0295e9a6bd686c004e281bcec94130dc5a3e1d111ba440f2cd5f601fe790'
CACHE=Path('/data/daehan/hf_home/hub/models--fla-hub--transformer-1.3B-100B/snapshots')/REVISION
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_'+VERSION)
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARMS=(('zero_shot',0),('all_lora',0),('all_lora',1))


def collect():
    results = {}
    for arm,seed in ARMS:
        p=OUT/f'{arm}_s{seed}_e00f3ace_{DIGEST[:8]}.json'
        if p.exists():
            r=json.loads(p.read_bytes())
            assert (r['notebook_sha'],r['weight_sha'],r['revision'],r['row'],r['seed'],r['mode'],r['host'],r['gpu'])==(DIGEST,WEIGHT,REVISION,arm,seed,'train','aiclass',GPU)
            assert r['dev_questions']==len(r['items'])==128 and r['answer_bytes']==1863
            assert arm=='zero_shot' or r['steps']==64
            results[arm,seed]=r,p
    return results


def queue(results):
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={z[4] for line in f if len(z:=line.split())==8 and z[1]=='CMD'}
        for arm,seed in ARMS:
            if (arm,seed) in results:continue
            device=hashlib.sha256(f'aiclass/{GPU}/{DIGEST}'.encode()).hexdigest()[:12]
            mark=OUT/f'probe_{arm}_{device}.json'
            if mark.exists():
                r=json.loads(mark.read_bytes())
                assert r['identity'][:4]==[DIGEST,REVISION,'aiclass',GPU] and r['row']==arm and r['weight_sha']==WEIGHT and r['mode']=='probe'
                assert 0<r['reserved_gib']<=r['cap_gib'] and (arm=='zero_shot' or r['steps']==2)
                cap=math.ceil((1.25*r['reserved_gib']+.25)*10)/10;mode='train'
            else:
                if seed:continue
                cap=7.5 if arm=='zero_shot' else 12.0
                mode='probe'
            job=f'public13b_{arm}_{mode}_{seed}_{DIGEST[:8]}'
            if job in known:continue
            env=f'NB_MODE={mode},NB_ROW={arm},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
            f.write(f'-2 CMD {DIGEST} {VERSION} {job} {cap+2:.1f} 93 {env}\n')
            f.flush();known.add(job);print(job,cap,flush=True)


def report(results):
    out={'sources':{},'rows':{},'comparisons':{}}
    if not results:return out
    rows={}; qids=None
    def add(label,seed,p,r):
        nonlocal qids
        keys=[(x['id'],x['answer'],x.get('answer_bytes',len((' '+x['answer']).encode()))) for x in r['items']]
        if qids is not None:assert keys==qids
        qids=keys
        for x in r['items']:assert 0<=x['f1']<=1 and 0<=x['em']<=1
        vals=np.array([[x[m] for m in ('f1','em','bpb')] for x in r['items']])
        out['sources'][f'{label}/{seed}']={'path':str(p),'sha256':sha(p),'weight':r['weight_sha'],'token_count':r['total_train_tokens'],'trainable':r['trainable']}
        out['rows'][f'{label}/{seed}']=dict(zip(('f1','em','bpb'),vals.mean(axis=0).tolist()))
        rows[label,seed]=vals
    for (arm,seed),(r,p) in results.items():add('Transformer++/'+arm,seed,p,r)
    for ver,arm,digest in [('0.11_C','all_lora','feb734fa'),('0.11_D','square',''),('0.11_I','all_lora','39e11ea5')]:
        for seed in (0,1):
            paths=list(Path('results/sft_'+ver).glob(f'{arm}_s{seed}_e00f3ace_{digest}*.json'))
            assert len(paths)<=1,(ver,paths)
            if not paths:continue
            r=json.loads(paths[0].read_bytes())
            assert r['row']==arm and r['mode']=='train' and r['steps']==64 and r['host']=='aiclass' and r['gpu']==GPU and len(r['items'])==128
            add(ver+'/'+arm,seed,paths[0],r)
    labels=['Transformer++/zero_shot','0.11_C/all_lora','0.11_D/square','0.11_I/all_lora']
    for ref in labels:
        a='Transformer++/all_lora';rs=(0,0) if ref.endswith('zero_shot') else (0,1)
        if not all((a,s) in rows and (ref,t) in rows for s,t in zip((0,1),rs)):continue
        out['comparisons'][ref]={}
        for i,m in enumerate(('f1','em','bpb')):
            left=np.stack([rows[a,s][:,i] for s in (0,1)])
            right=np.stack([rows[ref,s][:,i] for s in rs])
            out['comparisons'][ref][m]=paired(left,right,lower=m=='bpb')
    return out


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert sha(next(Path('code/0.14').glob(VERSION+' *.ipynb')))==DIGEST
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'public13b_014m.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (CACHE/'model.safetensors').is_file():time.sleep(5)
        assert sha(CACHE/'model.safetensors')==WEIGHT
        last=-1
        while True:
            current=collect()
            if len(current)!=last:
                atomic(OUT/'paired.json',report(current));last=len(current)
            if last==len(ARMS):break
            queue(current);time.sleep(12)
