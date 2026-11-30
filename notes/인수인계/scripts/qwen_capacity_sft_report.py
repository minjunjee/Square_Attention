"""Score simultaneous J counterfactuals without treating the edited copy as a separate graph."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import time
import numpy as np

OUT=Path('results/sft_0.13_E')
SHA='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
TRAIN='fbfce9ee76e97ab59512c8496075d5c7e7d794cc401cc4a7657d12b73d542980'
J='9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc'
HOT='24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552'
TOKEN='e00f3ace'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(obj,row,s):
    p=OUT/obj/f'{row}_s{s}_{TOKEN}_{SHA[:8]}.json'
    if not p.is_file():return
    r=json.loads(p.read_bytes())
    assert (r['notebook_sha'],r['host'],r['gpu'],r['mode'],r['steps'],r['objective'],r['row'],r['seed'])==(SHA,'aiclass','NVIDIA RTX PRO 6000 Blackwell Server Edition','train',64,obj,row,s)
    assert (r['train_manifest'],r['dev_manifest'],r['j_manifest'],r['train_questions'],r['total_train_tokens'])==(TRAIN,HOT,J,256,51252)
    assert len(r['recall'])==512 and len(r['items'])==128 and len(r['answer_bank'])==64
    return r,p
def vector(items,size,hop):
    z={(v['graph'],v['variant']):v for v in items if v['size']==size and v['hops']==hop}
    assert len(z)==128
    ordered=[[z[g,i] for i in (0,1)] for g in range(64)]
    assert all(a['target']!=b['target'] for a,b in ordered)
    vals={k:np.array([[(x[k]) for x in a] for a in ordered],dtype=float) for k in ('closed_correct','open_correct','rank','nll')}
    return {k:v.mean(1) for k,v in vals.items()} | {'closed_pair':vals['closed_correct'].min(1),'open_pair':vals['open_correct'].min(1)}
def paired(a,b,lower=False):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    diff=a-b;orientation=-1 if lower else 1;d=orientation*diff
    draws=np.random.default_rng(130505).integers(0,d.shape[1],(10000,d.shape[1]))
    boot=d[:,draws].mean((0,2));lo,hi=np.quantile(boot,[.025,.975]);per=d.mean(1)
    return dict(candidate=float(a.mean()),reference=float(b.mean()),delta_improvement=float(d.mean()),ci95=[float(lo),float(hi)],per_seed_abs=per.tolist(),
                per_seed_relative_percent=[(float(100*di/r) if r else None) for di,r in zip(per,b.mean(1))],relative_percent=float(100*d.mean()/b.mean()) if b.mean() else None,pass_gate=bool(min(per)>0 and lo>0))
def calc(guided):
    specs=[('answer','all_lora'),('answer','plain'),('answer','square')]+([('mid','square'),('shuffled','square')] if guided else [])
    source={};rows={};common={};keys=None
    for obj,row in specs:
        for seed in (0,1):
            res=read(obj,row,seed)
            if res is None:return
            r,p=res;arm=f'{obj}_{row}'
            signature=(r['order_sha'],r['standard_lora_initial_sha'],r['train_answer_tokens'],r['weight_sha'])
            if seed in common:assert common[seed]==signature
            common[seed]=signature
            key=([(v['id'],v['size'],v['hops'],v['graph'],v['variant'],v['target']) for v in r['recall']],[(v['id'],v['answer'],v['answer_tokens']) for v in r['items']],r['answer_bank'])
            if keys is not None:assert keys==key
            keys=key;source[f'{arm}_s{seed}']={'source':str(p),'sha':sha(p),'step_s':r['step_time_s'],'reserved_gib':r['reserved_gib'],'quiet':r['quiet_before'] and r['quiet_after']}
            rows[arm,seed]=r['recall'],r['items']
            if (obj,row)==('answer','square'):
                disabled=r['recall_disabled'];assert [(v['id'],v['target']) for v in disabled]==[(v['id'],v['target']) for v in r['recall']]
                rows['frozen_first',seed]=disabled,None
    stats={}
    for (arm,seed),(items,hot) in rows.items():
        group={f'{n}/{h}':vector(items,n,h) for n in (16,64) for h in (1,2)}
        if hot is not None:group['Hotpot']={m:np.array([r[m] for r in hot]) for m in ('f1','em','bpb')}
        stats[arm,seed]=group
    pairs=[('answer_square','answer_all_lora'),('answer_square','answer_plain'),('answer_square','frozen_first'),('answer_plain','answer_all_lora')]
    if guided:pairs += [('mid_square','shuffled_square'),('mid_square','answer_square'),('shuffled_square','answer_square')]
    contrasts={}
    for cand,ref in pairs:
        table={}
        for task,metrics in stats[ref,0].items():
            table[task]={}
            for m in metrics:
                a,b=[np.stack([stats[name,s][task][m] for s in (0,1)]) for name in (cand,ref)]
                table[task][m]=paired(a,b,m in ('rank','nll','bpb'))
        contrasts[cand+'_vs_'+ref]=table
    raw={name:{str(s):{task:{m:float(v.mean()) for m,v in vals.items()} for task,vals in stats[name,s].items()} for s in (0,1)} for name,_ in stats}
    return dict(sha=SHA,J=J,training=TRAIN,Hotpot=HOT,source=source,raw=raw,contrasts=contrasts,
            primary=all(contrasts['answer_square_vs_'+ref]['64/2']['closed_correct']['pass_gate'] for ref in ('answer_all_lora','answer_plain')),
            threshold_90={a:all(raw[a][str(s)]['64/2']['closed_correct']>=.9 for s in (0,1)) for a in raw},
            bootstrap='fixed two seeds, shared sampling of 64 paired graphs (Hotpot 128 paired questions), 10000 draws')
def atomic(p,v):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,p)
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'capacity_report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for guided,label in ((False,'answer'),(True,'all')):
            target=OUT/f'paired_{label}_{SHA[:8]}.json'
            while not target.exists():
                res=calc(guided)
                if res:atomic(target,res);print(label,'primary',res['primary'],flush=True)
                else:time.sleep(17)
