"""Frozen lexical projection, known edge boundaries: identify the cost of nonorthogonal writes."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
from random import Random

import numpy as np
import torch

from qwen_binding_identity import corpus, unit

SHA='73caef29aea72f888479f50ea207e8d35ef82907fac4d841818985aeed98fbca'
OUT=Path('results/ridge_binding_oracle')
LAM=.1


def solve_state(k,v,order,mode):
    width=k.shape[-1]
    eye=np.eye(width,dtype=k.dtype)
    if mode=='delta':
        s=eye.copy()
        for i in order:s+=np.outer(v[i]-s@k[i],k[i])
        return s
    z=k if mode!='misaligned' else np.roll(k,width//2,axis=-1)
    assert mode in ('ridge','misaligned')
    return eye+np.linalg.solve(LAM*eye+z.T@z,k.T@(v-k)).T


def main():
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    words,forms,emb=corpus()
    rows={}
    sources={}
    for seed in (0,1):
        stem=f'two_s{seed}_e00f3ace_{SHA[:8]}'
        p=Path('ckpt/0.13/0.13_G_sft/answer')/(stem+'.pt')
        r=json.loads((Path('results/sft_0.13_G/answer')/(stem+'.json')).read_bytes())
        ck=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
        assert r['steps']==64 and r['notebook_sha']==SHA and ck['identity']==r['identity'] and ck['step']==64
        ps=ck['master'];name,= [n for n in ps if n.endswith('.shared_lexical.weight')]
        proj=ps[name].detach().float().numpy()
        sources[seed]={'projection':hashlib.sha256(proj.tobytes()).hexdigest(),'identity':r['identity']}
        code=unit(emb@proj.T).astype(np.float64);d=code.shape[-1];assert d==64
        for size in (16,64,96,128):
            half=size//2
            for style in ('canonical','surface'):
                for solver in ('delta','ridge','misaligned'):
                    items=[]
                    for graph in range(64):
                        rng=Random(891041+size*10000+graph)
                        a,b,c=(rng.sample(range(i,i+64),half) for i in (0,64,128))
                        order=list(range(size));rng.shuffle(order)
                        for variant in (0,1):
                            ends=c.copy()
                            if variant:ends[0],ends[1]=ends[1],ends[0]
                            ks=code[int(style=='surface'),a+b];vs=code[0,b+ends]
                            state=solve_state(ks,vs,order,solver)
                            q=code[0,a[0]];r1=unit(state@q);r2=unit(state@r1);bad=unit(state@np.roll(r1,d//2));joint_bank=code[0,64:192]
                            def guess(z):return int((joint_bank@z).argmax())+64
                            one,two,sham=guess(r1),guess(r2),guess(bad)
                            items.append(dict(g=graph,v=variant,mid=b[0],end=ends[0],one=one,two=two,sham=sham,
                                              joint=int(one==b[0] and two==ends[0]),two64=int((code[0,128:]@r2).argmax()+128==ends[0]),
                                              write_residual=float(np.linalg.norm(ks@state.T-vs,axis=1).mean())))
                    rows[f'{seed}/{size}/{style}/{solver}']=items
    def arr(solver,metric):
        return np.array([[z[metric] for z in rows[f'{s}/64/canonical/{solver}']] for s in (0,1)]).reshape(2,64,2).mean(2)
    def diff(a,b):
        lhs,rhs=arr(a,'joint'),arr(b,'joint')
        delta=lhs-rhs
        draw=np.random.default_rng(6514).integers(0,64,size=(5000,64))
        return dict(candidate=lhs.mean(),reference=rhs.mean(),ci=np.quantile(delta[:,draw].mean((0,2)),[.025,.975]).tolist(),seed=delta.mean(1).tolist())
    report=dict(regularization=LAM,known_role=True,seed=sources,bank=hashlib.sha256(json.dumps(words).encode()).hexdigest(),
                rows=rows,primary={ref:diff('ridge',ref) for ref in ('delta','misaligned')})
    target=OUT/'paired.json'
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(report,separators=(',',':'))+'\n');tmp.replace(target)
    print(json.dumps(report['primary']),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'oracle.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'paired.json').is_file():main()
