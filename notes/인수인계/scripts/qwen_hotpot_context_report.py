"""Preregistered paired HotpotQA comparison of fixed pretrained address features."""
import fcntl
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from qwen_hotpot_ridge_report import TRAIN, DEV, P

Q='d395d169f03b5bf9cb609246b97d464134ea369dedcb94b55a323b4b5b951a27'
C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
CONTRASTS=[('context','two'),('static','two'),('rotated','two'),('context','one')]
OUT=Path('results/sft_0.14_Q')

@lru_cache
def weight_parity(seed):
    import torch
    torch.set_num_threads(1)
    keys=[];states=[]
    for family,src,sha in [('0.14_P','',P),('0.14_Q','static',Q)]:
        stem=f'two_s{seed}_e00f3ace_{sha[:8]}'
        d=json.loads((Path('results/sft_'+family)/src/(stem+'.json')).read_bytes())
        p=Path('ckpt/0.14')/(family+'_sft')/src/(stem+'.pt')
        st=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
        assert (st['step'],st['identity'],st['order'])==(64,d['identity'],d['order_sha'])
        states.append(st['master']);keys.append(hashlib.sha256(p.read_bytes()).hexdigest())
    a,b=states;assert a.keys()==b.keys();diff=[(a[k].detach()-b[k].detach()).abs().max().item() for k in a]
    return dict(weights=keys,tensors=len(diff),identical=sum(x==0 for x in diff),max_abs=max(diff))

def build():
    rows={};source={};cost={};matched={};init={};parity={}
    jobs=[('0.14_Q',source,row,Q) for source,row in CONTRASTS]+[('0.14_P','','two',P),('0.11_C','','all_lora',C)]
    for family,setting,row,sha in jobs:
        label=setting+'/'+row if setting else family+'/'+row
        for seed in (0,1):
            stem=f'{row}_s{seed}_e00f3ace_{sha[:8]}';p=Path('results/sft_'+family)/setting/(stem+'.json')
            if not p.is_file():continue
            blob=p.read_bytes();r=json.loads(blob)
            assert (r['notebook_sha'],r['host'],r['gpu'],r['row'],r['seed'],r['mode'],r['steps'],r['total_train_tokens'],r['train_manifest'],r['dev_manifest'])==(sha,'aiclass','NVIDIA RTX PRO 6000 Blackwell Server Edition',row,seed,'train',64,36587,TRAIN,DEV)
            if family=='0.14_Q':assert (r['address_source'],r['frozen_block'],r['common_shadow'],r['parent_sha'],r['trainable'],r['grad_params'])==(setting,0,True,P,2822500,2822500)
            items=r['items'];ids=lambda z:tuple((i['id'],i['answer'],i['answer_bytes'],i['answer_tokens']) for i in z)
            assert len(items)==128
            matched[label,seed]=(r['revision'],r['weight_sha'],r['order_sha'],ids(items));rows[label,seed]=items
            if r.get('standard_lora_initial_sha'):init[label,seed]=r['standard_lora_initial_sha']
            source[f'{label}/s{seed}']={'file':str(p),'sha':hashlib.sha256(blob).hexdigest()}
            cost[f'{label}/s{seed}']={k:r[k] for k in ('step_time_s','allocated_gib','reserved_gib','quiet_before','quiet_after')}
            if label=='context/two':
                for alt in ('one','off'):
                    z=r['items_'+alt];assert ids(z)==ids(items);rows['frozen/'+alt,seed]=z
    for seed in (0,1):
        assert len({v for (n,s),v in matched.items() if s==seed})<=1 and len({v for (n,s),v in init.items() if s==seed})<=1
        if ('static/two',seed) in rows and ('0.14_P/two',seed) in rows:
            parity[seed]=weight_parity(seed)
            parity[seed]['generation_agreement']=sum(x['prediction']==y['prediction'] for x,y in zip(rows['static/two',seed],rows['0.14_P/two',seed]))/128
    contrasts={};draw=np.random.default_rng(9530).integers(0,128,(5000,128));candidate='context/two'
    for name in {n for n,s in rows if n!=candidate}:
        if not all((n,s) in rows for n in (candidate,name) for s in (0,1)):continue
        cm={}
        for key in ('f1','em','bpb'):
            a,b=(np.array([[i[key] for i in rows[n,s]] for s in (0,1)]) for n in (candidate,name));diff=a-b
            ci=np.quantile(diff.mean(0)[draw].mean(1),[.025,.975]);per=diff.mean(1)
            cm[key]=dict(candidate=float(a.mean()),reference=float(b.mean()),relative_pct=float(100*diff.mean()/b.mean()) if b.mean() else None,
                         each_seed=per.tolist(),ci95=ci.tolist(),improves=bool(min(per)>0 and ci[0]>0) if key!='bpb' else bool(max(per)<0 and ci[1]<0))
        contrasts[name]=cm
    natural=contrasts.get('0.11_C/all_lora',{}).get('f1',{}).get('improves')
    design=(all(contrasts[n]['f1']['improves'] for n in ('static/two','rotated/two')) if all(n in contrasts for n in ('static/two','rotated/two')) else None)
    return dict(notebook_sha=Q,train=TRAIN,dev=DEV,graphs=0,questions=128,seeds=[0,1],sources=source,cost=cost,static_checkpoint_parity=parity,
                contrasts=contrasts,context_helps=design,hotpot_beats_standard=natural,next_single_task_eligible=bool(natural),complete=len(source)==12)

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    OUT.mkdir(exist_ok=True)
    with (OUT/'comparison.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            d=build();out=OUT/'paired.json';tmp=out.with_suffix('.new');tmp.write_text(json.dumps(d,allow_nan=False)+'\n');tmp.replace(out)
            if d['complete']:break
            time.sleep(15)
