"""Compare the four completed value-residual adapters with the original D/C models."""
from collections import defaultdict
from pathlib import Path
import fcntl
import hashlib
import json
import os
import time
import numpy as np

ROOT=Path.cwd()
I='0b4f3961fc4b8a1296f6ed50648036a9ae07e156410b4dd50e1961e2de9fdec1'
E='4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca'
C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
D='794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3'
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ROWS=('early_one','self_one','early_two','self_two')
DEST=ROOT/'results/general_0.12_I'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(task,row,seed):
    current=row in ROWS
    family='0.12_I' if current else '0.12_E'
    code=I if current else E
    p=ROOT/f'results/general_{family}'/f'{task}_{row}_s{seed}_e00f3ace_{code[:8]}.json'
    if not p.is_file():return
    x=json.loads(p.read_bytes());train_tag,train_sha=('0.12_I',I) if current else (('0.11_C',C) if row=='all_lora' else ('0.11_D',D))
    base=f'{row}_s{seed}_e00f3ace_{train_sha[:8]}'
    rec=ROOT/f'results/sft_{train_tag}'/(base+'.json')
    assert (x['phase'],x['host'],x['gpu'],x['seed'],x['task'],x['row'],x['evaluator_sha'],x['source_sha'],x['source_file_sha'])==('eval','aiclass',GPU,seed,task,row,code,train_sha,sha(rec))
    r=json.loads(rec.read_bytes());assert r['seed']==seed and r['row']==row and r['steps']==64 and r['weight_sha']==x['weight_sha'] and x['tokenizer_revision']==r['revision']==x['revision']
    ck=ROOT/'ckpt'/train_tag.rsplit('_',1)[0]/(train_tag+'_sft')/(base+'.pt')
    cksha=sha(ck);assert not current or x['adapter_sha']==cksha
    if task=='twowiki':
        ids=[(v['id'],v['answer'],v['answer_tokens'],v['answer_bytes']) for v in x['items']];assert len(ids)==len({v[0] for v in ids})==128
        values={k:np.array([v[k] for v in x['items']]) for k in ('f1','em','bpb')};den=np.ones(128)
    else:
        blocks=x['blocks'];ids=[(b['first'],b['end'],b['count']) for b in blocks];where=np.arange(0,len(blocks),16)
        assert ids[0][0]==1 and all(a+count==b for a,b,count in ids) and all(l[1]==rr[0] for l,rr in zip(ids,ids[1:]))
        assert sum(a[2] for a in ids)==x['tokens']==261409
        values={k:np.add.reduceat([v[key] for v in blocks],where) for k,key in [('ppl','nll'),('token_accuracy','correct')]}
        den=np.add.reduceat([v['count'] for v in blocks],where)
    return (tuple(x[k] for k in ('manifest','dataset_sha','revision','weight_sha')),ids,r['order_sha'],r['total_train_tokens'],den,values,
            dict(raw=str(p.relative_to(ROOT)),sha=sha(p),source_file_sha=x['source_file_sha'],adapter_sha=cksha))
def analyze(task):
    data={(r,s):read(task,r,s) for r in (*ROWS,'all_lora','plain','square') for s in (0,1)}
    if any(v is None for v in data.values()):return None
    first=data['early_one',0];n=len(first[4]);rng=np.random.default_rng(121208);ix=rng.integers(0,n,(5000,n))
    base={};raw={};seen={}
    for (r,s),v in data.items():
        assert first[:2]==v[:2] and v[2:4]==data['early_one',s][2:4] and np.array_equal(v[4],first[4])
        raw[f'{r}_s{s}']=v[-1]
        for metric,values in v[5].items():
            den=v[4];point=values.sum()/den.sum();draw=values[ix].sum(1)/den[ix].sum(1)
            base[r,s,metric]=np.r_[point,draw]
            seen.setdefault(r,{}).setdefault(str(s),{})[metric]=float(np.exp(point) if metric=='ppl' else point)
    arms={'early_main':(('early_one','early_two'),('self_one','self_two')),
          'early_one_self_one':(('early_one',),('self_one',)),'early_two_self_two':(('early_two',),('self_two',)),
          'early_two_one':(('early_two',),('early_one',)),'self_two_one':(('self_two',),('self_one',))}
    for row in ROWS:
        for other in ('all_lora','square' if row.endswith('two') else 'plain'):arms[row+'_minus_'+other]=((row,),(other,))
    contrasts={}
    for name,(a,b) in arms.items():
        contrasts[name]={}
        for m in first[5]:
            def aggregate(side):
                curves=np.stack([np.mean([base[row,sd,m] for row in side],axis=0) for sd in (0,1)])
                return np.exp(curves.mean(0)) if m=='ppl' else curves.mean(0)
            p,q=aggregate(a),aggregate(b);lower=m in ('ppl','bpb');sign=-1 if lower else 1;delta=sign*(p-q);rel=100*sign*(p/q-1)
            seed_gain=[]
            for sd in (0,1):
                left,right=[np.mean([base[row,sd,m][0] for row in side]) for side in (a,b)]
                if m=='ppl':left,right=np.exp([left,right])
                seed_gain.append(float(100*sign*(left/right-1)))
            ci=np.percentile(delta[1:],[2.5,97.5]).tolist()
            contrasts[name][m]=dict(intervention=float(p[0]),control=float(q[0]),seed_relative_improvement_percent=seed_gain,
                relative_improvement_percent=float(rel[0]),relative_ci95=np.percentile(rel[1:],[2.5,97.5]).tolist(),
                favorable_difference=float(delta[0]),favorable_ci95=ci,positive_both_seeds_and_interval=bool(min(seed_gain)>0 and ci[0]>0))
    return dict(manifest=first[0][0],task=task,rows=seen,sources=raw,contrasts=contrasts,units=n)
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'value_general_report.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo={'twowiki','wikitext'}
        while todo:
            for task in tuple(todo):
                answer=analyze(task)
                if answer:
                    out=DEST/f'paired_{task}_{I[:8]}.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(answer,ensure_ascii=False,allow_nan=False,indent=1)+'\n');os.replace(tmp,out);todo.remove(task);print('saved',out,flush=True)
            if todo:time.sleep(25)
