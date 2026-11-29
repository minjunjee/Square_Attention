"""Paired fixed-weight 0.14_K word-address effects in the actual language-model output."""
import fcntl
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ARM = ('continuous','predicted','canonical','runner_up','permuted','oracle')
PARENTS = ('0.14_E','0.14_F','0.14_H')

def fingerprint(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def summary(source, sha, parent):
    folder=source/parent;files=[folder/f'{seed}_{sha[:8]}.json' for seed in (0,1)]
    if not all(p.is_file() for p in files):return
    hashes=[fingerprint(p) for p in files];dest=folder/'paired.json'
    if dest.is_file() and json.loads(dest.read_bytes()).get('sources')==hashes:return
    rows=[json.loads(p.read_bytes()) for p in files]
    for seed,r in enumerate(rows):
        assert (r['parent'],r['evaluator'],r['seed'],r['phase'],r['words'],len(r['rows']),tuple(r['conditions']))==(parent,sha,seed,'eval',29200,256,ARM)
    assert all(rows[0][k]==rows[1][k] for k in ('j','device','host','words_sha'))
    conditions={};first={}
    for name in ARM:
        raw={k:np.zeros((2,64,2,2)) for k in ('open','combined','nll','middle_margin')}
        fr=np.empty((2,64,2,2,2));rank=np.empty_like(fr)
        for seed,r in enumerate(rows):
            unique=set()
            for x in r['rows']:
                g,e,h=x['graph'],x['variant'],x['hops']-1;unique.add((g,e,h));m=x['scores'][name];t=x['target']
                assert t==(x['middle'] if h==0 else x['end'])
                pos=(seed,g,e,h);raw['open'][pos]=m['open']==t;raw['combined'][pos]=m['combined']==t
                raw['nll'][pos]=m['nll'];raw['middle_margin'][pos]=m['middle_minus_end']*(1 if h==0 else -1)
                fr[pos]=[v['token']==x['middle'] for v in m['first']];rank[pos]=[v['rank'] for v in m['first']]
            assert len(unique)==256
        out={}
        for metric in ('open','combined'):
            a=raw[metric];out['joint_'+metric]=a.prod(3).mean(2);out['both_edits_'+metric]=a.prod((2,3));out['two_'+metric]=a[:,:,:,1].mean(2)
        out['nll']=raw['nll'].mean((2,3));out['correct_margin']=raw['middle_margin'].mean((2,3));conditions[name]=out
        first[name]={f'layer{layer}':dict(correct=[int(u) for u in fr[:,:,:,1,idx].sum((1,2))],
                    median_rank=np.median(rank[:,:,:,1,idx],axis=(1,2)).tolist()) for idx,layer in enumerate((8,20))}
    draws=np.random.default_rng(30829).integers(0,64,(5000,64))
    contrasts={}
    for name in ARM[1:]:
        for target in ('continuous','runner_up','permuted'):
            if name==target:continue
            out={}
            for key,a in conditions[name].items():
                b=conditions[target][key];delta=a-b;ci=np.quantile(delta.mean(0)[draws].mean(1),[.025,.975]);base=float(b.mean())
                out[key]=dict(candidate=float(a.mean()),reference=base,relative_pct=100*(float(a.mean())/base-1) if base else None,
                              seed=delta.mean(1).tolist(),ci95=ci.tolist(),pass_gate=bool(min(delta.mean(1))>0 and ci[0]>0) if key!='nll' else bool(max(delta.mean(1))<0 and ci[1]<0))
            contrasts[name+'_vs_'+target]=out
    payload=dict(parent=parent,evaluator=sha,sources=hashes,seeds=[0,1],graphs=64,each_seed=256,words=29200,first=first,contrasts=contrasts)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False));tmp.replace(dest)
    print(parent,'complete',contrasts['predicted_vs_continuous']['joint_open'],flush=True)

if __name__=='__main__':
    source=Path('results/cleanup_native_0.14_K');source.mkdir(exist_ok=True)
    sha=fingerprint(next(Path('code/0.14').glob('0.14_Knative *.ipynb')))
    with (source/'report.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(0)
        while True:
            for parent in PARENTS:summary(source,sha,parent)
            if all((source/p/'paired.json').is_file() for p in PARENTS):break
            time.sleep(25)
