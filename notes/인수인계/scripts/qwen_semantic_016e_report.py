"""Test lexical geometry separately from independent one-read and native SFT controls."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

TAG='0.16_E'
SHA='92e61ab0bdf70635376f9b772a8b7df0f80d969a2c84cfdc7348412fa5601c92'
PARENT='0bfba36dc2a1c78bc4260d6c0d6b872631ffe90bf8f3451d7df54d989e602d50'
BASE='6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f'
root=Path('results')
out=root/('sft_'+TAG)
assert hashlib.sha256(next(Path('code/0.16').glob(TAG+' *.ipynb')).read_bytes()).hexdigest()==SHA
sources={}
for seed in (0,1):
    for name,version,arm,directory,sha in (
        ('standard','0.15_C','all_lora','standard',BASE),
        ('current','0.16_B','plain','plain',PARENT),
        ('hash','0.16_B','two','two',PARENT),
        ('one',TAG,'one','one',SHA),('two',TAG,'two','two',SHA),('permuted',TAG,'permuted','permuted',SHA)):
        sources[name,seed]=(root/('sft_'+version)/directory/f'{arm}_s{seed}_e00f3ace_{sha[:8]}.json',sha)
if os.uname().nodename=='aiclass':
    while not all(p.is_file() for p,sha in sources.values()):time.sleep(10)
items={};costs={};sources_sha={};signatures={};common=None;permutation=None
for (name,seed),(p,expected) in sources.items():
    buf=p.read_bytes();r=json.loads(buf)
    assert r['notebook_sha']==expected and r['seed']==seed and r['steps']==64
    signature=tuple(r[k] for k in ('train_manifest','dev_manifest','stage1_sha','order_sha','total_train_tokens','weight_sha'))
    assert signatures.setdefault(seed,signature)==signature
    ids=[(x['id'],x['answer'],x['answer_bytes']) for x in r['items']]
    if common is None:common=ids
    assert ids==common and len(set(ids))==128
    def get(seq):
        assert [(x['id'],x['answer'],x['answer_bytes']) for x in seq]==common
        return seq
    items[name,seed]=get(r['items'])
    if name=='two':
        for read in ('one','permuted','off'):items['frozen_'+read,seed]=get(r['items_'+read])
    if expected==SHA:
        perm=(r['swap_sha'],r['swap_train_fraction'])
        if permutation is None:permutation=perm
        assert perm==permutation and r['state_bytes']==8448 and r['extra_params']==65536
    costs[f'{name}/{seed}']={k:r.get(k) for k in ('step_time_s','reserved_gib','trainable','extra_params','state_bytes','read_end')}
    sources_sha[f'{name}/{seed}']={'path':str(p),'sha256':hashlib.sha256(buf).hexdigest()}
arms=['standard','current','hash','one','two','permuted','frozen_one','frozen_permuted','frozen_off']
draws=np.random.default_rng(160505).integers(0,128,(10000,128))
summaries={};comparisons={}
for arm in arms:
    delta={}
    for m in ('em','f1','bpb'):
        scale=1 if m=='bpb' else 100
        def mat(a):return scale*np.asarray([[v[m] for v in items[a,seed]] for seed in (0,1)])
        x=mat('two');y=mat(arm)
        d=x-y
        lows=np.quantile(d.mean(0)[draws].mean(1),[.0125,.025,.975,.9875])
        delta[m]=dict(candidate=float(x.mean()),reference=float(y.mean()),per_seed=d.mean(1).tolist(),ci95=lows[1:3].tolist(),ci975=[float(lows[0]),float(lows[3])])
    summaries[arm]=delta
    comparisons[arm]=[]
    for s in (0,1):
        a,b=items['two',s],items[arm,s]
        comparisons[arm].append(dict(changed=sum(x['prediction']!=y['prediction'] for x,y in zip(a,b)),
                                     fixed=sum(x['em']>y['em'] for x,y in zip(a,b)),
                                     lost=sum(x['em']<y['em'] for x,y in zip(a,b))))
def better(arms,metrics,interval):
    return all(min(summaries[a][m]['per_seed'])>0 and summaries[a][m][interval][0]>0 for a in arms for m in metrics)
geometry=better(('permuted','hash'),('f1',),'ci975')
structure=geometry and better(('one','current','standard'),('f1','em'),'ci95')
result=dict(sha=SHA,lexical_geometry_supported=geometry,architecture_accepted=structure,swap_sha=permutation[0],
            swap_train_fraction=permutation[1],rows=summaries,answers=comparisons,costs=costs,sources=sources_sha)
dest=out/('paired_'+SHA[:8]+'.json');tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(dest)
print(dest,geometry,structure,flush=True)
