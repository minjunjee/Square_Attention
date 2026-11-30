"""Pair real generated answers and training costs for a fixed-state GDN branch."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

nb=next(Path('code/0.16').glob('0.16_B *.ipynb'))
sha=hashlib.sha256(nb.read_bytes()).hexdigest()
root=Path('results/sft_0.16_B')
base=Path('results/sft_0.15_C/standard')
arms=('plain','one','two','scrambled')
if os.uname().nodename=='aiclass':
    expected=[root/arm/f'{arm}_s{seed}_e00f3ace_{sha[:8]}.json' for arm in arms for seed in (0,1)]
    while not all(path.is_file() for path in expected):time.sleep(10)
all_rows={}
costs=[]
for seed in (0,1):
    original=json.loads((base/f'all_lora_s{seed}_e00f3ace_6facf072.json').read_bytes())
    assert original['notebook_sha']=='6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f'
    refs=[r['id'] for r in original['items']]
    all_rows[seed,'standard']=original['items']
    for arm in arms:
        r=json.loads((root/arm/f'{arm}_s{seed}_e00f3ace_{sha[:8]}.json').read_bytes())
        assert r['notebook_sha']==sha and r['steps']==64 and r['mode']=='train' and r['seed']==seed and r['row']==arm
        for k in ('train_manifest','dev_manifest','stage1_sha','order_sha','total_train_tokens','weight_sha'):
            assert r[k]==original[k],k
        assert r['state_bytes']==8448
        all_rows[seed,arm]=r['items']
        if arm=='two':
            for frozen in ('one','scrambled','off'):all_rows[seed,'frozen_'+frozen]=r['items_'+frozen]
        costs.append({k:r[k] for k in ('seed','row','step_time_s','reserved_gib','trainable','extra_params','state_bytes','nonzero_probe','read_start','read_end')})
    assert all([z['id'] for z in v]==refs for (s,a),v in all_rows.items() if s==seed)
assert [r['id'] for r in all_rows[0,'standard']]==[r['id'] for r in all_rows[1,'standard']]
draw=np.random.default_rng(1602).integers(0,128,size=(10000,128))
names=('standard',*arms,'frozen_one','frozen_scrambled','frozen_off')
summary={}
pairs={}
passed=True
for name in names:
    entry={}
    for metric in ('f1','em','bpb'):
        a=np.array([[x[metric] for x in all_rows[s,'two']] for s in (0,1)])
        b=np.array([[x[metric] for x in all_rows[s,name]] for s in (0,1)])
        unit=1 if metric=='bpb' else 100
        delta=(a-b)*unit
        ci=np.percentile(delta.mean(0)[draw].mean(1),[2.5,97.5])
        entry[metric]=dict(mean=float(b.mean()*unit),two_minus_mean=float(delta.mean()),two_minus_seed=delta.mean(1).tolist(),ci95=ci.tolist())
        if name in ('standard','plain','one','scrambled') and metric in ('f1','em'):
            passed=passed and bool((delta.mean(1)>0).all() and ci[0]>0)
    summary[name]=entry
    pairs[name]=[]
    for seed in (0,1):
        x=all_rows[seed,'two'];y=all_rows[seed,name]
        pairs[name].append(dict(seed=seed,changed=sum(a['prediction']!=b['prediction'] for a,b in zip(x,y)),
                                recovered=sum(a['em']>b['em'] for a,b in zip(x,y)),lost=sum(a['em']<b['em'] for a,b in zip(x,y))))
target=root/f'paired_{sha[:8]}.json'
tmp=target.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(sha=sha,accepted=passed,summary=summary,counts=pairs,costs=costs),indent=2)+'\n')
tmp.replace(target)
print(target,passed)
