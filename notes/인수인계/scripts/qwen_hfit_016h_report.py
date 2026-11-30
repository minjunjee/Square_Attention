"""Paired held-out token retrieval and whole-model answers for training-only question-address fits."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

SHA='8dc221a00472f23b18f4ec84b7e235104f3847ceeafcce40bfad2c5106eb9bf9'
assert hashlib.sha256(next(Path('code/0.16').glob('0.16_Hfit *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/fit_0.16_Hfit')
paths=[out/f'rows_two_{s}_{SHA[:8]}.json' for s in (0,1)]
if os.uname().nodename=='aiclass':
    while not all(p.is_file() for p in paths):time.sleep(8)
data=[];base=[];included=None;train_ids=None;hashes={}
for seed,p in enumerate(paths):
    raw=p.read_bytes();hashes[str(p)]=hashlib.sha256(raw).hexdigest();rows=json.loads(raw)
    assert (rows['sha'],rows['seed'],rows['mode'])==(SHA,seed,'train')
    parent=Path(f'results/sft_0.16_E/two/two_s{seed}_e00f3ace_92e61ab0.json')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==rows['source']
    source=json.loads(parent.read_bytes())
    std=Path(f'results/sft_0.15_C/standard/all_lora_s{seed}_e00f3ace_6facf072.json')
    raw=std.read_bytes();hashes[str(std)]=hashlib.sha256(raw).hexdigest();standard=json.loads(raw)
    assert all(source[k]==standard[k] for k in ('train_manifest','dev_manifest','stage1_sha','order_sha','total_train_tokens','weight_sha'))
    assert rows['train_manifest']==source['train_manifest'] and rows['manifest']==source['dev_manifest']
    ids=[x['id'] for x in rows['items']]
    assert [x['id'] for x in source['items']]==ids==[x['id'] for x in standard['items']] and len(ids)==128 and not set(ids)&set(rows['fit_ids'])
    entries=[x['included'] for x in rows['items']]
    if train_ids is None:train_ids=rows['fit_ids'];included=entries
    assert rows['fit_ids']==train_ids and entries==included
    prior_path=Path(f'results/state_0.16_Eread/rows_two_{seed}_7333684c.json')
    prior=json.loads(prior_path.read_bytes())
    assert prior['checkpoint']==rows['checkpoint'] and [x['id'] for x in prior['items']]==ids
    for now,probe in zip(rows['items'],prior['items']):
        assert now['included']==bool(probe['gold_occurrences'])
        if now['included']:
            assert now['closed']['actual_ridge']['hit']==probe['scores']['actual_ridge']['hit']
            assert now['closed']['actual_ridge']['rank']==probe['scores']['actual_ridge']['rank']
    data.append(rows['items']);base.append(standard['items'])
arms=('correct_add','correct_ridge','wrong_add','wrong_ridge','actual_ridge')
n=sum(included);rng=np.random.default_rng(160608)
closed_draw=rng.integers(0,n,(10000,n));all_draw=rng.integers(0,128,(10000,128))
def comparison(a,b,draw):
    d=a-b;cs=np.quantile(d.mean(0)[draw].mean(1),[.0125,.025,.975,.9875])
    return dict(difference=float(d.mean()),by_seed=d.mean(1).tolist(),ci975=[float(cs[0]),float(cs[3])],ci95=cs[1:3].tolist())
closed={};gen={};gains={}
for arm in arms:
    closed[arm]=np.array([[float(x['closed'][arm]['hit']) for x in seq if x['included']] for seq in data])
for arm in (*arms,'frozen_E','standard'):
    gen[arm]={}
    for metric in ('f1','em'):
        if arm=='standard':mat=[[x[metric] for x in seq] for seq in base]
        elif arm=='frozen_E':mat=[[x['source_'+metric] for x in seq] for seq in data]
        else:mat=[[x['branches'][arm][metric] for x in seq] for seq in data]
        gen[arm][metric]=np.array(mat)
    d=gen['correct_ridge']['em']-gen[arm]['em'] if 'correct_ridge' in gen else None
    if d is not None:gains[arm]={'fixed':(d>0).sum(1).tolist(),'lost':(d<0).sum(1).tolist()}
ctests={arm:comparison(closed['correct_ridge'],v,closed_draw) for arm,v in closed.items()}
gtests={arm:{m:comparison(gen['correct_ridge'][m],v[m],all_draw) for m in ('em','f1')} for arm,v in gen.items()}
has=lambda t,ci:min(t['by_seed'])>0 and t[ci][0]>0
address=all(has(ctests[arm],'ci975') for arm in ('wrong_ridge','actual_ridge'))
lm=all(has(gtests[arm][m],'ci95') for arm in ('standard','frozen_E','wrong_ridge') for m in ('em','f1'))
summary=dict(sha=SHA,rows_sha256=hashes,fit_questions=len(train_ids),fit_rate=len(train_ids)/256,
             dev_questions=128,dev_with_gold_source=n,address_criterion=address,lm_criterion=lm,
             closed={a:float(v.mean()) for a,v in closed.items()},closed_tests=ctests,
             gen={a:{m:float(k.mean()) for m,k in v.items()} for a,v in gen.items()},gen_tests=gtests,em_changes=gains)
dest=out/('paired_'+SHA[:8]+'.json');temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(dest)
print(dest,address,lm,flush=True)
