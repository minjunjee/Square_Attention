"""Run the two predeclared natural-document memory localization tests."""
from pathlib import Path
from statistics import mean
import hashlib
import json
import os
import time
import numpy as np

sha='7333684c4f9372ef626b0f4938ac096b653ba6d048aea6c33171c20a18b4a868'
assert hashlib.sha256(next(Path('code/0.16').glob('0.16_Eread *.ipynb')).read_bytes()).hexdigest()==sha
root=Path('results/state_0.16_Eread')
paths=[root/f'rows_two_{s}_{sha[:8]}.json' for s in (0,1)]
if os.uname().nodename=='aiclass':
    while not all(p.is_file() for p in paths):time.sleep(8)
data=[]
all_ids=None
for seed,path in enumerate(paths):
    r=json.loads(path.read_bytes())
    assert r['sha']==sha and r['mode']=='train' and r['seed']==seed and len(r['items'])==128
    ids=[(x['id'],x['target'],x['gold_occurrences']) for x in r['items']]
    if all_ids is not None:assert ids==all_ids
    all_ids=ids
    assert all(x['same_raw'] for x in r['items'])
    data.append([x for x in r['items'] if x['gold_occurrences']])
eligible=len(data[0])
assert eligible>0 and len(data[1])==eligible
arms=('actual_two','actual_one','oracle_add','wrong_add','oracle_ridge','actual_ridge','single_write')
summary={}
arrays={}
for arm in arms:
    xs=[[x['scores'][arm] for x in row] for row in data]
    hits=np.array([[v['hit'] for v in s] for s in xs],dtype=float)
    arrays[arm]=hits
    summary[arm]=dict(accuracy=float(hits.mean()),by_seed=hits.mean(1).tolist(),
                      mean_rank=mean(v['rank'] for s in xs for v in s),cosine=mean(v['cos'] for s in xs for v in s))
draws=np.random.default_rng(160605).integers(0,eligible,(10000,eligible))
compare={}
for a,b in [('oracle_add','actual_two'),('oracle_ridge','oracle_add'),('actual_ridge','actual_two'),('oracle_add','wrong_add'),('actual_two','actual_one')]:
    delta=arrays[a]-arrays[b]
    ci=np.quantile(delta.mean(0)[draws].mean(1),[.0125,.9875])
    compare[a+'-vs-'+b]=dict(mean=float(delta.mean()),by_seed=delta.mean(1).tolist(),
                               ci975=ci.tolist(),positive=bool(delta.mean(1).min()>0 and ci[0]>0))
report=dict(sha=sha,source_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],n=128,eligible=eligible,
            original_replayed=256,mean_vocabulary=mean(x['unique'] for x in data[0]),closed=summary,comparisons=compare,
            lm_first=mean(x['lm_first_correct'] for row in data for x in row),lm_f1=mean(x['native_f1'] for row in data for x in row))
p=root/f'paired_{sha[:8]}.json'
tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(p)
print(p,[compare[k]['positive'] for k in ('oracle_add-vs-actual_two','oracle_ridge-vs-oracle_add')],flush=True)
