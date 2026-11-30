"""Compare paired fact retrieval and composition for 0.16_A at fixed fitted weights."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

TAG = '0.16_Acapacity'
SHA = 'a6d22f8b969dff61dcda8a7ba5e2357d75e3b475c9cdee04d7379483c0d64d2e'
ARMS = ('standard','selected_one','selected_two')
LOADS = ('64','8','8_length_matched')
QUERIES = ('compose','last','first')
out = Path('results/capacity_'+TAG)
assert hashlib.sha256(next(Path('code/0.16').glob(TAG+' *.ipynb')).read_bytes()).hexdigest()==SHA
files = {(arm,seed):out/f'rows_{arm}_{seed}_{SHA[:8]}.json' for arm in ARMS for seed in (0,1)}
if os.uname().nodename=='aiclass':
    while not all(path.is_file() for path in files.values()):
        time.sleep(10)
frozen=json.loads((out/'frozen.json').read_bytes())
assert frozen['sha']==SHA and len(frozen['ids'])==64*2*len(LOADS)*len(QUERIES)
data={}
timing={}
closed={}
scope={}
for (arm,seed),path in files.items():
    row=json.loads(path.read_bytes())
    assert row['identity']==[SHA,row['identity'][1],frozen['token_and_gold_sha'],row['identity'][3],seed,arm] and row['mode']=='train'
    assert [x['id'] for x in row['items']]==frozen['ids']
    points={(x['load'],x['query'],x['graph'],x['variant']):x for x in row['items']}
    assert all(x['prompt_tokens']==points['8_length_matched',q,g,v]['prompt_tokens']
               for (load,q,g,v),x in points.items() if load=='64')
    for load in LOADS:
        for query in QUERIES:
            matrix=[[points[load,query,g,v] for v in (0,1)] for g in range(64)]
            restricted=[r['closed'] for pair in matrix for r in pair if r['closed'] is not None]
            if restricted:
                assert len(restricted)==128
                closed[arm,seed,load,query]={'acc':np.mean([v['closed'] for v in restricted]),'rank':np.mean([v['rank'] for v in restricted])}
            data[arm,seed,load,query]=np.asarray([[r['open_correct'] for r in pair] for pair in matrix],dtype=float)
            for g,pair in enumerate(matrix):
                for v,r in enumerate(pair):
                    k=(load,query,g,v)
                    assert scope.setdefault(k,(r['gold'],r['target'],r['prompt_tokens']))==(r['gold'],r['target'],r['prompt_tokens'])
    timing[f'{arm}/{seed}']={'reserved_gib':row['reserved_gib'],'input_tokens':sum(x['prompt_tokens'] for x in row['items']),
                 'emitted_tokens':sum(len(x['raw_ids']) for x in row['items']),'elapsed_s':sum(x['elapsed_s'] for x in row['items']),
                 'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

draws=np.random.default_rng(160216).integers(0,64,(10000,64))
stats={}
paired={}
accepted=True
for load in LOADS:
    for query in QUERIES:
        key=load+'/'+query
        stats[key]={}
        arrays={}
        for arm in ARMS:
            a=np.stack([data[arm,s,load,query] for s in (0,1)])
            arrays[arm]=a
            stats[key][arm]={'accuracy':float(a.mean()),'per_seed':a.mean((1,2)).tolist(),
                             'both_endpoints_correct':float(a.prod(2).mean())}
            if (arm,0,load,query) in closed:
                stats[key][arm]['closed_accuracy']=float(np.mean([closed[arm,s,load,query]['acc'] for s in (0,1)]))
                stats[key][arm]['closed_mean_rank']=float(np.mean([closed[arm,s,load,query]['rank'] for s in (0,1)]))
        for reference in ('standard','selected_one'):
            diff=arrays['selected_two']-arrays[reference]
            delta=diff.mean(2).mean(0)
            ci=np.quantile(delta[draws].mean(1),[.0125,.9875])
            by_seed=diff.mean((1,2))
            take=bool(np.min(by_seed)>0 and ci[0]>0)
            paired[key+'/'+reference]={'per_seed':by_seed.tolist(),'difference':float(diff.mean()),
                                      'ci975':ci.tolist(),'pass':take,
                                      'gained_per_seed':(diff>0).sum((1,2)).tolist(),'lost_per_seed':(diff<0).sum((1,2)).tolist()}
            if (load,query)==('64','compose'):accepted=accepted and take
for arm in ARMS:
    for load in LOADS:
        a=np.stack([data[arm,s,load,'first']*data[arm,s,load,'last'] for s in (0,1)])
        b=np.stack([data[arm,s,load,'compose'] for s in (0,1)])
        stats[load+'/compose'][arm]['both_edges_known']=int(a.sum())
        stats[load+'/compose'][arm]['compose_correct_when_edges_known']=int((a*b).sum())
result={'sha':SHA,'manifest':frozen['token_and_gold_sha'],'primary':'64/compose',
        'graph_clusters':64,'arms':list(ARMS),'accepted':accepted,'conditions':stats,'paired':paired,'cost':timing}
dest=out/('paired_'+SHA[:8]+'.json')
tmp=dest.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2)+'\n')
tmp.replace(dest)
print(dest,accepted,flush=True)
