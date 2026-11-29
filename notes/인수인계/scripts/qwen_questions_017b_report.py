"""Question-identity transfer, paired by combined evidence and direction."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SHA='53a6836ed5b4e3ca45b971bad50964d0b990f38fc721ffc245375b5fb2878edb'
TAG='0.17_B'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename=='aiclass'
assert hashlib.sha256(next(Path('code/0.17').glob(TAG+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/queries_0.17_B');all_groups=[];ids=None;manifest=None;sources={}
for seed in (0,1):
    p=out/f'rows_{seed}_{SHA[:8]}.json';raw=p.read_bytes();r=json.loads(raw)
    sources[seed]=dict(path=str(p),sha=hashlib.sha256(raw).hexdigest(),checkpoint=r['checkpoint'],reserved_gib=r['reserved_gib'])
    assert r['sha']==SHA and r['seed']==seed and r['mode']=='train' and len(r['items'])==r['eligible_pairs']>=24
    pairs=[tuple(x['id'] for x in g) for g in r['items']]
    assert len(set(x for pair in pairs for x in pair))==2*len(pairs)
    if ids is None:ids=pairs;manifest=r['manifest']
    assert ids==pairs and r['manifest']==manifest
    for group in r['items']:
        for i,q in enumerate(group):
            assert q['other_id']==group[1-i]['id'] and q['gold']!=q['other_gold']
            assert q['arms']['self']['raw']==q['arms']['native']['raw']
    all_groups.append(r['items'])
n=len(ids);draw=np.random.default_rng(170202).integers(0,n,(10000,n))
arms=('native','self','other_two','other_all','unrelated')
keys=('margin','em','f1','donor_em','donor_f1')
def observed(a,k):
    return np.array([[[q['arms'][a][k] for q in pair] for pair in groups] for groups in all_groups])
means={a:{k:observed(a,k).mean((1,2)).tolist() for k in keys} for a in arms}
def compare(a,b,k):
    delta=(observed(a,k)-observed(b,k)).mean(2)
    v=delta.mean(0)[draw].mean(1)
    return dict(by_seed=delta.mean(1).tolist(),difference=float(delta.mean()),ci975=np.quantile(v,[.0125,.9875]).tolist())
tests={a:{k:compare('other_all',a,k) for k in keys} for a in arms}
def check(k):
    return all(min(tests[a][k]['by_seed'])>0 and tests[a][k]['ci975'][0]>0 for a in ('self','unrelated'))
focus={};answers={}
for a in arms:
    answers[a]=[];focus[a]=[]
    for seq in all_groups:
        seq=sum(seq,[])
        ans=[q['arms'][a] for q in seq]
        answers[a].append(dict(changed=sum(q['arms']['native']['raw']!=v['raw'] for q,v in zip(seq,ans)),
                              changed_prediction=sum(q['arms']['native']['prediction']!=v['prediction'] for q,v in zip(seq,ans)),
                              switched_to_donor=sum(q['arms']['native']['donor_em']<v['donor_em'] for q,v in zip(seq,ans)),
                              switched_from_own=sum(q['arms']['native']['em']>v['em'] for q,v in zip(seq,ans))))
        m=[v for q in seq for v in q['routing'][a].values()]
        if m:focus[a].append({k:float(np.mean([v[k] for v in m])) for k in ('mass','before','after')})
result=dict(sha=SHA,manifest=manifest,pairs=n,directions=2*n,means=means,tests=tests,addresses_supported=check('margin'),
            donor_answers_supported=check('donor_f1'),document_probability=focus,answer_counts=answers,sources=sources)
dest=out/f'paired_{SHA[:8]}.json';t=dest.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2)+'\n');t.replace(dest)
print(dest,result['addresses_supported'],result['donor_answers_supported'])
