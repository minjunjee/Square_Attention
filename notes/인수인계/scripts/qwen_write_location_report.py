"""Compare a fixed write-strength increase on real support with a token-matched distractor."""
import hashlib
import json
from pathlib import Path

import numpy as np

SHA = 'b3a9aa989db82fda550fae6b3e9e8ea9d6a1c86afbbe200d84a599ef389e1220'
OUT = Path('results/route_0.16_Groute')
ARMS = ('original','support','distractor')


def report():
    counts = json.loads((OUT/'spans.json').read_bytes())
    assert counts['sha'] == SHA
    sources, scores = {}, {}
    reference, checkpoints = None, {}
    for arm in ARMS:
        seeds = []
        for seed in (0,1):
            path = OUT / arm / f'rows_s{seed}_{SHA[:8]}.json'
            raw = path.read_bytes()
            d = json.loads(raw)
            assert (d['sha'],d['seed'],d['route'],d['phase']) == (SHA,seed,arm,'train')
            assert d['dev_sha'] == counts['dev_sha']
            identity = (d['checkpoint_sha'],d['source_sha'],d['mask_sha'])
            assert checkpoints.setdefault(seed,identity) == identity
            rows = d['items']
            signature = [(r['id'],r['answer']) for r in rows]
            reference = signature if reference is None else reference
            assert signature == reference and len(set(k for k,_ in signature)) == 256
            sources[f'{arm}/{seed}'] = dict(path=str(path),sha=hashlib.sha256(raw).hexdigest(),checkpoint=d['checkpoint_sha'])
            seeds.append([[r[k] for k in ('f1','em','bpb')] for r in rows])
        scores[arm]=np.asarray(seeds)
    draws=np.random.default_rng(160718).integers(0,256,(10000,256))
    tests={}
    for comparison in ('original','distractor'):
        ref=scores[comparison]
        cand=scores['support']
        diff=cand-ref
        values={}
        for i,metric in enumerate(('f1','em','bpb')):
            sign=-1 if metric=='bpb' else 1
            change=sign*diff[:,:,i]
            interval=np.quantile(change[:,draws].mean(axis=(0,2)),[0.0125,0.9875])
            values[metric]=dict(candidate=float(cand[:,:,i].mean()),reference=float(ref[:,:,i].mean()),
                                relative_percent=float(100*change.mean()/ref[:,:,i].mean()),per_seed=change.mean(1).tolist(),
                                ci975=interval.tolist(),passed=bool((change.mean(1)>0).all() and interval[0]>0))
        values['em_transitions']=[dict(fixed=int((v>0).sum()),lost=int((v<0).sum())) for v in diff[:,:,1]]
        tests[comparison]=values
    pool=counts['masks'].values()
    result=dict(sha=SHA,sources=sources,comparisons=tests,accepted=all(t['f1']['passed'] for t in tests.values()),
                intervention_tokens=sum(len(row['support']) for row in pool),available_support_tokens=sum(row['all_support_tokens'] for row in pool))
    tmp=OUT/'paired.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(OUT/'paired.json')


if __name__=='__main__':
    report()
