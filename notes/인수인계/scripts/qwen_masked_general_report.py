"""Pair both training seeds on matched original articles and official PIQA questions."""
from pathlib import Path
import hashlib
import json
import numpy as np

SHA='2edc02bdc89d1adffc3a2822bd6462f186753404b42a72c74b34245d9abdd3f4'
OUT=Path('results/general_0.17_D')
ARMS=('unmasked','native','once','twice')

def summarize(task):
    samples, metrics, sources = {}, {}, {}
    reference=None
    for arm in ARMS:
        for seed in (0,1):
            p=OUT/task/f'rows_{arm}_s{seed}_{SHA[:8]}.json'
            blob=p.read_bytes();r=json.loads(blob)
            assert r['sha']==SHA and r['identity'][-3:]==[arm,seed,task] and len(r['anchors'])==2
            if task=='wikitext':
                docs=r['documents'];manifest=r['document_manifest']
                assert len(docs) == 60 and r['n_targets'] == sum(d['count'] for d in docs) == 261302
                assert len(docs)==len(manifest) and all((d['start_row'],d['title'],d['token_sha'],d['count'])==(i,t,h,n-1) for d,(i,t,h,n) in zip(docs,manifest))
                a=np.array([[d['nll_sum'],d['correct'],d['count']] for d in docs])
                metrics[f'{arm}/s{seed}']={k:r[k] for k in ('n_targets','mean_nll','ppl','token_accuracy')}
            else:
                v=r['official'];manifest=v['items']
                assert v['n']==1838 and v['items_sha256']=='416d74b37729a8c41cb9b7036430228492e6e07f93eededaffa6a406bbf0e4e3'
                a=np.array([[d['acc_norm'],d['acc'],1] for d in v['samples']])
                metrics[f'{arm}/s{seed}']=v['metrics']
            if reference is None:reference=manifest
            assert manifest==reference
            samples[arm,seed]=a
            sources[f'{arm}/s{seed}']=dict(result_sha=hashlib.sha256(blob).hexdigest(),weights_sha=r['identity'][2],path=str(p))
    comps={}
    for ref in ('unmasked','native','once'):
        candidate=np.array([samples['twice',s] for s in (0,1)])
        baseline=np.array([samples[ref,s] for s in (0,1)])
        assert np.array_equal(candidate[:,:,2],baseline[:,:,2]) and np.array_equal(candidate[0,:,2],candidate[1,:,2])
        delta=candidate[:,:,:2]-baseline[:,:,:2]
        counts=candidate[0,:,2]
        by_seed=delta.sum(axis=1)/counts.sum()
        rng=np.random.default_rng(160606)
        avg=delta.mean(axis=0)
        draws=[]
        for batch in range(100):
            indices=rng.integers(0,len(counts),(200,len(counts)))
            draws.append(avg[indices].sum(axis=1)/counts[indices].sum(axis=1)[:,None])
        simulated=np.concatenate(draws,axis=0)
        fields=('mean_nll','token_accuracy') if task=='wikitext' else ('acc_norm','acc')
        for i,field in enumerate(fields):
            primary=(i==0)
            level=1-.05/6 if primary else .95
            ci=np.quantile(simulated[:,i],[(1-level)/2,(1+level)/2])
            direction=-1 if field=='mean_nll' else 1
            effect=by_seed[:,i]
            passed=bool(min(direction*effect)>0 and min(direction*ci)>0)
            comps[f'twice-minus-{ref}/{field}']=dict(primary=primary,seed_delta=effect.tolist(),mean_delta=float(effect.mean()),coverage=level,interval=ci.tolist(),passed=passed if primary else None)
    return dict(n_units=len(reference),metrics=metrics,comparisons=comps,sources=sources)

if __name__=='__main__':
    results={t:summarize(t) for t in ('wikitext','piqa')}
    qualified=all(v['passed'] for data in results.values() for v in data['comparisons'].values() if v['primary'])
    tmp=OUT/'paired.tmp'
    tmp.write_text(json.dumps(dict(sha=SHA,tasks=results,all_six_primary=qualified),indent=1)+'\n')
    tmp.replace(OUT/'paired.json')
    print('both primary',qualified)
