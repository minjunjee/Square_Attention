"""Paired native, attenuating, amplifying and basis-rotated reads of Qwen's own GDN memory."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE='5859ce722dd31419f69f3bcc11d5cc5b836721d9c506665a7586937edc208fa5'
SHA='f62b7085f8a935d52ef75d232c733740ff679967637587e38222cedbba8781a7'
OUT=Path('results/oblique_0.17_E')
METHODS=('standard','protect','neutral','rotated')


def read(task):
    arrays={};sources={}
    reference=None
    for method in METHODS:
        seeds=[]
        for seed in (0,1):
            tag=BASE if method=='standard' else SHA
            folder=Path('results/spectral_0.17_A') if method=='standard' else OUT
            path=folder/task/method/f'rows_s{seed}_{tag[:8]}.json'
            blob=path.read_bytes();d=json.loads(blob)
            assert (d['method'],d['task'],d['seed'],d['sha'],d['phase'])==(method,task,seed,tag,'train')
            rows=d['items']
            if task=='qa':
                keys=[(r['id'],r['answer']) for r in rows]
                data=[[r['f1'],r['em'],r['bpb']] for r in rows]
                assert len(rows)==256
            else:
                keys=[(r['id'],r['token_sha'],r['positions'],r['count']) for r in rows]
                data=[[r['nll'],r['correct'],r['count']] for r in rows]
                assert len(rows)==60 and sum(r['count'] for r in rows)>0
            reference=keys if reference is None else reference
            assert keys==reference and len(set(k[0] for k in keys))==len(rows)
            identity=(d['checkpoint_sha'],d['parent_sha'],d['dev_sha'])
            if method!='standard':assert identity==tuple(sources[f'standard/{seed}']['identity'])
            sources[f'{method}/{seed}']=dict(path=str(path),sha=hashlib.sha256(blob).hexdigest(),identity=identity)
            seeds.append(data)
        arrays[method]=np.asarray(seeds)
    return arrays,sources


def publish():
    qa,qs=read('qa');wiki,ws=read('wiki')
    for key in qs:assert qs[key]['identity']==ws[key]['identity']
    draws=np.random.default_rng(170101).integers(0,256,(10000,256))
    docs=np.random.default_rng(170102).integers(0,60,(10000,60))
    comparisons={};natural={}
    for ref in ('standard','neutral','rotated'):
        metrics={}
        for i,m in enumerate(('f1','em','bpb')):
            a=qa['protect'][:,:,i];b=qa[ref][:,:,i];delta=(a-b)*(-1 if m=='bpb' else 1)
            low,high=np.quantile(delta[:,draws].mean((0,2)),[.05/6,1-.05/6])
            metrics[m]=dict(candidate=float(a.mean()),reference=float(b.mean()),relative_percent=float(100*delta.mean()/b.mean()),
                            per_seed=delta.mean(1).tolist(),interval=[low,high],passed=bool((delta.mean(1)>0).all() and low>0))
        delta=qa['protect'][:,:,1]-qa[ref][:,:,1]
        metrics['em_transitions']=[dict(fixed=int((d>0).sum()),lost=int((d<0).sum())) for d in delta]
        comparisons[ref]=metrics
        x=wiki['protect'];y=wiki[ref]
        assert np.array_equal(x[:,:,2],y[:,:,2])
        count=x[:,:,2]
        per_seed=(y[:,:,0]-x[:,:,0]).sum(1)/count.sum(1)
        bootstrap=(y[:,:,0]-x[:,:,0])[:,docs].sum((0,2))/count[:,docs].sum((0,2))
        low,high=np.quantile(bootstrap,[.05/6,1-.05/6])
        rates=[float(z[:,:,1].sum()/z[:,:,2].sum()) for z in (x,y)]
        ppls=[math.exp(float(z[:,:,0].sum()/z[:,:,2].sum())) for z in (x,y)]
        natural[ref]=dict(candidate_ppl=ppls[0],reference_ppl=ppls[1],ppl_relative_improvement=100*(1-ppls[0]/ppls[1]),
                          token_accuracy=rates,accuracy_relative_improvement=100*(rates[0]/rates[1]-1),per_seed_nll_improvement=per_seed.tolist(),
                          document_interval=[low,high],passed=bool((per_seed>0).all() and low>0),targets_per_seed=int(count[0].sum()),eligible_documents=int((count[0]>0).sum()))
    result=dict(sha=SHA,qa_sources=qs,wiki_sources=ws,qa=comparisons,natural=natural,
                qa_gate=all(v['f1']['passed'] for v in comparisons.values()),wiki_gate=all(v['passed'] for v in natural.values()))
    tmp=OUT/'paired.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(OUT/'paired.json')


if __name__=='__main__':
    publish()
