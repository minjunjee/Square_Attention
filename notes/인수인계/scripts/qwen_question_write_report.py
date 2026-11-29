"""Pair complete ten-passage Hotpot answers for the native and query-conditioned writes."""
import json
from pathlib import Path
import numpy as np
from qwen_capacity_sft_report import atomic,paired,sha

DIGEST='89d34ba4f82f533f92a91122b099e4f6d6e882fbf219aa2d11220b393b9a0466'
OUT=Path('results/sft_0.16_G')
ARMS=('standard','aligned_one','aligned_two','rotated_two')


def report():
    frozen=json.loads((OUT/f'inputs_{DIGEST[:8]}.json').read_bytes())
    ids=[(x['id'],x['gold']) for x in frozen['dev']]
    assert len(ids)==len(set(x[0] for x in ids))==256
    arrays={};signature={};sources={};means={}
    for arm in ARMS:
        members=[]
        for seed in (0,1):
            path=OUT/arm/f'{arm}_s{seed}_e00f3ace_{DIGEST[:8]}.json'
            r=json.loads(path.read_bytes())
            assert (r['notebook_sha'],r['seed'],r['row'],r['steps'])==(DIGEST,seed,arm,64)
            assert (r['train_manifest'],r['dev_manifest'])==(frozen['train_sha'],frozen['dev_sha'])
            key=tuple(r[k] for k in ('stage1_sha','stage1_result_sha','order_sha','weight_sha','revision','total_train_tokens','train_answer_tokens','gpu'))
            assert signature.setdefault(seed,key)==key
            assert [(v['id'],v['answer']) for v in r['items']]==ids
            assert r['trainable']==r['grad_params']==2705664+(0 if arm=='standard' else 32)
            sources[f'{arm}/{seed}']=dict(path=str(path),sha256=sha(path),whole_step_s=r['step_time_s'],reserved=r['reserved_gib'],
                                          training_tokens=r['total_train_tokens'],anchor_bytes=r['extra_state_bytes'])
            members.append([[v[k] for k in ('f1','em','bpb')] for v in r['items']])
        arrays[arm]=np.array(members)
        means[arm]=dict(zip(('f1','em','bpb'),arrays[arm].mean((0,1)).tolist()))
    draws=np.random.default_rng(160701).integers(0,len(ids),(10000,len(ids)))
    tests={}
    for ref in ('standard','aligned_one','rotated_two'):
        x=arrays['aligned_two'];y=arrays[ref];metrics={}
        for i,key in enumerate(('f1','em','bpb')):
            data=paired(x[:,:,i],y[:,:,i],lower=key=='bpb')
            diff=(x[:,:,i]-y[:,:,i])*(-1 if key=='bpb' else 1)
            ci=np.quantile(diff[:,draws].mean((0,2)),[.05/6,1-.05/6])
            data.update(decision_interval=ci.tolist(),coverage=1-.05/3,pass_preregistered=bool(min(diff.mean(1))>0 and ci[0]>0))
            metrics[key]=data
        delta=x[:,:,1]-y[:,:,1]
        metrics['em_transitions']=[dict(fixed=int((v>0).sum()),lost=int((v<0).sum())) for v in delta]
        tests['aligned_two-vs-'+ref]=metrics
    atomic(OUT/'paired.json',dict(sha=DIGEST,sources=sources,means=means,comparisons=tests,accepted=all(x['f1']['pass_preregistered'] for x in tests.values()),
                                 dataset_counts=frozen['counts'],train_sha=frozen['train_sha'],dev_sha=frozen['dev_sha']))


if __name__=='__main__':
    report()
