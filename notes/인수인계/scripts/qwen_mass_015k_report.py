"""Paired, fixed-question comparisons for the registered 0.15_K decision."""
from pathlib import Path
import json
import math
import numpy as np

ROOT=Path('results')
SHA='7a5c35b2e5bae3b9ad93b062433bf1bc4c0ba5c8e8a6484cca3f92f89bab7e15'
LOCAL='9381ff4488f2877ee5f7bc394a7334899d8cfefcb8438ded90bd0ba987d11f5a'
OUT=ROOT/'sft_0.15_K'

def report():
    result={'sha':SHA,'metrics':{},'contrasts':{}}
    rows={};signatures={}
    frozen=sorted(OUT.glob('*/frozen_*_'+SHA[:8]+'.json'))
    if frozen:
        d=json.loads(frozen[0].read_bytes())
        assert d['notebook_sha']==SHA
        nll=d['mean_answer_nll']
        result['frozen']={'n':len(d['ids']),'interpretable':nll['interpretable'],
                          'max_reconstruction_error':nll['max_reconstruction_error'],
                          'relative_ppl_vs_original':{k:math.expm1(np.mean(np.array(v)-nll['original'])) for k,v in nll.items() if isinstance(v,list)},
                          'far_mass_by_layer':{k:float(np.mean([a['mass'] for a in v])) for k,v in d['diagnostics'].items()}}
    for arm in ('normalized','fixed','local'):
        folder=ROOT/'sft_0.15_E/local' if arm=='local' else OUT/arm
        digest=LOCAL if arm=='local' else SHA
        for seed in (0,1):
            p=folder/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json'
            if not p.exists():continue
            r=json.loads(p.read_bytes())
            assert (r['notebook_sha'],r['layout'],r['steps'],r['seed'],r['trainable'])==(digest,arm,64,seed,2523136)
            sig=[r[k] for k in ('order_sha','weight_sha','train_manifest','dev_manifest','total_train_tokens','train_answer_tokens')]
            sig.append([(a['id'],a['answer']) for a in r['items']])
            assert len(sig[-1])==128 and signatures.setdefault(seed,sig)==sig
            rows[arm,seed]=np.array([a['f1'] for a in r['items']])
            result['metrics'][f'{arm}/{seed}']={k:r[k] for k in ('f1','em','bpb','step_time_s','reserved_gib')}
    for other in ('fixed','local'):
        if not all((arm,seed) in rows for arm in ('normalized',other) for seed in (0,1)):continue
        dif=np.stack([rows['normalized',s]-rows[other,s] for s in (0,1)])
        draws=np.random.default_rng(150110).integers(0,128,(10000,128))
        ci=np.quantile(dif[:,draws].mean((0,2)),[.0125,.9875])
        result['contrasts'][other]=dict(seed_gains=dif.mean(1).tolist(),ci975=ci.tolist(),passed=bool(min(dif.mean(1))>0 and ci[0]>0))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    report()
