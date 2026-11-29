"""Paired generated answers with ordinary attention restored after a matched SFT intervention."""
import hashlib
import json
import numpy as np
from pathlib import Path

SHA='dce58396597c550fc4b343cf93aa0a70f457ed39bae440ceca0a54e8372121af'
ROOT=Path('results')
OUT=ROOT/'sft_0.17_D'
METHODS=('standard','aligned_one','aligned_two')

def summarize():
    prev=ROOT/'sft_0.16_G/paired.json'
    original=json.loads(prev.read_bytes())
    refs={};sources={};scores={};visits={}
    segments=json.loads((OUT/f'segments_{SHA[:8]}.json').read_bytes())
    assert len(set(segments['masked']))==128
    for group,method in [('new',m) for m in METHODS]+[('new','frozen_one')]+[('before',m) for m in METHODS]:
        seed_rows=[]
        for seed in (0,1):
            arm='aligned_two' if method=='frozen_one' else method
            f=OUT/arm/f'{arm}_s{seed}_e00f3ace_{SHA[:8]}.json' if group=='new' else Path(original['sources'][f'{arm}/{seed}']['path'])
            blob=f.read_bytes();digest=hashlib.sha256(blob).hexdigest();d=json.loads(blob)
            assert d['row']==arm and d['train_manifest']==segments['train_sha'] and d['dev_manifest']==segments['dev_sha']
            assert d['total_train_tokens']==312097 and d['steps']==64
            sig=(d['order_sha'],d['stage1_sha'],d['stage1_result_sha'],d['weight_sha'],d['revision'])
            assert refs.setdefault(seed,sig)==sig
            if group=='before':assert original['sources'][f'{arm}/{seed}']['sha256']==digest
            else:
                assert d['notebook_sha']==SHA and d['mask_delta']>0
                assert len(set(d['masked_calls_per_full_layer']))==1 and len(d['restricted_bpb'])==64
                visits[f'{method}/{seed}']=dict(restricted_bpb=float(np.mean([z['bpb'] for z in d['restricted_bpb']])),
                                                 step_s=d['step_time_s'],peak=d['reserved_gib'],mask_visits=d['masked_calls_per_full_layer'])
            items=d['items_frozen_one'] if method=='frozen_one' else d['items']
            assert len(items)==256
            signature=tuple((x['id'],x['answer']) for x in items)
            assert refs.setdefault('items',signature)==signature
            seed_rows.append([[x[k] for k in ('f1','em','bpb')] for x in items])
            sources[f'{group}/{method}/{seed}']=dict(path=str(f),sha=digest)
        scores[group+'/'+method]=np.asarray(seed_rows)
    draws=np.random.default_rng(170401).integers(0,256,(10000,256))
    comparisons={}
    for key in ('new/standard','new/aligned_one','before/standard','new/frozen_one'):
        x=scores['new/aligned_two'];y=scores[key];metrics={}
        for i,label in enumerate(('f1','em','bpb')):
            delta=(x[:,:,i]-y[:,:,i])*(-1 if label=='bpb' else 1)
            ci=np.quantile(delta[:,draws].mean((0,2)),[.05/8,1-.05/8])
            metrics[label]=dict(candidate=float(x[:,:,i].mean()),reference=float(y[:,:,i].mean()),relative_percent=float(100*delta.mean()/y[:,:,i].mean()),per_seed=delta.mean(1).tolist(),interval=ci.tolist(),passed=bool(min(delta.mean(1))>0 and ci[0]>0))
        metrics['em_transitions']=[dict(fixed=int((v>0).sum()),lost=int((v<0).sum())) for v in x[:,:,1]-y[:,:,1]]
        comparisons[key]=metrics
    interaction=(scores['new/aligned_two']-scores['new/aligned_one']-scores['before/aligned_two']+scores['before/aligned_one'])[:,:,0]
    extra=dict(mean=float(interaction.mean()),per_seed=interaction.mean(1).tolist(),ci95=np.quantile(interaction[:,draws].mean((0,2)),[.025,.975]).tolist())
    obj=dict(sha=SHA,sources=sources,means={k:v.mean((0,1)).tolist() for k,v in scores.items()},comparisons=comparisons,interaction=extra,secondary=visits,accepted=all(d['f1']['passed'] for d in comparisons.values()))
    temp=OUT/'paired.tmp';temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(OUT/'paired.json')

if __name__=='__main__':summarize()
