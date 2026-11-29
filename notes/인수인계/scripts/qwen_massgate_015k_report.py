"""Jointly resample question IDs for the two prespecified Kgate contrasts."""
from pathlib import Path
import json
import statistics
import numpy as np

OUT=Path('results/sft_0.15_Kgate')
SHA='261e4b5e01a0c2f83c2a71e782ef88f56014208275cc95179066264b82246dcb'
def report():
    out=dict(sha=SHA,rows={},relative_mass_error={},contrasts={})
    f1={};signatures={}
    for arm in ('plain','sink','sink_value'):
        masses=sorted((OUT/arm).glob('mass_error_*_'+SHA[:8]+'.json'))
        if masses:
            mass=json.loads(masses[0].read_bytes())
            assert mass['notebook_sha']==SHA and mass['layout']==arm
            out['relative_mass_error'][arm]=dict(mean_absolute_probability_error=statistics.mean(v['mae'] for v in mass['layers'].values()),layers=mass['layers'])
        for seed in (0,1):
            p=OUT/arm/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
            if not p.exists():continue
            r=json.loads(p.read_bytes())
            assert (r['notebook_sha'],r['layout'],r['steps'],r['seed'],r['trainable'])==(SHA,arm,64,seed,2523136)
            ids=[(q['id'],q['answer']) for q in r['items']]
            sig=([r[k] for k in ('train_manifest','weight_sha','dev_manifest','order_sha','total_train_tokens','train_answer_tokens')],ids)
            assert signatures.setdefault(seed,sig)==sig and len(ids)==128
            f1[arm,seed]=np.array([q['f1'] for q in r['items']])
            out['rows'][f'{arm}/{seed}']=dict(f1_128=r['f1'],f1_112=float(f1[arm,seed][16:].mean()),em_128=r['em'],bpb_128=r['bpb'],reserved_gib=r['reserved_gib'])
    for a,b in [('sink','plain'),('sink_value','sink')]:
        if not all((arm,s) in f1 for arm in (a,b) for s in (0,1)):continue
        d=np.stack([f1[a,s][16:]-f1[b,s][16:] for s in (0,1)])
        draws=np.random.default_rng(150111).integers(0,112,(10000,112))
        ci=np.quantile(d[:,draws].mean((0,2)),[.0125,.9875])
        out['contrasts'][f'{a}-{b}']=dict(n=112,seed_gains=d.mean(1).tolist(),ci975=ci.tolist(),passed=bool(min(d.mean(1))>0 and ci[0]>0))
    return out

if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,indent=2))
