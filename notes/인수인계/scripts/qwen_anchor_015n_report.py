"""Fixed two-seed, question-paired comparisons for Native, Once, Twice and Reverse."""
from pathlib import Path
import hashlib
import json
import numpy as np

SHA='596fd6bfa611dc9ff15614e40ffdbc21419beec5f85fccd680cd25edf4acf536'
BASE='39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
OUT=Path('results/sft_0.15_N')

def report():
    result=dict(sha=SHA,rows={},contrasts={},probes={});values={};signatures={}
    for arm in ('native','once','twice','reverse','standard'):
        folder=Path('results/sft_0.11_I') if arm=='standard' else OUT/arm
        digest=BASE if arm=='standard' else SHA
        probes=list(folder.glob('probe_all_lora_*.json')) if arm!='standard' else []
        for p in probes:
            r=json.loads(p.read_bytes())
            if r.get('notebook_sha')==SHA:
                layers=r['initial_test']['layer_cache']
                result['probes'][arm]=dict(peak_gib=r['reserved_gib'],step_s=r['step_time_s'],maximum_cache_bytes=max(x['cache_bytes'] for x in layers.values()),max_cache_relative=max(x['relative_rms'] for x in layers.values()),max_independent_relative=max(x.get('independent_max_relative',0) for x in layers.values()))
        for seed in (0,1):
            p=folder/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json'
            if not p.exists():continue
            r=json.loads(p.read_bytes())
            assert (r['notebook_sha'],r['seed'],r['steps'],r['trainable'])==(digest,seed,64,2523136)
            if arm!='standard':assert r['layout']==arm
            sig=[r[k] for k in ('order_sha','train_manifest','dev_manifest','weight_sha','total_train_tokens','train_answer_tokens')]
            sig.append([(x['id'],x['answer']) for x in r['items']])
            assert len(sig[-1])==128 and signatures.setdefault(seed,sig)==sig
            values[arm,seed]=np.array([x['f1'] for x in r['items']])
            result['rows'][f'{arm}/{seed}']=dict(f1_112=values[arm,seed][16:].mean(),f1_128=r['f1'],em_128=r['em'],bpb_128=r['bpb'],step_s=r['step_time_s'],peak_gib=r['reserved_gib'],source_sha=hashlib.sha256(p.read_bytes()).hexdigest())
    for other in ('native','once','reverse','standard'):
        if not all((a,s) in values for a in ('twice',other) for s in (0,1)):continue
        sl=slice(16,None) if other!='standard' else slice(None)
        diff=np.stack([(values['twice',s]-values[other,s])[sl] for s in (0,1)])
        size=diff.shape[1];draws=np.random.default_rng(150114).integers(0,size,(10000,size))
        alpha=.05/3 if other!='standard' else .05
        ci=np.quantile(diff[:,draws].mean((0,2)),[alpha/2,1-alpha/2])
        result['contrasts'][other]=dict(n=size,coverage=1-alpha,seed_gains=diff.mean(1).tolist(),interval=ci.tolist(),passed=bool(min(diff.mean(1))>0 and ci[0]>0) if other!='standard' else None)
    return result
if __name__=='__main__':print(json.dumps(report(),ensure_ascii=False,indent=2))
