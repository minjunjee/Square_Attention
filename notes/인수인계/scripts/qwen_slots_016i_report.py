"""Compare finite lexical slots against exact same training manifest and answer/SFT baselines."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SHA='8076de3bafc6074f0bcf8ebe0902772721858dcb3fa8e018d8ba699e7b37f28e'
STD='6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename=='aiclass'
assert hashlib.sha256(next(Path('code/0.16').glob('0.16_I *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/sft_0.16_I')
all_rows={};sources={};costs={};reference=None
for seed in (0,1):
    signature=None
    for arm in ('rare','recent','swapped','one','standard'):
        path=(Path('results/sft_0.15_C/standard')/f'all_lora_s{seed}_e00f3ace_{STD[:8]}.json' if arm=='standard'
              else out/arm/f'{arm}_s{seed}_e00f3ace_{SHA[:8]}.json')
        raw=path.read_bytes();r=json.loads(raw)
        assert r['seed']==seed and r['steps']==64 and r['notebook_sha']==(STD if arm=='standard' else SHA)
        sig=tuple(r[k] for k in ('train_manifest','dev_manifest','stage1_sha','order_sha','total_train_tokens','weight_sha'))
        assert sig[4]==36587 and (signature is None or sig==signature);signature=sig
        ids=[(x['id'],x['answer'],x['answer_bytes']) for x in r['items']]
        if reference is None:reference=ids
        assert reference==ids and len(set(ids))==128
        sources[f'{arm}_{seed}']={'path':str(path),'sha':hashlib.sha256(raw).hexdigest()}
        costs[f'{arm}_{seed}']={k:r.get(k) for k in ('step_time_s','reserved_gib','trainable','extra_params','slot_capacity','state_tensor_bytes','eviction_parity')}
        all_rows[arm,seed]=r['items']
        if arm=='rare':
            for flag in ('one','off'):
                opt=r['items_'+flag]
                assert [(x['id'],x['answer'],x['answer_bytes']) for x in opt]==reference
                all_rows['frozen_'+flag,seed]=opt
        if arm!='standard':
            assert r['eviction_parity']==16 and r['extra_params']==1089 and r['state_tensor_bytes']==4608
    # Use public tokenizer-exact, official one-occurrence inclusion and standard first-token answers from Eread.
    eread=json.loads(Path(f'results/state_0.16_Eread/rows_two_{seed}_7333684c.json').read_bytes())
    assert [x['id'] for x in eread['items']]==[x[0] for x in reference]
    first=json.loads(Path(f'results/copy_read_0.15_L/all_lora_s{seed}_e00f3ace_f182e378.json').read_bytes())
    assert first['source_sha']==STD and first['seed']==seed
    for std,old,e in zip(all_rows['standard',seed],first['items'],eread['items']):
        assert std['id']==old['id']==e['id'] and std['prediction']==old['arms']['standard']['pred']
        std['first_hit']=old['arms']['standard']['first']==e['target']
    occ=[x['gold_occurrences'] for x in eread['items']]
    assert sum(n==1 for n in occ)==56
    for arm in ('rare','recent','swapped','one','frozen_one','frozen_off'):
        assert [x['gold_occurrences'] for x in all_rows[arm,seed]]==occ

rng=np.random.default_rng(160901)
d=rng.integers(0,128,(10000,128))
scores={};effects={};single={};change={}
for arm in ('rare','recent','swapped','one','standard','frozen_off','frozen_one'):
    scores[arm]={};effects[arm]={};single[arm]={};change[arm]={}
    for key in ('f1','em','bpb'):
        get=lambda name:np.array([[x[key] for x in all_rows[name,s]] for s in (0,1)])
        cand=get('rare');base=get(arm);diff=cand-base
        q=np.quantile(diff.mean(0)[d].mean(1),[.00625,.0125,.025,.975,.9875,.99375])
        scores[arm][key]=dict(mean=float(base.mean()),by_seed=base.mean(1).tolist())
        effects[arm][key]=dict(mean=float(diff.mean()),by_seed=diff.mean(1).tolist(),
                              ci9875=[float(q[0]),float(q[-1])],ci975=[float(q[1]),float(q[-2])],ci95=q[2:4].tolist())
    for s in (0,1):
        cand=all_rows['rare',s];base=all_rows[arm,s]
        change[arm][s]=dict(changed=sum(a['prediction']!=b['prediction'] for a,b in zip(cand,base)),
                            em_gain=sum(a['em']>b['em'] for a,b in zip(cand,base)),em_loss=sum(a['em']<b['em'] for a,b in zip(cand,base)))
        sub=[x for x,a in zip(base,cand) if a['gold_occurrences']==1]
        single[arm][s]=dict(n=len(sub),**{k:sum(x[k] for x in sub) for k in ('document_retained','token_available','pointer_hit','first_hit','em','f1') if k in sub[0]})
def passes(arm,ci):
    x=effects[arm]['f1']
    return min(x['by_seed'])>0 and x[ci][0]>0
summary=dict(sha=SHA,training_rows=8,questions=128,overall_adopt=all(passes(a,'ci9875') for a in ('standard','recent','swapped','one')),
             frozen_two_vs_one=passes('frozen_one','ci975'),frozen_pointer_vs_off=passes('frozen_off','ci975'),
             scores=scores,effects=effects,single_occurrence_sums=single,transitions=change,costs=costs,sources=sources)
dest=out/('paired_'+SHA[:8]+'.json');temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(dest)
print(dest,summary['overall_adopt'],summary['frozen_two_vs_one'],summary['frozen_pointer_vs_off'])
