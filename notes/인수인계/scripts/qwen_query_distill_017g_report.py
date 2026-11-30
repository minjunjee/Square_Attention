"""Paired actual generated answers on all ten-paragraph HotpotQA inputs."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SHA='7c742fc33f8952fa19279b89889dd03eaf1312b5eaa8cff9e24f28a01316a821'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename=='aiclass'
assert hashlib.sha256(next(Path('code/0.17').glob('0.17_G *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/sft_0.17_G');all_rows={};sources={};costs={};reference=None
for seed in (0,1):
    signature=None;teacher_signature=None
    for arm in ('two','one','shuffled','native','standard'):
        p=out/arm/f'{arm}_s{seed}_e00f3ace_{SHA[:8]}.json'
        raw=p.read_bytes();r=json.loads(raw);assert (r['seed'],r['steps'],r['notebook_sha'])==(seed,64,SHA)
        sig=tuple(r[k] for k in ('train_manifest','dev_manifest','stage1_sha','order_sha','total_train_tokens','weight_sha'))
        assert sig[4]>36587 and (signature is None or sig==signature);signature=sig
        if arm!='standard':
            teacher=r['teacher_manifest'];assert teacher_signature is None or teacher==teacher_signature;teacher_signature=teacher
        ids=[(x['id'],x['answer'],x['answer_bytes']) for x in r['items']]
        if reference is None:reference=ids
        assert ids==reference and len(set(ids))==256
        sources[f'{arm}_{seed}']={'path':str(p),'sha':hashlib.sha256(raw).hexdigest()}
        costs[f'{arm}_{seed}']={k:r.get(k) for k in ('step_time_s','reserved_gib','trainable','extra_params','extra_recurrent_state_bytes','teacher_wall_s','teacher_bytes','teacher_prompt_tokens','timing','training_s_total')}
        all_rows[arm,seed]=r['items']
        if arm=='two':
            for flag in ('one','off'):
                seq=r['items_'+flag];assert [(x['id'],x['answer'],x['answer_bytes']) for x in seq]==ids
                all_rows['frozen_'+flag,seed]=seq

rng=np.random.default_rng(170707)
d=rng.integers(0,256,(10000,256))
scores={};effects={};single={};change={}
for arm in ('two','one','shuffled','native','standard','frozen_off','frozen_one'):
    scores[arm]={};effects[arm]={};single[arm]={};change[arm]={}
    for key in ('f1','em','bpb'):
        get=lambda name:np.array([[x[key] for x in all_rows[name,s]] for s in (0,1)])
        cand=get('two');base=get(arm);diff=cand-base
        q=np.quantile(diff.mean(0)[d].mean(1),[.00625,.0125,.025,.975,.9875,.99375])
        scores[arm][key]=dict(mean=float(base.mean()),by_seed=base.mean(1).tolist())
        effects[arm][key]=dict(mean=float(diff.mean()),by_seed=diff.mean(1).tolist(),
                              ci9875=[float(q[0]),float(q[-1])],ci975=[float(q[1]),float(q[-2])],ci95=q[2:4].tolist())
    for s in (0,1):
        cand=all_rows['two',s];base=all_rows[arm,s]
        change[arm][s]=dict(changed=sum(a['prediction']!=b['prediction'] for a,b in zip(cand,base)),
                            em_gain=sum(a['em']>b['em'] for a,b in zip(cand,base)),em_loss=sum(a['em']<b['em'] for a,b in zip(cand,base)))
def passes(arm,ci):
    x=effects[arm]['f1']
    return min(x['by_seed'])>0 and x[ci][0]>0
controls=('native','one','shuffled','standard')
summary=dict(sha=SHA,training_rows=10,questions=256,overall_adopt=all(passes(a,'ci9875') and effects[a]['em']['mean']>=0 for a in controls),
             frozen_two_vs_one=passes('frozen_one','ci975'),frozen_query_vs_off=passes('frozen_off','ci975'),
             scores=scores,effects=effects,transitions=change,costs=costs,sources=sources)
summary["adopt"]=summary["overall_adopt"] and summary["frozen_two_vs_one"] and summary["frozen_query_vs_off"]
dest=out/('paired_'+SHA[:8]+'.json');temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(dest)
print(dest,summary['overall_adopt'],summary['frozen_two_vs_one'],summary['frozen_query_vs_off'])
