"""Decide the preregistered native-Qwen GDN state-edit and reread comparisons."""
from pathlib import Path
import json
import numpy as np
from qwen_capacity_sft_report import atomic, paired, sha

ROOT = Path('results/sft_0.16_F')
PARENT = Path('results/sft_0.15_C/standard')
SHA = '8e8a443e2c133a68af0341ff807b782b3a962f20ed1b52b81b5e7a81d82df972'
BASE = '6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f'
ARMS = ('tied_one','tied_two','split_one','split_two')
METRICS = ('f1','em','bpb')
PRIMARY = ('standard','split_one','tied_two')


def report():
    metrics, sources, sign = {}, {}, {}
    identifiers = None
    for arm in ('standard', *ARMS):
        for seed in (0,1):
            if arm == 'standard':
                folder,name,digest = PARENT,'all_lora',BASE
            else:
                folder,name,digest = ROOT/arm,arm,SHA
            path = folder/f'{name}_s{seed}_e00f3ace_{digest[:8]}.json'
            record=json.loads(path.read_bytes())
            assert record['notebook_sha']==digest and record['seed']==seed and record['row']==name and record['steps']==64
            signature=tuple(record[k] for k in ('stage1_sha','stage1_order','stage1_tokens','stage1_result_sha','order_sha','weight_sha','revision','train_manifest','dev_manifest','total_train_tokens','train_answer_tokens','gpu'))
            assert sign.setdefault(seed,signature)==signature and record['total_train_tokens']==36587
            if arm!='standard':
                assert record['trainable']==record['grad_params']==2707728 and record['native_state_bytes']>0
                assert record['extra_recurrent_state_bytes']==0 and record['modified_kernel_calls']>0
            sources[f'{arm}/{seed}']=dict(path=str(path),sha256=sha(path),whole_step_s=record['step_time_s'],reserved=record['reserved_gib'])
            modes={'items':arm}
            if arm=='split_two':
                modes.update({f'items_{override}':f'frozen_{override}' for override in ('split_one','tied_two','off')})
            for field,label in modes.items():
                items=record[field]
                ids=[(x['id'],x['answer'],x['answer_bytes']) for x in items]
                assert len({x[0] for x in ids})==128 and (identifiers is None or ids==identifiers)
                identifiers=ids
                metrics[label,seed]=np.array([[x[k] for k in METRICS] for x in items])
    labels=['standard',*ARMS,'frozen_split_one','frozen_tied_two','frozen_off']
    arrays={label:np.stack([metrics[label,s] for s in (0,1)]) for label in labels}
    draws=np.random.default_rng(160601).integers(0,128,(10000,128))
    tests={}
    for ref in labels:
        if ref=='split_two':
            continue
        data=arrays['split_two']
        base=arrays[ref]
        level=.05/3 if ref in PRIMARY else .05
        entry={}
        for i,key in enumerate(METRICS):
            x,y=data[:,:,i],base[:,:,i]
            value=paired(x,y,lower=key=='bpb')
            diff=(x-y)*(-1 if key=='bpb' else 1)
            ci=np.quantile(diff[:,draws].mean((0,2)),[level/2,1-level/2])
            value.update(decision_interval=ci.tolist(),coverage=1-level,pass_preregistered=bool(min(diff.mean(1))>0 and ci[0]>0))
            entry[key]=value
        delta=data[:,:,1]-base[:,:,1]
        entry['em_transitions']=[dict(fixed=int((v>0).sum()),lost=int((v<0).sum())) for v in delta]
        tests['split_two-vs-'+ref]=entry
    effect=((arrays['split_two']-arrays['split_one'])-(arrays['tied_two']-arrays['tied_one']))[:,:,0]
    summary={arm:dict(zip(METRICS,arrays[arm].mean((0,1)).tolist())) for arm in labels}
    atomic(ROOT/'paired.json',dict(sha=SHA,sources=sources,comparisons=tests,means=summary,primary=list(PRIMARY),
            accepted=all(tests['split_two-vs-'+ref]['f1']['pass_preregistered'] for ref in PRIMARY),
            secondary_f1_interaction=dict(mean=float(effect.mean()),per_seed=effect.mean(1).tolist(),
                                          ci95=np.quantile(effect[:,draws].mean((0,2)),[.025,.975]).tolist())))


if __name__=='__main__':
    report()
