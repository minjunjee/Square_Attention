"""Paired frozen/independently trained comparisons on previously unseen HotpotQA and full WikiText."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SHA='011e58631513183758af2cd877b4c5b75ae48016db61a83ad9797227424a316f'
OUT=Path('results/sft_0.20_A')
CONTROLS=('native','linear_two','pair_one','mismatch_two')
FROZEN=('frozen_one','frozen_off')
VIEWS={'frozen_one':'pair_one','frozen_off':'off'}

def paired_interval(delta,counts,coverage,draw_seed):
    """Resample the same independent question or document across both seeds and arms."""
    avg=delta.mean(axis=0)
    rng=np.random.default_rng(draw_seed)
    draws=[]
    for _ in range(100):
        idx=rng.integers(0,len(counts),(200,len(counts)))
        draws.extend(avg[idx].sum(axis=1)/counts[idx].sum(axis=1))
    return np.quantile(draws,[(1-coverage)/2,(1+coverage)/2]).tolist()

def publish():
    rows,metrics,costs,sources={},{},{},{}
    common_q=None
    common_w=None
    for seed in (0,1):
        signature=None
        for arm in ('pair_two',*CONTROLS):
            p=OUT/arm/f'{arm}_s{seed}_e00f3ace_{SHA[:8]}.json'
            blob=p.read_bytes();r=json.loads(blob)
            assert (r['notebook_sha'],r['row'],r['seed'],r['steps'],r['total_train_tokens'])==(SHA,arm,seed,64,312097)
            assert r['extra_params']==(0 if arm=='native' else 32832)
            sig=[r[k] for k in ('stage1_sha','stage1_result_sha','train_manifest','dev_manifest','order_sha','total_train_tokens','train_answer_tokens','standard_lora_initial_sha')]
            if signature is None:signature=sig
            assert sig==signature and r['extra_state_bytes']==0
            labels=[arm,*FROZEN] if arm=='pair_two' else [arm]
            key=f'{arm}/{seed}'
            sources[key]=dict(path=str(p),sha=hashlib.sha256(blob).hexdigest(),identity=r['identity'],parent_sha=r['stage1_sha'])
            if arm=='native':sources[key]['reference_checkpoint_sha']=r['reference_sha']
            costs[key]={k:r[k] for k in ('step_time_s','reserved_gib','trainable','extra_params','native_state_bytes_by_site','instrumented_state_bytes','extra_state_bytes','quiet_before','quiet_after')}
            costs[key]['step_origin']='reused 0.16_G training' if arm=='native' else '0.20_A training'
            for label in labels:
                view=r['views'][VIEWS.get(label,label)]
                assert view['setting']==VIEWS.get(label,label) and view['identity']==r['identity']
                qa=view['qa'];docs=view['documents'];manifest=view['document_manifest']
                ids=[(x['id'],x['answer']) for x in qa]
                assert len(ids)==len(set(q for q,_ in ids))==256
                if common_q is None:common_q=ids
                assert ids==common_q
                assert len(docs)==len(manifest)==60 and view['n_targets']==261302
                assert all((x['start_row'],x['title'],x['token_sha'],x['count'])==(i,t,h,n-1) for x,(i,t,h,n) in zip(docs,manifest))
                if common_w is None:common_w=manifest
                assert manifest==common_w
                q=np.array([[x['f1'],x['em']] for x in qa],dtype=float)
                w=np.array([[x['nll_sum'],x['count']] for x in docs],dtype=float)
                assert int(w[:,1].sum())==261302
                rows[label,seed]=(q,w)
                metrics[f'{label}/{seed}']=dict(f1=float(q[:,0].mean()),em=float(q[:,1].mean()),mean_nll=view['mean_nll'],ppl=view['ppl'],token_accuracy=view['token_accuracy'],prefill_decode_s=view['prefill_decode_s'],cache_audit=view['cache_audit'])
    effects={}
    wiki_count=rows['native',0][1][:,1]
    for ref in (*CONTROLS,*FROZEN):
        coverage=.975 if ref in FROZEN else .9875
        q=np.array([rows['pair_two',s][0]-rows[ref,s][0] for s in (0,1)])
        w=np.array([rows[ref,s][1][:,0]-rows['pair_two',s][1][:,0] for s in (0,1)])
        q_seed=q.mean(1);w_seed=w.sum(1)/wiki_count.sum()
        q_ci=paired_interval(q[:,:,0],np.ones(256),coverage,200101)
        w_ci=paired_interval(w,wiki_count,coverage,200102)
        em_ok=bool(q_seed[:,1].mean()>=0)
        f1_ok=bool(min(q_seed[:,0])>0 and q_ci[0]>0)
        effects[ref]=dict(coverage=coverage,f1_seed=q_seed[:,0].tolist(),f1_interval=q_ci,em_seed=q_seed[:,1].tolist(),
                          f1_pass=f1_ok,em_maintained=em_ok,qa_pass=f1_ok and em_ok,
                          nll_improvement_seed=w_seed.tolist(),nll_interval=w_ci,wiki_pass=bool(min(w_seed)>0 and w_ci[0]>0))
    decision={}
    for task in ('qa','wiki'):
        trained=all(effects[a][task+'_pass'] for a in CONTROLS)
        frozen=all(effects[a][task+'_pass'] for a in FROZEN)
        decision[task]=dict(four_trained=trained,two_frozen=frozen,adopt=trained and frozen)
    payload=dict(sha=SHA,n_questions=256,n_docs=60,n_targets_per_seed=261302,metrics=metrics,effects=effects,decision=decision,sources=sources,costs=costs)
    path=OUT/f'paired_{SHA[:8]}.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
    print(path,decision,flush=True)

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert hashlib.sha256(next(Path('code/0.20').glob('0.20_A *.ipynb')).read_bytes()).hexdigest()==SHA
    publish()
