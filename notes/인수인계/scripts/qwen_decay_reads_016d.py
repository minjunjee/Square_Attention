"""Queue the two missing scalar-gate arms, then score the fixed two-by-two design."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from qwen_capacity_sft_report import atomic, paired, sha

TAG = '0.16_D'
DIGEST = '718118066275c41918989c72b93b2d5b967c323c05c666089467f9402cf161e5'
PARENT = '0a0a6fd7e1c586a6392a85b7f1affefb84075b713df225e0949bdb343d582865'
NATIVE = '39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL = Path('/data/daehan/tmp/l09')
OUT = Path('results/sft_0.16_D')
GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARM_DIRS = {
    'scalar_one': (OUT/'scalar_one', DIGEST), 'scalar_two': (OUT/'scalar_two', DIGEST),
    'channel_one': (Path('results/sft_0.16_A/selected_one'), PARENT),
    'channel_two': (Path('results/sft_0.16_A/selected_two'), PARENT),
    'native': (Path('results/sft_0.11_I'), NATIVE)
}
METRICS = ('f1', 'em', 'bpb')


def submit():
    device = hashlib.sha256(f'aiclass/{GPU}/{DIGEST}'.encode()).hexdigest()[:12]
    with (SPOOL / 'queue.txt').open('a+') as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        queue.seek(0)
        known = {parts[4] for line in queue if len(parts := line.split()) == 8 and parts[1] == 'CMD'}
        for arm in ('scalar_one', 'scalar_two'):
            folder = OUT / arm
            probe = folder / f'probe_all_lora_{device}.json'
            mode, cap = 'probe', 8.
            if probe.is_file():
                r = json.loads(probe.read_bytes())
                assert (r['notebook_sha'],r['layout'],r['selected'],r['steps']) == (DIGEST,arm,[5],2)
                assert r['trainable'] == r['grad_params'] == 2523136
                assert max(r['recurrence'].values()) < .04 and 0 < r['reserved_gib'] <= r['cap_gib']
                mode, cap = 'train', math.ceil(10*(1.25*r['reserved_gib']+.25))/10
            for seed in ((0,) if mode=='probe' else (0,1)):
                job = f'decay016d_{arm}_{mode}_s{seed}_{DIGEST[:8]}'
                final = folder / f'all_lora_s{seed}_e00f3ace_{DIGEST[:8]}.json'
                if job in known or final.exists():
                    continue
                env = (f'NB_LAYOUT={arm},NB_MODE={mode},NB_ROW=all_lora,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},'
                       'NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1')
                queue.write(f'-3 CMD {DIGEST} {TAG} {job} {cap+2:.1f} 93 {env}\n')
                queue.flush()
                print(job,cap,flush=True)


def collect():
    arms, sources, signatures = {}, {}, {}
    question_ids = None
    for arm,(folder,digest) in ARM_DIRS.items():
        members=[]
        for seed in (0,1):
            path=folder/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json'
            if not path.is_file():
                return
            data=json.loads(path.read_bytes())
            assert (data['notebook_sha'],data['seed'],data['gpu'],data['steps'],data['trainable']) == (digest,seed,GPU,64,2523136)
            if arm!='native':
                assert data['selected'] == [5] and data['full_layers']==27 and data['layout']==folder.name
            sig=tuple(data[key] for key in ('order_sha','revision','weight_sha','train_manifest','dev_manifest','raw_train','raw_dev','total_train_tokens','train_answer_tokens'))
            assert signatures.setdefault(seed,sig)==sig and data['total_train_tokens']==35839
            ids=[(x['id'],x['answer'],x['answer_bytes']) for x in data['items']]
            assert len(set(x[0] for x in ids))==128 and (question_ids is None or ids==question_ids)
            question_ids=ids
            members.append([[x[k] for k in METRICS] for x in data['items']])
            sources[f'{arm}/{seed}']=dict(path=str(path),sha256=sha(path),whole_step_s=data['step_time_s'],reserved=data['reserved_gib'])
        arms[arm]=np.asarray(members)
    pairs=[('channel_two','scalar_one'),('channel_two','scalar_two'),('scalar_two','scalar_one'),('channel_two','channel_one'),('channel_one','scalar_one'),('channel_two','native')]
    contrasts={}
    for a,b in pairs:
        d=arms[a][:,:,1]-arms[b][:,:,1]
        metrics={m:paired(arms[a][:,:,i],arms[b][:,:,i],lower=m=='bpb') for i,m in enumerate(METRICS)}
        metrics['em_transitions']=[dict(fixed=int((seed>0).sum()),lost=int((seed<0).sum())) for seed in d]
        contrasts[f'{a}-vs-{b}']=metrics
    gains=(arms['channel_two']-arms['channel_one']) - (arms['scalar_two']-arms['scalar_one'])
    draws=np.random.default_rng(160401).integers(0,128,(10000,128))
    effect=gains[:,:,0]
    lo,hi=np.quantile(effect[:,draws].mean((0,2)),[.025,.975])
    return dict(sha=DIGEST,sources=sources,comparisons=contrasts,primary='channel_two-vs-scalar_one',
                f1_interaction=dict(mean=float(effect.mean()),per_seed=effect.mean(1).tolist(),ci95=[float(lo),float(hi)],supported=bool(lo>0 or hi<0)))


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.16').glob(TAG+' *.ipynb')))==DIGEST
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL / 'qwen_decay_016d.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            submit()
            result=collect()
            if result is not None:
                atomic(OUT/'paired.json',result)
                break
            time.sleep(10)
