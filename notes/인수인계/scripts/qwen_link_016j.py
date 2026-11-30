"""Queue real-size probes and matched training on the existing cs103 ledger, then pair the answers."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from qwen_capacity_sft_report import atomic, sha

TAG = '0.16_J'
DIGEST = 'b36a8e9f59f3e6abde9ee40389ddd584207cc05bda5d22c5c2d650a5632c2419'
BASE = '39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL = Path('/data/daehan/tmp/l09')
OUT = Path('results/sft_' + TAG)
STD = Path('results/sft_0.11_I')
GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARMS = ('twice', 'once', 'shuffled')
SITES = [2, 6, 10, 14, 18, 22, 26]


def submit():
    device = hashlib.sha256(f'aiclass/{GPU}/{DIGEST}'.encode()).hexdigest()[:12]
    with (SPOOL / 'queue.txt').open('a+') as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        queue.seek(0)
        known = {f[4] for row in queue if len(f := row.split()) == 8 and f[1] == 'CMD'}
        for arm in ARMS:
            probe = OUT / arm / f'probe_all_lora_{device}.json'
            mode, cap = 'probe', 12.0
            if probe.exists():
                r = json.loads(probe.read_bytes())
                assert [r['notebook_sha'], r['layout'], r['selected'], r['steps']] == [DIGEST, arm, SITES, 2]
                assert 0 < r['reserved_gib'] <= r['cap_gib'] and r['trainable'] == r['grad_params'] == 2523136
                mode, cap = 'train', math.ceil(11 * r['reserved_gib']) / 10
            for seed in ((0,) if mode == 'probe' else (0,1)):
                job = f'links016j_{arm}_{mode}_s{seed}_{DIGEST[:8]}'
                final = OUT / arm / f'all_lora_s{seed}_e00f3ace_{DIGEST[:8]}.json'
                if job in known or final.exists():
                    continue
                env = (f'NB_LAYOUT={arm},NB_MODE={mode},NB_ROW=all_lora,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},'
                       'NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1')
                queue.write(f'-3 CMD {DIGEST} {TAG} {job} {cap+2:.1f} 93 {env}\n')
                queue.flush()
                print(job, cap, flush=True)


def contrast(a, b, field, alpha):
    left = np.array([[x[field] for x in items] for items in a], dtype=float)
    right = np.array([[x[field] for x in items] for items in b], dtype=float)
    assert np.array_equal(np.isfinite(left), np.isfinite(right))
    keep = np.all(np.isfinite(left), axis=0)
    delta = (left - right)[:, keep]
    if delta.shape[1] == 0:
        return dict(n=0, supported=False)
    draws = np.random.default_rng(161030).integers(0, delta.shape[1], (12000, delta.shape[1]))
    ci = np.quantile(delta.mean(axis=0)[draws].mean(axis=1), [alpha/2,1-alpha/2])
    means = delta.mean(axis=1)
    return dict(n=int(keep.sum()), by_seed=means.tolist(), ci=ci.tolist(),
                supported=bool(min(means)>0 and ci[0]>0))


def collect():
    data = {arm:[] for arm in (*ARMS, 'same_weight_once', 'standard')}
    sig, question, sources = {}, None, {}
    for arm in (*ARMS,'standard'):
        digest = BASE if arm=='standard' else DIGEST
        folder = STD if arm=='standard' else OUT/arm
        for seed in (0,1):
            path = folder/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json'
            if not path.exists():
                return
            r = json.loads(path.read_bytes())
            assert [r['notebook_sha'],r['steps'],r['trainable'],r['seed']] == [digest,64,2523136,seed]
            key=tuple(r[f] for f in ('revision','weight_sha','order_sha','raw_train','raw_dev','train_manifest','dev_manifest','train_answer_tokens','total_train_tokens'))
            assert key[-1]==35839 and sig.setdefault(seed,key)==key
            ids=[(x['id'],x['answer']) for x in r['items']]
            assert len(set(ids))==128 and (question is None or ids==question)
            question=ids
            data[arm].append(r['items'])
            if arm=='twice':
                assert [(x['id'],x['answer']) for x in r['same_weight_once']]==question
                data['same_weight_once'].append(r['same_weight_once'])
            sources[f'{arm}/{seed}']=dict(path=str(path),sha=sha(path),step_s=r['step_time_s'],reserved_gib=r['reserved_gib'],
                                          teacher=r.get('teacher'),timing=r.get('timing'))
    zero=json.loads((STD/f'zero_shot_s0_e00f3ace_{BASE[:8]}.json').read_bytes())
    assert zero['notebook_sha']==BASE and [(x['id'],x['answer']) for x in zero['items']]==question
    qa={}
    for control in ('standard','same_weight_once','once','shuffled'):
        qa[control]={field:contrast(data['twice'],data[control],field,.0125) for field in ('f1','em')}
        qa[control]['transitions']=[dict(fixed=sum(x['em']>y['em'] for x,y in zip(a,b)),lost=sum(x['em']<y['em'] for x,y in zip(a,b))) for a,b in zip(data['twice'],data[control])]
    mechanism={control:contrast(data['twice'],data[control],'far_answer_share',.025) for control in ('same_weight_once','shuffled')}
    summaries={arm:{f:[sum(x[f] for x in rows)/len(rows) for rows in both] for f in ('em','f1','bpb')} for arm,both in data.items()}
    return dict(sha=DIGEST,sources=sources,zero_shot={f:zero[f] for f in ('f1','em')},metrics=summaries,
                qa=qa,mechanism=mechanism,route_gate=all(r['n']>=16 and r['supported'] for r in mechanism.values()),
                qa_gate=all(r['f1']['supported'] and min(r['em']['by_seed'])>=0 for r in qa.values()))


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.16').glob(TAG+' *.ipynb')))==DIGEST
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'qwen_link_016j.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            submit()
            result=collect()
            if result:
                atomic(OUT/'paired.json',result)
                break
            time.sleep(12)
