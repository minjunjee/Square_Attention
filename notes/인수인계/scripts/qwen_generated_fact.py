"""Submit frozen, seed-specific Qwen evaluations and summarize the preregistered contrasts."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from qwen_capacity_sft_report import atomic, sha

TAG = '0.15_M'
SHA = '34a158b39fe1107e048ecc6735d52eb25eecd1cb89976d61c3a7c7df888f57f1'
SPOOL = Path('/data/daehan/tmp/l09')
OUT = Path('results/bridge_' + TAG)
ARMS = {'standard': 'all_lora', 'two': 'two'}


def tick():
    gathered = {}
    with (SPOOL / 'queue.txt').open('a+') as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        queue.seek(0)
        known = {w[4] for line in queue if len(w := line.split()) == 8 and w[1] == 'CMD'}
        for arm, row in ARMS.items():
            for seed in (0, 1):
                folder = OUT / arm
                stem = f's{seed}_{SHA[:8]}.json'
                target = folder / stem
                probe = folder / ('probe_' + stem)
                if target.is_file():
                    data = json.loads(target.read_bytes())
                    assert data['notebook_sha'] == SHA and (data['arm'],data['seed']) == (arm,seed) and len(data['items']) == 128
                    gathered[arm,seed] = data
                    continue
                mode, cap = 'probe', 7.0
                if probe.is_file():
                    marker = json.loads(probe.read_bytes())
                    assert marker['notebook_sha'] == SHA and marker['seed'] == seed and marker['arm'] == arm
                    assert len(marker['items']) == 1 and 0 < marker['reserved_gib'] <= marker['cap_gib']
                    mode, cap = 'train', math.ceil((1.25 * marker['reserved_gib'] + .25) * 10) / 10
                job = f'fact015m_{arm}_{mode}_s{seed}_{SHA[:8]}'
                if job in known:
                    continue
                env = f'NB_ARM={arm},NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
                queue.write(f'-2 CMD {SHA} {TAG} {job} {cap+2:.1f} 93 {env}\n')
                queue.flush()
                print(job,cap,flush=True)
    if len(gathered) != 4:
        return False
    contrasts = {}
    rng = np.random.default_rng(151301)
    draws = rng.integers(0,128,(10000,128))
    comparisons = [('two','ordered','standard','ordered'),('two','ordered','two','direct'),('two','ordered','two','reversed'),
                   ('standard','ordered','standard','direct'),('standard','ordered','standard','reversed')]
    for a,ac,b,bc in comparisons:
        out = {}
        for metric in ('f1','em','bpb'):
            diffs = []
            means = []
            for seed in (0,1):
                left,right = gathered[a,seed]['items'],gathered[b,seed]['items']
                assert [(x['id'],x['answer']) for x in left] == [(x['id'],x['answer']) for x in right]
                x,y = [np.array([z['comparison'][condition][metric] for z in cells]) for cells,condition in ((left,ac),(right,bc))]
                means.append([float(x.mean()),float(y.mean())])
                diffs.append((x-y)*(-1 if metric=='bpb' else 1))
            delta=np.stack(diffs)
            interval=np.quantile(delta[:,draws].mean((0,2)),[.05/6,1-.05/6])
            candidate,reference=np.mean(means,axis=0)
            out[metric] = dict(candidate=float(candidate),reference=float(reference),per_seed_difference=delta.mean(1).tolist(),
                               difference_interval_9833=interval.tolist(),pass_preregistered=bool(np.all(delta.mean(1)>0) and interval[0]>0))
        contrasts[f'{a}_{ac}--{b}_{bc}'] = out
    selected = {}
    for (arm,seed),data in gathered.items():
        items = data['items']
        stat = {}
        for variant in ('ordered','reversed'):
            direct = [i['comparison']['direct'] for i in items]
            chosen = [i['comparison'][variant] for i in items]
            stat[variant] = dict(gained_em=sum(x['em']<y['em'] for x,y in zip(direct,chosen)),
                                 lost_em=sum(x['em']>y['em'] for x,y in zip(direct,chosen)),
                                 direct_seconds=sum(x['seconds'] for x in direct), total_seconds=sum(y['seconds']+i['draft_seconds'] for y,i in zip(chosen,items)),
                                 tokens=sum(y['input_tokens']+y['generated_tokens']+i['draft_input_tokens']+i['draft_generated_tokens'] for y,i in zip(chosen,items)),
                                 direct_tokens=sum(x['input_tokens']+x['generated_tokens'] for x in direct))
        selected[f'{arm}/s{seed}'] = dict(variants=stat,unchanged_when_reversed=sum(i['phrase_ids']==i['phrase_ids'][::-1] for i in items))
    atomic(OUT/'paired.json', dict(sha=SHA,comparisons=contrasts,details=selected))
    return True


if __name__ == '__main__':
    assert os.uname().nodename == 'aiclass' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert sha(next(Path('code/0.15').glob(TAG+' *.ipynb'))) == SHA
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'generated_fact_015m.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():
            time.sleep(10)
