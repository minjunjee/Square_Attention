"""Compare interventions on the same frozen weights, seed, graph and edited pair."""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

from qwen_capacity_sft_report import J, atomic, paired, sha
from qwen_route_queue import PARENTS, SHA

ROOT = Path('results/route_0.14_I')
CONDITIONS = ('learned', 'correct_query', 'correct_write', 'both')


def observations(record):
    rows = {(x['graph'], x['variant'], x['hops']): x for x in record['rows']}
    assert len(rows) == len(record['rows']) == 256
    signature = []
    grouped = {}
    for g in range(64):
        trials = []
        for variant in range(2):
            a, b = (rows[g, variant, h] for h in (1, 2))
            assert (a['start'], a['middle'], a['end']) == (b['start'], b['middle'], b['end'])
            assert a['middle'] != b['end']
            signature.append((a['id'], b['id'], a['start'], a['middle'], a['end']))
            for x in (a, b):
                assert all(x['layers'][layer]['reconstruction_cosine'] > .99 for layer in ('8', '20'))
            hit = {l+'_'+c:(a['layers'][l][c]['first'] == a['middle'], b['layers'][l][c]['second'] == b['end'])
                   for l in ('8', '20') for c in CONDITIONS}
            hit.update({c:(a[c] == a['middle'], b[c] == b['end']) for c in ('head','open')})
            trials.append(hit)
        assert rows[g,0,2]['end'] != rows[g,1,2]['end']
        for name in trials[0]:
            scores = np.array([x[name] for x in trials], dtype=bool)
            vec = [scores[:,0].mean(), scores[:,1].mean(), scores.all(axis=1).mean(), scores.all()]
            grouped.setdefault(name, []).append(vec)
    return signature, {k:np.asarray(v, dtype=float) for k,v in grouped.items()}


def collect():
    output = dict(sources={}, raw={}, comparisons={}, metrics=['one','two','both_answers','both_graphs_and_horizons'])
    identity = None
    for family, (arm, digest) in PARENTS.items():
        seeds = {}
        for seed in (0,1):
            path = ROOT/family/f'{seed}_{SHA[:8]}.json'
            if not path.exists():
                continue
            record = json.loads(path.read_bytes())
            origin = Path('results/sft_'+family)/arm/f'two_s{seed}_e00f3ace_{digest[:8]}.json'
            assert (record['parent'],record['seed'],record['phase'],record['evaluator'],record['j'],record['origin_sha']) == (family,seed,'eval',SHA,J,sha(origin))
            assert record['host']=='aiclass' and record['device']=='NVIDIA RTX PRO 6000 Blackwell Server Edition'
            sig, seeds[seed] = observations(record)
            if identity is not None:
                assert identity == sig
            identity = sig
            key = f'{family}/{seed}'
            output['sources'][key] = dict(path=str(path),sha256=sha(path),adapter=record['adapter_sha'])
            output['raw'][key] = {k:dict(zip(output['metrics'],v.mean(axis=0).tolist())) for k,v in seeds[seed].items()}
        if len(seeds) != 2:
            continue
        for layer in ('8','20'):
            tests=[(c,'learned') for c in CONDITIONS[1:]]+[('correct_write','correct_query')]
            for cand, ref in tests:
                a, b = [np.stack([seeds[s][layer+'_'+c] for s in (0,1)]) for c in (cand,ref)]
                output['comparisons'][f'{family}/{layer}/{cand}-vs-{ref}'] = {
                    m:paired(a[:,:,i], b[:,:,i]) for i,m in enumerate(output['metrics'])}
    return output


if __name__ == '__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            count=sum((ROOT/family/f'{s}_{SHA[:8]}.json').exists() for family in PARENTS for s in (0,1))
            if count!=last:
                result=collect()
                atomic(ROOT/'paired.json',result)
                last=len(result['sources'])
                print(last,'of',2*len(PARENTS),flush=True)
                if last==2*len(PARENTS):
                    break
            time.sleep(12)
