"""Score paired one-hop and two-hop answers from the same start on unseen Qwen graphs."""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

from qwen_capacity_sft_report import HOT, J, atomic, paired, sha
from qwen_same_start_queue import ARMS, GPU, SHA, TRAIN

OUT = Path('results/sft_0.13_H')
PAIRINGS = [
    ('answer_square', 'answer_all_lora'), ('answer_square', 'answer_plain'),
    ('answer_square', 'answer_square_off'), ('pair_square', 'pair_all_lora'),
    ('pair_square', 'pair_plain'), ('pair_square', 'unrelated_square'),
    ('pair_square', 'answer_square'), ('pair_square', 'pair_square_off'),
    ('pair_all_lora', 'answer_all_lora'), ('pair_plain', 'answer_plain'),
]


def graph_scores(one, original, size):
    def ordered(items):
        selected = {(r['graph'], r['variant']): r for r in items if r['size'] == size}
        assert len(selected) == 128
        return [selected[g, variant] for g in range(64) for variant in (0, 1)]

    a = ordered(one)
    b = ordered([r for r in original if r['hops'] == 2])
    assert all(x['id'] == y['id'] + '/same_start' and x['mid'] == x['target'] == y['contrast']
               and x['contrast'] == y['target'] == y['end_target'] for x, y in zip(a, b))
    for i in range(0, len(a), 2):
        assert a[i]['target'] == a[i + 1]['target'] and b[i]['target'] != b[i + 1]['target']

    def both(items, field):
        return np.asarray([r[field] == r['target'] for r in items]).reshape(64, 2)

    a128, b128 = both(a, 'combined_guess'), both(b, 'combined_guess')
    ao, bo = both(a, 'open_guess'), both(b, 'open_guess')
    joint, open_joint = a128 & b128, ao & bo
    return {'joint128': joint.mean(1), 'joint_open': open_joint.mean(1),
            'joint128_both_edits': joint.all(1).astype(float), 'joint_open_both_edits': open_joint.all(1).astype(float),
            'one128': a128.mean(1), 'two128': b128.mean(1),
            'two_existing64': both(b, 'closed_guess').mean(1),
            'one_open': ao.mean(1), 'two_open': bo.mean(1),
            'one_margin': np.asarray([r['margin'] for r in a]).reshape(64, 2).mean(1),
            'two_margin': np.asarray([r['margin'] for r in b]).reshape(64, 2).mean(1)}


def collect():
    stats, inputs, sources = {}, {}, {}
    graph_signature = None
    for obj, row in ARMS:
        name = f'{obj}_{row}'
        for seed in (0, 1):
            path = OUT / obj / f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
            if not path.exists():
                continue
            r = json.loads(path.read_bytes())
            assert (r['notebook_sha'], r['gpu'], r['host'], r['objective'], r['row'], r['seed'],
                    r['steps'], r['train_manifest'], r['dev_manifest'], r['j_manifest'],
                    r['total_train_tokens']) == (SHA, GPU, 'aiclass', obj, row, seed, 64, TRAIN, HOT, J, 51252)
            assert len(r['recall']) == 512 and len(r['same_start']) == 256 and len(r['items']) == 128
            assert len(set(r['answer_bank']) | set(r['bridge_bank'])) == 128
            sig = (r['order_sha'], r['weight_sha'], r['standard_lora_initial_sha'], r['train_answer_tokens'])
            assert inputs.setdefault(seed, sig) == sig
            graph = (r['answer_bank'], r['bridge_bank'],
                     [(x['id'], x['target']) for x in r['recall'] + r['same_start']],
                     [(x['id'], x['answer'], x['answer_tokens']) for x in r['items']])
            if graph_signature is not None:
                assert graph_signature == graph
            graph_signature = graph
            sources[f'{name}_s{seed}'] = {'file': str(path), 'sha256': sha(path)}
            def score(suffix):
                return {str(n): graph_scores(r['same_start' + suffix], r['recall' + suffix], n) for n in (16, 64)}
            stats[name, seed] = score('')
            stats[name, seed]['Hotpot'] = {m: np.asarray([x[m] for x in r['items']]) for m in ('em', 'f1', 'bpb')}
            if 'same_start_disabled' in r:
                stats[name + '_off', seed] = score('_disabled')
    contrasts, raw = {}, {}
    for (name, seed), tasks in stats.items():
        raw.setdefault(name, {})[str(seed)] = {t: {m: float(v.mean()) for m, v in ms.items()} for t, ms in tasks.items()}
    for cand, ref in PAIRINGS:
        if any((arm, seed) not in stats for arm in (cand, ref) for seed in (0, 1)):
            continue
        tests = {}
        for t in stats[cand, 0].keys() & stats[ref, 0].keys():
            tests[t] = {m: paired(*[np.stack([stats[arm, s][t][m] for s in (0, 1)]) for arm in (cand, ref)], lower=(m == 'bpb'))
                        for m in stats[cand, 0][t]}
            for m in ('one_margin', 'two_margin'):
                if m in tests[t]:
                    tests[t][m].pop('relative_percent')
                    tests[t][m].pop('per_seed_relative_percent')
        contrasts[cand + '_vs_' + ref] = tests
    primary_refs = ['pair_all_lora', 'pair_plain', 'unrelated_square', 'answer_square']
    primary = [contrasts.get('pair_square_vs_' + ref, {}).get('64', {}).get('joint128') for ref in primary_refs]
    return {'sha': SHA, 'train': TRAIN, 'source': sources, 'raw': raw, 'contrasts': contrasts,
            'complete': len(sources) == len(ARMS) * 2,
            'primary': all(x['pass_gate'] for x in primary) if all(primary) else None,
            'uncertainty': 'Two fixed seeds. Shared bootstrap of 64 graphs; both endpoint swaps and both questions stay together.'}


if __name__ == '__main__':
    assert os.uname().nodename == 'aiclass' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'same_start_report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = -1
        while True:
            count = sum(1 for p in OUT.glob(f'*/*_s[01]_e00f3ace_{SHA[:8]}.json'))
            if count != last:
                result = collect()
                atomic(OUT / f'paired_{SHA[:8]}.json', result)
                last = count
                print(f'{count}/{2 * len(ARMS)}', result['primary'], flush=True)
                if result['complete']:
                    break
            time.sleep(15)
