"""Run on the CPU after the complete checkpoint × inference-layout grid exists."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('results/cross_0.16_C')
ARMS = ('standard', 'selected_one', 'selected_two')
SHA = 'cd56efc578a21bc88d071e50d4e67346d77ebf823c9947385aa7e3cc83963dec'
rows = {}
summary = {}
ids = None
for weight in ARMS:
    for layout in ARMS:
        for seed in (0, 1):
            path = ROOT / layout / f'rows_{weight}_{seed}_{SHA[:8]}.json'
            record = json.loads(path.read_bytes())
            items = record['items']
            assert record['sha'] == SHA and record['identity'][-3:] == [seed, weight, layout]
            current = [(item['id'], item['gold']) for item in items]
            assert len(current) == len(set(current)) == 128
            if ids is None:
                ids = current
            assert ids == current
            rows[weight, layout, seed] = items
            seconds = sum(item['seconds'] for item in items)
            tokens = sum(item['tokens'] for item in items)
            summary[f'{weight}/{layout}/s{seed}'] = dict(
                f1=np.mean([item['f1'] for item in items]),
                em=np.mean([item['em'] for item in items]),
                raw_matches=sum(item['raw_match'] for item in items),
                seconds=seconds, generated_tokens=tokens, tokens_per_second=tokens/seconds,
                peak_reserved_gib=record['reserved_gib'])
samples = np.random.default_rng(1603).integers(0, 128, (20000, 128))

def compare(left, right):
    differences, changed = [], []
    for seed in (0, 1):
        pairs = list(zip(rows[left + (seed,)], rows[right + (seed,)]))
        differences.append([a['f1'] - b['f1'] for a, b in pairs])
        changed.append([dict(id=a['id'], gold=a['gold'], left=a['prediction'],
                             right=b['prediction'], em_change=int(a['em'])-int(b['em']))
                        for a, b in pairs if a['raw'] != b['raw']])
    values = np.asarray(differences)
    interval = np.quantile(values.mean(axis=0)[samples].mean(axis=1), [.0125, .9875])
    return dict(left=left, right=right, by_seed=values.mean(axis=1).tolist(),
                interval=interval.tolist(), changed=changed,
                positive=bool(min(values.mean(axis=1)) > 0 and interval[0] > 0))

one, two = ARMS[1:]
comparisons = dict(
    runtime_at_twice_weights=compare((two,two),(two,one)),
    weights_at_once_runtime=compare((two,one),(one,one)),
    runtime_at_once_weights=compare((one,two),(one,one)),
    weights_at_twice_runtime=compare((two,two),(one,two)),
    runtime_at_standard_weights=compare(('standard',two),('standard','standard')),
    weights_at_standard_runtime=compare((two,'standard'),('standard','standard')),
    twice_vs_standard_runtime_at_twice_weights=compare((two,two),(two,'standard')),
    twice_vs_standard_weights_at_twice_runtime=compare((two,two),('standard',two)))
replay = all(summary[f'{arm}/{arm}/s{seed}']['raw_matches'] == 128
             for arm in ARMS for seed in (0,1))
output = dict(sha=SHA, complete_replay=replay, metrics=summary, comparisons=comparisons)
dest = ROOT/'paired.json'
tmp = dest.with_suffix('.tmp')
tmp.write_text(json.dumps(output, ensure_ascii=False, indent=1)+'\n')
tmp.replace(dest)
print('Diagonal replay:', replay)
for key, row in comparisons.items():
    print(key, row['by_seed'], row['interval'], row['positive'])
