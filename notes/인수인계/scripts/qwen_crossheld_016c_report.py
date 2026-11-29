"""Compare the four frozen off-diagonal evaluations to their pinned Aheld diagonals."""
import hashlib
import json
from pathlib import Path

import numpy as np

ONE, TWO = 'selected_one', 'selected_two'
OUT = Path('results/cross_0.16_Cheld')
A = Path('results/held_0.16_Aheld')
SHA = 'e9282660e9e464cbdfdd013f8b72a678efa5668e43faee674cb96fcdf511fb6f'
PINS = {
    ONE: ['045af16b3ae43b2fd990445d9d0e6f1e060c9f401d35a92119accfb6bce2d874',
          'bd78a4afa5da7fbe1a9f8d6cb09a3069809ab52197a45baaa28c0caa006e01ba'],
    TWO: ['e0bef0daf871e883c9d14d9b6efac7694ea32d868e71fa7102bbad0fb5bd3c97',
          'dac3523da6831dcb3140244f71298a62b39abc5a915d38be362fd5768cabd282']}
frozen = (A/'frozen.json').read_bytes()
assert hashlib.sha256(frozen).hexdigest()=='d6ff19199d9914ec94fbcbc607fc0bfc753488250a0feb1882a121d1603208b7'
manifest = json.loads(frozen)
rows, summary = {}, {}
for weight in (ONE,TWO):
    for layout in (ONE,TWO):
        for seed in (0,1):
            diagonal = weight==layout
            path = (A/f'rows_{weight}_{seed}_edf0f0f4.json' if diagonal
                    else OUT/layout/f'rows_{weight}_{seed}_{SHA[:8]}.json')
            content = path.read_bytes()
            record = json.loads(content)
            if diagonal:
                assert hashlib.sha256(content).hexdigest()==PINS[weight][seed]
            else:
                assert record['sha']==SHA and record['identity'][-3:]==[seed,weight,layout]
            replay, held = record['items'][:128], record['items'][128:]
            assert len(replay)==128 and all(x['part']=='replay' and x['raw_match'] for x in replay)
            assert len(held)==512 and all(x['part']=='heldout' for x in held)
            assert [x['id'] for x in held]==manifest['ids']
            rows[weight,layout,seed] = held
            summary[f'{weight}/{layout}/s{seed}'] = dict(
                source_sha=hashlib.sha256(content).hexdigest(), replay=128,
                f1=np.mean([x['f1'] for x in held]), em=np.mean([x['em'] for x in held]))
indices = np.random.default_rng(1603).integers(0,512,(20000,512),dtype=np.int32)
def compare(left,right):
    delta, changes = [], []
    for seed in (0,1):
        pairs = list(zip(rows[left+(seed,)],rows[right+(seed,)]))
        assert all((a['id'],a['gold'])==(b['id'],b['gold']) for a,b in pairs)
        delta.append([a['f1']-b['f1'] for a,b in pairs])
        changes.append([dict(id=a['id'],gold=a['gold'],left=a['prediction'],right=b['prediction'],
                             em_change=int(a['em'])-int(b['em']))
                        for a,b in pairs if a['prediction']!=b['prediction']])
    d = np.asarray(delta)
    ci = np.quantile(d.mean(axis=0)[indices].mean(axis=1), [.0125,.9875])
    return dict(left=left,right=right,by_seed=d.mean(axis=1).tolist(), interval=ci.tolist(),
                positive=bool(min(d.mean(axis=1))>0 and ci[0]>0), changed=changes)
comparisons = dict(
    runtime_at_twice_weights=compare((TWO,TWO),(TWO,ONE)),
    weights_at_once_runtime=compare((TWO,ONE),(ONE,ONE)),
    runtime_at_once_weights=compare((ONE,TWO),(ONE,ONE)),
    weights_at_twice_runtime=compare((TWO,TWO),(ONE,TWO)))
r = dict(sha=SHA,complete_replay=True,metrics=summary,comparisons=comparisons)
dest=OUT/'paired.json'
tmp=dest.with_suffix('.tmp')
tmp.write_text(json.dumps(r,ensure_ascii=False,indent=1)+'\n')
tmp.replace(dest)
for k,v in comparisons.items():
    print(k,v['by_seed'],v['interval'],v['positive'])
