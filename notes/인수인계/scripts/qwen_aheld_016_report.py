import json
from pathlib import Path

import numpy as np

root = Path('results/held_0.16_Aheld')
arms = ('selected_two', 'standard', 'selected_one')
frozen = json.loads((root/'frozen.json').read_bytes())
sha = frozen['sha']
assert sha == 'edf0f0f4b1172dd2cc6a892cbaa23e709f67e284df0eb129e21dd3eb0444024c'
data, metrics = {}, {}
reference = None
for arm in arms:
    for seed in (0, 1):
        row = json.loads((root/f'rows_{arm}_{seed}_{sha[:8]}.json').read_bytes())
        assert row['sha'] == sha and row['identity'][-2:] == [seed,arm]
        old, new = row['items'][:128], row['items'][128:]
        assert len(old) == 128 and all(x['part']=='replay' for x in old)
        assert len(new) == 512 and all(x['part']=='heldout' for x in new)
        assert [x['id'] for x in new] == frozen['ids']
        questions = [(x['id'], x['gold']) for x in new]
        if reference is None:
            reference = questions
        assert questions == reference
        data[arm,seed] = new
        metrics[f'{arm}/s{seed}'] = dict(
            replay=sum(x['raw_match'] for x in old), f1=np.mean([x['f1'] for x in new]),
            em=np.mean([x['em'] for x in new]))
indices = np.random.default_rng(1616).integers(0,512,(20000,512),dtype=np.int32)
comparisons = {}
for control in arms[1:]:
    differences, changes = [], []
    for seed in (0,1):
        pairs = list(zip(data['selected_two',seed],data[control,seed]))
        differences.append([a['f1']-b['f1'] for a,b in pairs])
        changes.append(dict(gained=sum(a['em']>b['em'] for a,b in pairs),
                            lost=sum(a['em']<b['em'] for a,b in pairs)))
    values = np.asarray(differences)
    interval = np.quantile(values.mean(axis=0)[indices].mean(axis=1), [.0125,.9875])
    comparisons[control] = dict(by_seed=values.mean(axis=1).tolist(), interval=interval.tolist(),
                                exact_match_changes=changes,
                                positive=bool(interval[0]>0 and min(values.mean(axis=1))>0))
complete_replay = all(row['replay']==128 for row in metrics.values())
positive = all(row['positive'] for row in comparisons.values())
result = dict(sha=sha, metrics=metrics, comparisons=comparisons,
              complete_replay=complete_replay, both_contrasts_positive=positive)
dest=root/'paired.json'
tmp=dest.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2)+'\n')
tmp.replace(dest)
print(json.dumps(result,indent=2))
