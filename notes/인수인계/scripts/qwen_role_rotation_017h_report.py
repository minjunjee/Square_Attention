"""Compare two questions per passage while resampling the shared SQuAD title."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

SHA = 'bf8bdfd89e775a5bd75eda868dc7e54b639d842e4f19819e0c647f42713333be'
OUT = Path('results/sft_0.17_H')
ARMS = ('two', 'native', 'one', 'lag', 'write_only', 'unbound')
assert os.uname().nodename == 'aiclass' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert hashlib.sha256(next(Path('code/0.17').glob('0.17_H *.ipynb')).read_bytes()).hexdigest() == SHA
samples, sources, costs, summaries, wiki = {}, {}, {}, {}, {}
common = None
for seed in (0, 1):
    settings = None
    for arm in ARMS:
        path = OUT / arm / f'{arm}_s{seed}_e00f3ace_{SHA[:8]}.json'
        blob = path.read_bytes()
        d = json.loads(blob)
        assert (d['notebook_sha'], d['seed'], d['row'], d['steps']) == (SHA, seed, arm, 64)
        signature = [d[k] for k in ('stage1_sha','stage1_result_sha','order_sha','train_manifest','dev_manifest','pair_manifest','total_train_tokens','standard_lora_initial_sha')]
        if settings is None:
            settings = signature
        assert signature == settings
        name = f'{arm}/{seed}'
        sources[name] = dict(path=str(path), sha=hashlib.sha256(blob).hexdigest())
        costs[name] = {k:d[k] for k in ('seconds_prefill_decode','step_time_s','trainable','extra_params','extra_recurrent_state_bytes','native_state_bytes','reserved_gib','quiet_before','quiet_after')}
        summaries[name] = {k:d[k] for k in ('em','f1','bpb')}
        for variant in (('', 'pairs'), ('frozen_one','pairs_one'), ('frozen_unbound','pairs_unbound')):
            label, field = variant
            if label and arm != 'two':
                continue
            rows = d[field]
            ids = [(r['title'],r['passage'],r['id'],r['question'],r['refs']) for r in rows]
            if common is None:
                common = ids
            assert ids == common and len(rows) == 160 and len({r['id'] for r in rows}) == 160
            pairs = np.array([[(a['f1']+b['f1'])/2,a['em']*b['em']] for a,b in zip(rows[::2],rows[1::2])])
            assert all(a['passage'] == b['passage'] and a['title'] == b['title'] for a,b in zip(rows[::2],rows[1::2]))
            samples[label or arm,seed] = pairs
        items = d['wiki']
        ids = [(r['id'],r['token_sha'],r['positions'],r['count']) for r in items]
        if not wiki:
            docids = ids
        assert ids == docids and len(ids) == 60 and sum(r['count'] for r in items) == 3840
        wiki[arm,seed] = np.array([[r['nll'],r['count']] for r in items])

titles = np.array([r[0] for r in common[::2]])
units = sorted(set(titles))
n = np.array([(titles == u).sum() for u in units])
assert len(units) >= 40 and 1 <= n.min() <= n.max() <= 2
index = np.random.default_rng(170801).integers(0,len(units),(20000,len(units)))
docs = np.random.default_rng(170802).integers(0,len(docids),(20000,len(docids)))
effects, natural, levels = {}, {}, {}
for arm in (*ARMS,'frozen_one','frozen_unbound'):
    levels[arm] = [samples[arm,s].mean(0).tolist() for s in (0,1)]
    if arm == 'two':
        continue
    diffs = np.array([samples['two',s]-samples[arm,s] for s in (0,1)])
    seed_delta = diffs.mean(1)
    summed = np.array([diffs[:,titles==u].mean(0).sum(0) for u in units])
    boot = summed[index].sum(1) / n[index].sum(1)[:,None]
    coverage = .975 if arm.startswith('frozen_') else .99
    ci = np.quantile(boot,[(1-coverage)/2,(1+coverage)/2],axis=0)
    f1_pass = bool(np.all(seed_delta[:,0]>0) and ci[0,0]>0)
    effects[arm] = dict(seed_delta=seed_delta.tolist(),interval=ci.tolist(),coverage=coverage,f1_pass=f1_pass,
                        joint_em_maintained=bool(seed_delta[:,1].mean()>=0))
    if not arm.startswith('frozen_'):
        count = wiki['two',0][:,1]
        delta = np.array([wiki[arm,s][:,0]-wiki['two',s][:,0] for s in (0,1)])
        simulated = delta.mean(0)[docs].sum(1)/count[docs].sum(1)
        natural[arm] = dict(nll_improvement=(delta.sum(1)/count.sum()).tolist(),ci95=np.quantile(simulated,[.025,.975]).tolist())
decision = all(effects[a]['f1_pass'] and effects[a]['joint_em_maintained'] for a in ARMS[1:])
frozen_gate = all(effects[a]['f1_pass'] for a in ('frozen_one','frozen_unbound'))
ppl = {f'{a}/{s}':math.exp(float(w[:,0].sum()/w[:,1].sum())) for (a,s),w in wiki.items()}
payload = dict(sha=SHA,questions=160,passages=80,titles=len(units),metric_order=['free_f1','both_em'],
               per_seed=levels,effects=effects,trained_pass=decision,frozen_pass=frozen_gate,adopt=decision and frozen_gate,
               wiki_nll=natural,wiki_ppl=ppl,hotpot=summaries,costs=costs,sources=sources)
path = OUT/('paired_'+SHA[:8]+'.json')
tmp = path.with_suffix('.tmp')
tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
tmp.replace(path)
print(path,decision,frozen_gate)
