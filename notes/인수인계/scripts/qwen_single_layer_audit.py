"""Audit 0.16_A from paired answer files and the recorded 0.15_A cost geometry."""
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[3]
mirror = root / 'backup/cs103'
report = json.loads((mirror / 'results/sft_0.16_A/paired.json').read_bytes())
cost = json.loads((mirror / 'results/cost_0.15_A/70df10b3209c.json').read_bytes())
rows = {}
for arm, source in report['sources'].items():
    path = mirror / source['path']
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source['sha256']
    rows[arm] = json.loads(raw)
    assert rows[arm]['dev_manifest'] == cost['dev_manifest']

def answer_changes(candidate, reference):
    groups = {}
    for a, b in zip(candidate['items'], reference['items'], strict=True):
        assert (a['id'], a['answer'], a['type']) == (b['id'], b['answer'], b['type'])
        for group in ('all', a['type']):
            stats = groups.setdefault(group, dict(count=0, fixed=0, lost=0, f1_points=0.))
            stats['count'] += 1
            stats['fixed'] += int(a['em'] > b['em'])
            stats['lost'] += int(a['em'] < b['em'])
            stats['f1_points'] += a['f1'] - b['f1']
    return groups

comparisons = {}
for ref in ('none', 'selected_one', 'damaged_two'):
    arms = [rows[f'selected_two/{seed}'] for seed in (0, 1)]
    refs = [rows[f'{ref}/{seed}'] for seed in (0, 1)]
    comparisons[ref] = dict(answers=[answer_changes(a,b) for a,b in zip(arms,refs)],
                            resource_ratio={k:mean(x[k] for x in arms)/mean(x[k] for x in refs)
                                            for k in ('step_time_s','reserved_gib')})

# The 0.15_A raw tensors and theoretical operation counts use the same two scans,
# projection sizes and tokenizer. A single replacement changes one seventh of its
# seven-layer difference. Timing cannot be inferred by the same interpolation.
flops = {}
for length, phases in cost['leading_flops']['full'].items():
    for phase, baseline in phases.items():
        seven = cost['leading_flops']['spread7'][length][phase]
        reference = sum(baseline.values())
        extra = (sum(seven.values()) - reference) / 7
        native_mixer = baseline['attention'] / 28
        count = 1 if phase == 'decode' else int(length)
        qkvo = count * sum(2*(i*o+4*(i+o)) for i,o in ((1024,2048),(1024,1024),(1024,1024),(2048,1024)))
        flops[f'{length}/{phase}'] = dict(whole_ratio=(reference+extra)/reference,
                                        layer_attention_with_projections_ratio=(qkvo+native_mixer+extra)/(qkvo+native_mixer),
                                        model_reference_flops=reference,model_candidate_flops=int(reference+extra))
lengths = [x['tokens'] for x in cost['lengths']]
assert [x['id'] for x in cost['lengths']] == [x['id'] for x in arms[0]['items']]
cache_ratio = mean(27*4*n + 1024 for n in lengths) / mean(28*4*n for n in lengths)
target = root / 'notes/인수인계/agent_reports/0.16_A_생성답과_비용.json'
target.write_text(json.dumps(dict(comparisons=comparisons,forward_flops=flops,
                                  mean_prompt_cache_ratio=cache_ratio,
                                  raw_cost='backup/cs103/results/cost_0.15_A/70df10b3209c.json',
                                  paired='backup/cs103/results/sft_0.16_A/paired.json'),
                             ensure_ascii=False,indent=2)+'\n')
