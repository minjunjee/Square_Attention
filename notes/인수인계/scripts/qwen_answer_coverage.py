"""Find which standard-SFT errors any matched single-stage intervention corrected."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path('backup/cs103/results')
OUT = Path('notes/인수인계/agent_reports/0.15_표준_오답의_후보별_회복.json')
MODELS = {
    'standard': ('0.11_C', 'all_lora', 'feb734fa'),
    'same_state_twice': ('0.11_D', 'square', '794f5f45'),
    'early_value': ('0.12_I', 'early_two', '0b4f3961'),
    'ridge': ('0.14_P', 'two', '051aa433'),
    'context_key': ('0.14_Q/context', 'two', 'd395d169'),
    'native_value': ('0.14_T/value', 'two', 'b456d442'),
    'kda_mix': ('0.14_U', 'kda_mix', '5a7a1a4c'),
}
REFERENCE = 'standard'


def evaluate():
    hashes = {}
    summaries = {}
    examples = []
    for seed in (0, 1):
        rows = {}
        signature = None
        for name, (folder, row, rev) in MODELS.items():
            path = ROOT / ('sft_' + folder) / f'{row}_s{seed}_e00f3ace_{rev}.json'
            payload = path.read_bytes()
            data = json.loads(payload)
            hashes[str(path)] = hashlib.sha256(payload).hexdigest()
            assert data['notebook_sha'].startswith(rev) and data['row'] == row and data['seed'] == seed
            assert data['steps'] == 64 and data['total_train_tokens'] == 36587
            keys = ('weight_sha', 'revision', 'train_manifest', 'dev_manifest', 'order_sha')
            current = tuple(data[k] for k in keys)
            if signature is None:
                signature = current
            assert signature == current
            items = {x['id']: x for x in data['items']}
            assert len(items) == len(data['items']) == 128
            if REFERENCE in rows:
                assert items.keys() == rows[REFERENCE].keys()
                assert all(items[q]['answer'] == rows[REFERENCE][q]['answer'] for q in items)
            rows[name] = items
        standard = rows[REFERENCE]
        types = sorted({v['type'] for v in standard.values()})
        by_group = {}
        for group in ['all', *types]:
            ids = [q for q, x in standard.items() if group == 'all' or x['type'] == group]
            corrections = Counter()
            for q in ids:
                target = standard[q]
                good = [m for m in MODELS if rows[m][q]['em'] == 1]
                if group == 'all':
                    examples.append(dict(seed=seed, id=q, type=target['type'], answer=target['answer'],
                                         predictions={m: rows[m][q]['prediction'] for m in MODELS}))
                if target['em'] == 0:
                    for model in good:
                        corrections[model] += 1
            by_group[group] = dict(count=len(ids), standard_em=sum(standard[q]['em'] for q in ids),
                any_model_em=sum(max(r[q]['em'] for r in rows.values()) for q in ids),
                no_model_partial_credit=sum(all(r[q]['f1'] == 0 for r in rows.values()) for q in ids),
                standard_f1=statistics.mean(standard[q]['f1'] for q in ids),
                answer_key_oracle_f1=statistics.mean(max(r[q]['f1'] for r in rows.values()) for q in ids),
                corrected=dict(corrections),
                lost={m: sum(standard[q]['em'] == 1 and rows[m][q]['em'] == 0 for q in ids) for m in MODELS})
        summaries[seed] = by_group
    return dict(scope='Same pretrained Qwen3.5 weights, one Hotpot SFT stage, same inputs and order. Fixed named architectures. Post hoc oracle uses gold answers.', sources=hashes, seeds=summaries, items=examples)


if __name__ == '__main__':
    result = evaluate()
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for seed, groups in result['seeds'].items():
        print(seed, {g: [x['count'], x['standard_em'], x['any_model_em'], x['no_model_partial_credit'], round(x['standard_f1'], 4), round(x['answer_key_oracle_f1'], 4)] for g, x in groups.items()})
