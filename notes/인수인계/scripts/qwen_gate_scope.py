"""Check gate comparisons against the actual matched evaluation IDs and quantify a read-selector ceiling."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path('backup/cs103/results')
OUT=Path('notes/인수인계/agent_reports/0.15_실제답_게이트_상한과_표준대조.json')
SOURCES={}


def load(folder,pattern):
    paths=[p for p in (ROOT/folder).glob(pattern) if 'partial' not in p.name]
    assert len(paths)==1,(folder,pattern)
    p=paths[0]
    payload=p.read_bytes();SOURCES[str(p)]=hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def compare(a,b):
    a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape==(2,128)
    d=a-b
    resamples=np.random.default_rng(151509).integers(0,128,(10000,128))
    return dict(candidate=float(a.mean()),reference=float(b.mean()),relative_percent=float(100*(a.mean()/b.mean()-1)),
                ci_difference=np.quantile(d[:,resamples].mean((0,2)),[.025,.975]).tolist(),seed_difference=d.mean(1).tolist())


def keyed(items):
    keys=[(v['id'],v['answer'],v['answer_bytes']) for v in items]
    assert len(keys)==len(set(keys))==128
    return keys


def gate_qa(task):
    a=[];b=[]
    for seed in (0,1):
        k=load('sft_0.12_K',f'{task}_content_s{seed}_e00f3ace_c5e789dc.json')
        c=load('sft_0.11_C',f'all_lora_s{seed}_e00f3ace_feb734fa.json') if task=='hotpot' else load('general_0.12_E',f'{task}_all_lora_s{seed}_e00f3ace_4345b1d5.json')
        assert (k['manifest']==c.get('manifest',c.get('dev_manifest'))) and k['seed']==c['seed']==seed
        assert keyed(k['items'])==keyed(c['items'])
        a.append(k['items']);b.append(c['items'])
    return {m:compare([[v[m] for v in s] for s in a],[[v[m] for v in s] for s in b]) for m in ('f1','em','bpb')}


def gate_wiki():
    rows=[]
    for seed in (0,1):
        k=load('sft_0.12_K',f'wikitext_content_s{seed}_e00f3ace_c5e789dc.json')
        c=load('general_0.12_E',f'wikitext_all_lora_s{seed}_e00f3ace_4345b1d5.json')
        assert k['manifest']==c['manifest'] and k['tokens']==c['tokens']==261409
        a,b=k['blocks'],c['blocks'];assert [(v['first'],v['end'],v['count']) for v in a]==[(v['first'],v['end'],v['count']) for v in b]
        rows.append(dict(candidate_ppl=k['ppl'],reference_ppl=c['ppl'],candidate_accuracy=k['token_accuracy'],reference_accuracy=c['token_accuracy']))
    return rows


def oracle(folder,standard):
    values={label:[] for label in ('two','one','off','best','standard')}
    changes=[];identifiers=[]
    for seed in (0,1):
        r=load(folder,f'two_s{seed}_e00f3ace_*.json')
        s=load(standard,f'all_lora_s{seed}_e00f3ace_*.json')
        arms=[r['items'],r['items_one'],r['items_off']]
        assert all(keyed(z)==keyed(s['items']) for z in arms)
        for label,z in zip(('two','one','off','standard'),[*arms,s['items']]):
            values[label].append([v['f1'] for v in z])
        per=np.array([values[label][-1] for label in ('two','one','off')])
        values['best'].append(per.max(axis=0))
        divergent=np.flatnonzero(per.max(axis=0)>per.min(axis=0))
        identifiers.append([r['items'][int(j)]['id'] for j in divergent])
        changes.append(len(divergent))
    return dict(best_of_three_vs_matched_standard=compare(values['best'],values['standard']),
                two_vs_matched_standard=compare(values['two'],values['standard']),
                best_of_three_vs_off=compare(values['best'],values['off']),
                number_with_any_f1_difference=changes,same_ids_by_seed=sorted(set(identifiers[0])&set(identifiers[1])))


if __name__=='__main__':
    result=dict(gate={t:gate_qa(t) for t in ('hotpot','twowiki')},wikitext=gate_wiki(),
                selector={'0.14_P':oracle('sft_0.14_P','sft_0.11_C'),'0.15_C':oracle('sft_0.15_C/two','sft_0.15_C/standard')},
                sources=SOURCES,interpretation='Post hoc. K uses an extra mixed-data gate fit. The best-of-three selector sees the test gold and is only an upper bound for these fixed predictions.')
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print({k:round(v['f1']['relative_percent'],3) for k,v in result['gate'].items()},result['wikitext'])
    for k,v in result['selector'].items():print(k,v['number_with_any_f1_difference'],len(v['same_ids_by_seed']),v['best_of_three_vs_matched_standard'])
