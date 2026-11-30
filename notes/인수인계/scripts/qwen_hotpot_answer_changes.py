"""Distinguish unchanged answers from gains canceled by regressions on the fixed Hotpot SFT test."""
from collections import Counter
import json,re,string
from pathlib import Path
from qwen_capacity_sft_report import atomic,sha
def normalize(s):
    clean=''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(w for w in clean.split() if w not in {'the','a','an'})

def main():
    root=Path('results');stats={};sources={};common=None
    for seed in (0,1):
        p=root/'sft_0.14_P'/f'two_s{seed}_e00f3ace_051aa433.json'
        q=root/'sft_0.11_C'/f'all_lora_s{seed}_e00f3ace_feb734fa.json'
        sources[seed]=[sha(f) for f in (p,q)]
        a,b=[json.loads(f.read_bytes()) for f in (p,q)]
        assert a['train_manifest']==b['train_manifest'] and a['order_sha']==b['order_sha'] and a['steps']==b['steps']==64
        rows=a['items'];ref=b['items'];identity=[(x['id'],x['type'],x['answer']) for x in rows]
        assert identity==[(x['id'],x['type'],x['answer']) for x in ref]
        if common is not None:assert common==identity
        common=identity
        for label,control in [('standard',ref),('off',a['items_off']),('one',a['items_one'])]:
            for x,y in zip(rows,control):
                assert x['id']==y['id']
                for k in ('all',x['type'],'yes_no' if normalize(x['answer']) in ('yes','no') else 'span'):
                    g=stats.setdefault(label+'/'+k,Counter());g['n']+=1
                    g['same_text']+=normalize(x['prediction'])==normalize(y['prediction'])
                    g['both_wrong']+=x['em']==0 and y['em']==0
                    g['rescued']+=x['em']==1 and y['em']==0
                    g['lost']+=x['em']==0 and y['em']==1
                    g['both_correct']+=x['em']==1 and y['em']==1
                    g['f1_gain']+=x['f1']>y['f1'];g['f1_loss']+=x['f1']<y['f1']
                    g['f1_original_sum']+=y['f1'];g['f1_candidate_sum']+=x['f1']
    for g in stats.values():assert sum(g[k] for k in ('both_wrong','rescued','lost','both_correct'))==g['n']
    return dict(sources=sources,counts=stats,unit='128 paired questions x two fixed seeds; exploratory strata')
if __name__=='__main__':
    atomic(Path('results/sft_0.14_P/answer_changes.json'),main())
