"""Validate and pair direct prediction, self-generated bridge, gold bridge and wrong bridge."""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

from qwen_capacity_sft_report import atomic, paired, sha
from qwen_free_bridge_queue import ARMS, PARENTS, SHA

OUT=Path('results/free_bridge_0.14_A')


def load_checkpoint(parent, objective, row, seed):
    path=OUT/parent/objective/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
    if not path.is_file():return None
    src=Path('results/sft_'+parent)/objective/f'{row}_s{seed}_e00f3ace_{PARENTS[parent][:8]}.json'
    r=json.loads(path.read_bytes())
    assert (r['evaluator'],r['notebook_sha'],r['source_sha'],r['phase'],r['row'],r['objective'],r['seed'])==(SHA,PARENTS[parent],sha(src),'eval',row,objective,seed)
    entries={(x['graph'],x['variant']):x for x in r['rows']}
    assert len(entries)==128
    x=[entries[g,v] for g in range(64) for v in (0,1)]
    assert all(x[i]['middle']==x[i+1]['middle'] and x[i]['target']==x[i+1]['alternate'] and x[i]['alternate']==x[i+1]['target'] for i in range(0,128,2))
    def values(fn):return np.asarray([fn(it) for it in x]).reshape(64,2)
    def accuracy(branch,field='guess'):
        return values(lambda t:t[branch][field]==t['target'])
    first=values(lambda t:t['first']['guess']==t['middle'])
    direct=accuracy('direct');second=accuracy('predicted');oracle=accuracy('oracle');wrong=accuracy('wrong')
    both_links=first & oracle
    assert np.all((second==oracle)[first])
    methods={}
    for branch in ('direct','predicted','oracle','wrong'):
        extra=branch!='direct'
        methods[branch]={'open':accuracy(branch).mean(1),'open_both_edits':accuracy(branch).all(1),
                         'closed64':accuracy(branch,'closed').mean(1),
                         'changed_to_other_endpoint':values(lambda t:t[branch]['guess']==t['alternate']).mean(1),
                         'work_tokens':values(lambda t:t['prefix_tokens']+t[branch]['tokens']+(t['first']['tokens'] if extra else 0)).mean(1),
                         'shared_gpu_s':values(lambda t:t['prefix_s']+t[branch]['seconds']+(t['first']['seconds'] if extra else 0)).mean(1)}
    fixed={'first_open':int(first.sum()),'both_links_solved':int(both_links.sum()),'both_links_but_direct_wrong':int((both_links & ~direct).sum()),
           'direct_and_predicted':int((direct & second).sum()),'both_edits':int(second.all(1).sum()),
           'correct_middle_but_wrong_end':int((first & ~second).sum()),'source_and_cached_direct_same':int(values(lambda t:t['direct']['guess']==t['monolithic']).sum()),
           'wrong_moved_to_other_terminal':int(values(lambda t:t['wrong']['guess']==t['alternate']).sum())}
    return dict(data=methods,counts=fixed,source=dict(file=str(path),sha=sha(path),parent_source=sha(src),checkpoint=r['adapter_sha']),
                graph=[(z['id'],z['middle'],z['target'],z['alternate']) for z in x])


def refresh():
    output={};raws={};seen=0
    for parent,obj,row in ARMS:
        name=f'{parent}_{obj}_{row}'
        rows=[load_checkpoint(parent,obj,row,i) for i in (0,1)]
        seen+=sum(r is not None for r in rows)
        if None in rows:continue
        assert rows[0]['graph']==rows[1]['graph']
        tables={}
        for a,b in [('predicted','direct'),('predicted','wrong'),('oracle','direct'),('oracle','predicted')]:
            comparisons={}
            for metric in rows[0]['data'][a]:
                m1,m2=[np.stack([r['data'][arm][metric] for r in rows]) for arm in (a,b)]
                comparisons[metric]=paired(m1,m2,lower=metric in ('work_tokens','shared_gpu_s','changed_to_other_endpoint'))
            tables[a+'_vs_'+b]=comparisons
        counts={k:[r['counts'][k] for r in rows] for k in rows[0]['counts']}
        den=sum(counts['both_links_solved']);num=sum(counts['both_links_but_direct_wrong'])
        output[name]=dict(source=[r['source'] for r in rows],counts=counts,
                          compositionality_gap_percent=100*num/den if den else None,contrasts=tables)
        raws[parent,obj,row]=rows
    cross={}
    for parent,obj,row in ARMS:
        if row!='square':continue
        for other in ('all_lora','plain'):
            if (parent,obj,'square') not in raws or (parent,obj,other) not in raws:continue
            sq,control=raws[parent,obj,'square'],raws[parent,obj,other]
            assert sq[0]['graph']==control[0]['graph']
            for method in ('direct','predicted'):
                left,right=[np.stack([r['data'][method]['open'] for r in a]) for a in (sq,control)]
                cross[f'{parent}_{obj}_square_vs_{other}_{method}']=paired(left,right)
    return dict(evaluator=SHA,completed=seen,expected=2*len(ARMS),by_arm=output,architecture=cross,
                uncertainty='fixed two seeds sharing resampled 64 original graphs; edits stay paired')


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'report.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            count=sum(1 for _ in OUT.glob('*/*/*_s[01]_e00f3ace_'+SHA[:8]+'.json'))
            if count!=last:
                res=refresh();atomic(OUT/('paired_'+SHA[:8]+'.json'),res);last=count
                print(res['completed'],res['expected'],flush=True)
                if res['completed']==res['expected']:break
            time.sleep(15)
