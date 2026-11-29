"""Pre-registered, graph-paired statistics for Qwen's shared lexical address experiment."""
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

G='73caef29aea72f888479f50ea207e8d35ef82907fac4d841818985aeed98fbca'
E='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
REV='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68'
WEIGHTS='c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c'
TRAIN='fbfce9ee76e97ab59512c8496075d5c7e7d794cc401cc4a7657d12b73d542980'
J='9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc'
HOT='24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552'
DEVICE='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARMS=('two','one','rotated','raw_two')
OUT=Path('results/sft_0.13_G')


def middles():
    from transformers import AutoTokenizer
    source=next(Path('code/0.13').glob('0.13_G *.ipynb'))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==G
    text=''.join(json.loads(source.read_bytes())['cells'][6]['source'])
    scope={}
    exec(text[:text.index('@torch.no_grad()')],scope)
    root=Path('/data/daehan/hf_home/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots')/REV
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    rows,bank=scope['make_graphs'](tok)
    canonical=json.dumps([rows,bank],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    assert hashlib.sha256(canonical).hexdigest()==J
    expected={}
    for r in rows:
        if r['hops']!=2:continue
        prompt=tok.decode(r['ids'],clean_up_tokenization_spaces=False)
        step=re.search(r'Follow exactly 2 links from (\w+)\.',prompt).group(1)
        arrows=dict(re.findall(r'^(\w+) -> (\w+)$',prompt,re.M))
        through, target=arrows[step],arrows[arrows[step]]
        mid=tok.encode(' '+through,add_special_tokens=False)
        assert len(mid)==1 and tok.encode(' '+target,add_special_tokens=False)==[r['target']]
        expected[r['id']]=mid[0]
    return expected


def load(family,row,seed):
    sha=G if family=='G' else E
    p=Path('results/sft_0.13_'+family)/'answer'/f'{row}_s{seed}_e00f3ace_{sha[:8]}.json'
    if not p.exists():return None
    r=json.loads(p.read_bytes())
    assert (r['notebook_sha'],r['revision'],r['weight_sha'],r['host'],r['gpu'],r['mode'],r['row'],r['seed'],r['steps'])==(sha,REV,WEIGHTS,'aiclass',DEVICE,'train',row,seed,64)
    assert (r['train_manifest'],r['dev_manifest'],r['j_manifest'],r['total_train_tokens'])==(TRAIN,HOT,J,51252)
    assert (len(r['recall']),len(r['items']),r['train_questions'])==(512,128,256)
    return r


def vectors(items, size, hops, bridge):
    rs={(a['graph'],a['variant']):a for a in items if (a['size'],a['hops'])==(size,hops)}
    assert len(rs)==128
    pair=[[rs[i,v] for v in (0,1)] for i in range(64)]
    assert all(a['target']!=b['target'] for a,b in pair)
    v={m:np.array([[x[m] for x in r] for r in pair]) for m in ('closed_correct','open_correct','nll','rank')}
    out={k:x.mean(1) for k,x in v.items()}
    out.update(closed_pair=v['closed_correct'].min(1),open_pair=v['open_correct'].min(1))
    if hops==2:
        out['open_is_intermediate']=np.array([[x['open_guess']==bridge[x['id']] for x in r] for r in pair]).mean(1)
        out['closed_right_open_wrong_mid']=np.array([[bool(x['closed_correct'] and not x['open_correct'] and x['open_guess']==bridge[x['id']]) for x in r] for r in pair]).mean(1)
        out['closed_right_open_wrong']=np.array([[bool(x['closed_correct'] and not x['open_correct']) for x in r] for r in pair]).mean(1)
    return out


def contrast(candidate,baseline):
    d=candidate-baseline
    sample=np.random.default_rng(876).integers(0,d.shape[1],(3000,d.shape[1]))
    low,high=np.quantile(d[:,sample].mean((0,2)),(.025,.975))
    base=float(baseline.mean());diff=float(d.mean())
    return dict(reference=base,candidate=float(candidate.mean()),delta=diff,relative_pct=(100*diff/base if base else None),
                ci95=[float(low),float(high)],delta_by_seed=d.mean(1).tolist())


def build(bridge):
    runs={};views={};rows=[];source={}
    for family,names in [('G',ARMS),('E',('all_lora','plain','square'))]:
        for arm in names:
            for seed in (0,1):
                r=load(family,arm,seed)
                if r is None:continue
                label=family+'/'+arm
                source[label+str(seed)]=r['identity']
                runs[label,seed]=r
                views[label,seed]=r['recall']
                if label=='G/two':
                    for alt in ('one','rotated','raw_two'):
                        views['G/frozen_'+alt,seed]=r['recall_'+alt]
    ids=lambda a:[(r['id'],r['target']) for r in a]
    stats={}
    for (name,seed),items in views.items():
        if not any(n=='G/two' for n,s in runs):continue
        base=runs.get(('G/two',seed))
        if base is None:continue
        origin=runs.get((name,seed),base)
        assert (origin['standard_lora_initial_sha'],origin['order_sha'],origin['answer_bank'])==(base['standard_lora_initial_sha'],base['order_sha'],base['answer_bank'])
        assert ids(items)==ids(base['recall'])
        stat={f'links_{size}_{hop}':vectors(items,size,hop,bridge) for size in (16,64) for hop in (1,2)}
        if (name,seed) in runs:
            assert [(x['id'],x['answer']) for x in origin['items']]==[(x['id'],x['answer']) for x in base['items']]
            stat['Hotpot']={m:np.array([a[m] for a in origin['items']]) for m in ('f1','em','bpb')}
        stats[name,seed]=stat
    pairs={}
    for ref in ('G/one','G/rotated','G/raw_two','G/frozen_one','G/frozen_rotated','G/frozen_raw_two','E/all_lora','E/plain','E/square'):
        if not all((x,s) in stats for x in ('G/two',ref) for s in (0,1)):continue
        entry={}
        for task,met in stats[ref,0].items():
            entry[task]={m:contrast(*[np.stack([stats[row,s][task][m] for s in (0,1)]) for row in ('G/two',ref)]) for m in met}
        pairs[ref]=entry
    claim=None
    if all(ref in pairs for ref in ('G/one','G/rotated','G/frozen_one')):
        gates=[]
        for ref in ('G/one','G/rotated'):
            m=pairs[ref]['links_64_2']['closed_pair']
            retention=pairs[ref]['links_64_1']['closed_correct']['delta']
            gates.append(m['delta']>=.05 and m['ci95'][0]>0 and min(m['delta_by_seed'])>0 and retention>=-.02)
        claim=dict(adopt=all(gates),frozen_two_beats_one=pairs['G/frozen_one']['links_64_2']['closed_pair']['delta']>0)
    return dict(notebook_sha=G,baseline_sha=E,J=J,train=TRAIN,Hotpot=HOT,sources=source,
                primary=claim,comparisons=pairs,completed_g=sum(n.startswith('G/') for n,s in runs),
                completed_e=sum(n.startswith('E/') for n,s in runs),
                bootstrap='3000 repeats, seed 876; fixed two training seeds, common graph IDs for original/counterfactual')


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'report.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bridge=middles()
        target=OUT/f'paired_answer_{G[:8]}.json'
        while True:
            row=build(bridge)
            if row['completed_g'] or row['completed_e']:
                tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(target)
            if (row['completed_g'],row['completed_e'])==(8,6):break
            time.sleep(20)
