"""Continuously publish native snapshot scores and paired one-versus-eight-read estimates."""
import json
import sys
import time
import os
import fcntl
from pathlib import Path
import numpy as np

BASE='15781509312e648e2d87f0a425bde4c6c56509ea1225946acc0141b845d03fbe'
ONE='a80a3f487f95fc2a125b43bc25ddf8a962ca6ec4d506227356155d098dbb956a'
TASKS={'hotpotqa':('em','f1'),'piqa':('acc','acc_norm'),'arc_easy':('acc','acc_norm'),'arc_challenge':('acc','acc_norm'),'hellaswag':('acc','acc_norm')}
OUT=Path('results/eval_0.10_C_snapshot')

def diff(metric,one,eight):
    a=np.array([[v[metric] for v in r['samples']] for r in one],dtype=float)
    b=np.array([[v[metric] for v in r['samples']] for r in eight],dtype=float)
    delta=b-a
    assert a.shape==b.shape and a.shape[1]==32
    rng=np.random.default_rng(20261130)
    resampled=delta[:,rng.integers(0,32,(10000,32))].mean(axis=(0,2))
    x,y=float(a.mean()),float(b.mean())
    return {'one':x,'eight':y,'eight_minus_one_pp':100*(y-x),'relative_improvement_pct':100*(y/x-1) if x else None,'fixed_seed_paired_question_95_pp':(100*np.quantile(resampled,[.025,.975])).tolist(),'gained_items':int((delta>0).sum()),'lost_items':int((delta<0).sum()),'equal_items':int((delta==0).sum())}

def publish():
    data={};summary=[]
    for sha in (BASE,ONE):
        for p in sorted((OUT/sha[:8]/'cs103').glob('step*/*/*/*/first32/*.json')):
            r=json.loads(p.read_bytes());i=r['identity'];t=r['task'];assert i['notebook']==sha and t in TASKS and len(r['items'])==len(r['samples'])==r['n']==32 and r['limit']==32
            assert r['validation']['identity']==i and abs(r['validation']['measured']-i['best_loss'])<=.002
            key=sha,i['step'],i['seed'],t;assert key not in data
            data[key]=(r,str(p))
            summary.append(dict(snapshot_step=i['step'],training_row=i['row'],seed=i['seed'],read_hops=1 if sha==ONE or i['row']=='stack_nowin' else 8,task=t,n=32,scores=r['metrics'],source=str(p),training_loss_difference=r['validation']['measured']-i['best_loss']))
    paired=[]
    for t,fields in TASKS.items():
        all_seeds=[]
        for seed in (0,1):
            if {(BASE,429,seed,t),(ONE,429,seed,t)}<=data.keys():
                a,pa=data[ONE,429,seed,t];b,pb=data[BASE,429,seed,t]
                src={k:v for k,v in a['identity'].items() if k not in {'notebook','read_hops','training_validation_hops','reference_notebook'}}
                assert a['read_hops']==a['identity']['read_hops']==1 and a['identity']['training_validation_hops']==8 and a['identity']['reference_notebook']==BASE
                assert src=={k:v for k,v in b['identity'].items() if k!='notebook'} and a['gpu']==b['gpu'] and a['items_sha256']==b['items_sha256'] and a['items']==b['items']
                for i,j in zip(a['samples'],b['samples']):
                    if t=='hotpotqa':assert i['question_prompt']==j['question_prompt'] and i['answer']==j['answer']
                    else:assert i['target']==j['target'] and i['arguments']==j['arguments']
                all_seeds.append((seed,a,b,pa,pb))
        for group in [[s] for s in all_seeds]+([all_seeds] if len(all_seeds)==2 else []):
            seeds,a,b,pa,pb=zip(*group);assert all(x['items']==a[0]['items'] for x in a)
            paired.append(dict(task=t,seeds=seeds,n=32,metrics={m:diff(m,a,b) for m in fields},one_sources=pa,eight_sources=pb))
    result=dict(native_notebook=BASE,one_read_notebook=ONE,split='first 32 fixed questions per task',complete=len(summary)==35,standalone=summary,same_checkpoint_429=paired)
    out=OUT/'answer_scores_32.json';out.parent.mkdir(parents=True,exist_ok=True)
    body=json.dumps(result,ensure_ascii=False,indent=1)+'\n'
    if not out.exists() or out.read_text()!=body:
        tmp=out.with_name(out.name+f'.{os.getpid()}.tmp');tmp.write_text(body);os.replace(tmp,out)
        print(f'published {len(summary)}/35 scores; {len(paired)} paired summaries',flush=True)
    return result['complete']

if __name__=='__main__':
    if '--watch' in sys.argv:
        with (OUT/'answer_scores_32.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while not publish():time.sleep(20)
    else:publish()
