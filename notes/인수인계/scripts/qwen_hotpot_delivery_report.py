"""Matched real-document Hotpot training and same-weight read ablations."""
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

P='b456d442fbe5ceaae878097b3a957a5b097c5c2f9a7b3f58188d6a93ab64b676'
C='feb734fa';D='794f5f45'
TRAIN='7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416'
DEV='24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552'
OUT=Path('results/sft_0.14_T')
def build():
    rows={};inputs={};times={};ident={};initial={}
    for family,prefix,names in [('0.14_T',P[:8],('value/one','value/two','residual/two','rotated/two')),('0.11_C',C,('all_lora',))]:
        for row in names:
            name=family+'/'+row
            for seed in (0,1):
                source,_,actual=row.rpartition('/')
                f=Path('results/sft_'+family)/source/f'{actual}_s{seed}_e00f3ace_{prefix}.json'
                if not f.is_file():continue
                raw=f.read_bytes();r=json.loads(raw)
                assert r['notebook_sha'].startswith(prefix) and (r['mode'],r['host'],r['gpu'],r['row'],r['seed'])==('train','aiclass','NVIDIA RTX PRO 6000 Blackwell Server Edition',actual,seed)
                assert (r['train_manifest'],r['dev_manifest'],r['steps'],r['total_train_tokens'],len(r['items']))==(TRAIN,DEV,64,36587,128)
                if source: assert r['address_source']==source and r['write']=='delta'
                ident[name,seed]=(r['weight_sha'],r['revision'],r['order_sha'],tuple((i['id'],i['answer'],i['answer_bytes'],i['answer_tokens']) for i in r['items']))
                if r.get('standard_lora_initial_sha'):initial[name,seed]=r['standard_lora_initial_sha']
                inputs[name+str(seed)]={'file':str(f),'sha':hashlib.sha256(raw).hexdigest()}
                times[name+str(seed)]={k:r[k] for k in ('step_time_s','reserved_gib','allocated_gib','quiet_before','quiet_after')}
                rows[name,seed]=r['items']
                if name=='0.14_T/value/two':
                    for a in ('one','off'):
                        items=r['items_'+a];assert [(i['id'],i['answer'],i['answer_bytes']) for i in items]==[(i['id'],i['answer'],i['answer_bytes']) for i in r['items']]
                        rows['frozen/'+a,seed]=items
    for seed in (0,1):
        assert len({v for (n,k),v in ident.items() if k==seed})<=1
        assert len({v for (n,k),v in initial.items() if k==seed})<=1
    contrasts={}
    ix=np.random.default_rng(876).integers(0,128,(3000,128))
    for ref in sorted({n for n,k in rows if n!='0.14_T/value/two'}):
        if not all((n,s) in rows for n in (ref,'0.14_T/value/two') for s in (0,1)):continue
        con={}
        for m in ('em','f1','bpb'):
            x,y=(np.asarray([[i[m] for i in rows[n,s]] for s in (0,1)]) for n in (ref,'0.14_T/value/two'))
            delta=y-x; avg=delta.mean()
            con[m]={'reference':float(x.mean()),'candidate':float(y.mean()),'delta':float(avg),
                    'relative_pct':float(100*avg/x.mean()) if x.mean() else None,
                    'relative_pct_by_seed':(100*delta.mean(1)/x.mean(1)).tolist(),
                    'changes':delta.mean(1).tolist(),'ci95':np.quantile(delta[:,ix].mean((0,2)),[.025,.975]).tolist()}
        contrasts[ref]=con
    status=None
    needed=('0.11_C/all_lora','0.14_T/value/one','0.14_T/rotated/two','0.14_T/residual/two')
    if all(x in contrasts for x in needed):
        status={'f1_improves':all(min(contrasts[n]['f1']['changes'])>0 and contrasts[n]['f1']['ci95'][0]>0 for n in needed),
                
                'two_reads_at_same_weight':contrasts['frozen/one']['f1']['delta']>0}
    return dict(notebook_sha=P,train=TRAIN,dev=DEV,sources=inputs,cost=times,contrasts=contrasts,preregistered=status,
                p_complete=sum(n.startswith('0.14_T/') for n,k in ident))
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'hotpot_comparison.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            data=build();f=OUT/('paired_hotpot_'+P[:8]+'.json');tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False)+'\n');tmp.replace(f)
            if data['p_complete']==8 and len(data['contrasts'])==6:break
            time.sleep(12)
