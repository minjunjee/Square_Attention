"""Pair knowledge, token and training identities in E versus same-architecture Hotpot-SFT."""
from pathlib import Path
import hashlib,os,json,time,fcntl
import numpy as np

E='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
X='5e4ca832c1e75113533c6c511d120d2d816ff0bb67e43a43e69c5275e465851f'
OLD='4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca'
C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
D='794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3'
OUT=Path('results/general_0.13_E')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def member(task,arch,seed,new):
    eva=X if new else OLD
    tag='0.13_E' if new else ('0.11_C' if arch=='all_lora' else '0.11_D')
    base=E if new else (C if arch=='all_lora' else D);stem=f'{arch}_s{seed}_e00f3ace'
    eval_folder=OUT if new else Path('results/general_0.12_E');p=eval_folder/f'{task}_{stem}_{eva[:8]}.json'
    if not p.exists():return
    r=json.loads(p.read_bytes());folder=Path('results/sft_'+tag)/('answer' if new else '');origin=folder/f'{stem}_{base[:8]}.json';s=json.loads(origin.read_bytes())
    assert (r['phase'],r['evaluator_sha'],r['source_sha'],r['source_file_sha'],r['seed'],r['row'],r['task'])==('eval',eva,base,sha(origin),seed,arch,task)
    assert s['steps']==64 and r['gpu']==s['gpu']=='NVIDIA RTX PRO 6000 Blackwell Server Edition' and r['host']==s['host']=='aiclass'
    assert s['notebook_sha']==base and s['weight_sha']==r['weight_sha'] and r['tokenizer_revision']==r['revision']==s['revision']
    if new:
        a=Path('ckpt/0.13/0.13_E_sft/answer')/f'{stem}_{base[:8]}.pt'
        assert r['adapter_sha']==sha(a) and s['total_train_tokens']==51252
    else:assert s['total_train_tokens']==36587
    if task=='twowiki':
        items=r['items'];ids=[(i['id'],i['answer'],i['answer_tokens'],i['answer_bytes']) for i in items];den=np.ones(128)
        assert len(ids)==len(set(a[0] for a in ids))==128;vs={k:np.array([i[k] for i in items]) for k in ('f1','em','bpb')}
    else:
        blocks=r['blocks'];ids=[(i['first'],i['end'],i['count']) for i in blocks]
        assert ids[0][0]==1 and sum(i[2] for i in ids)==261409 and all(a[1]==b[0] for a,b in zip(ids,ids[1:]))
        cuts=np.arange(0,len(ids),16);den=np.add.reduceat([i[2] for i in ids],cuts)
        vs={k:np.add.reduceat([b[col] for b in blocks],cuts) for k,col in [('ppl','nll'),('token_accuracy','correct')]}
    return dict(source=str(p),sha=sha(p),base=sha(origin),train_tokens=s['total_train_tokens'],order=s['order_sha']), (r['manifest'],r['dataset_sha'],r['weight_sha'],ids),den,vs

def generate(task):
    groups={};records={};sources={};shared=None;draw=None;orders={}
    for new in (True,False):
        for arm in ('all_lora','plain','square'):
            name=('facts_' if new else 'hotpot_')+arm
            for s in (0,1):
                result=member(task,arm,s,new)
                if not result:return
                source,info,den,vs=result
                if shared is None:
                    shared=info;draw=np.random.default_rng(130522).integers(0,len(den),(5000,len(den)))
                assert shared==info
                if (s,new) in orders:assert orders[s,new]==source['order']
                orders[s,new]=source['order'];sources[name+f'_s{s}']=source
                for k,v in vs.items():
                    est=np.r_[v.sum()/den.sum(),v[draw].sum(1)/den[draw].sum(1)]
                    groups[name,s,k]=est;records.setdefault(name,{}).setdefault(str(s),{})[k]=float(np.exp(est[0]) if k=='ppl' else est[0])
    comps=[('facts_square','facts_all_lora'),('facts_square','facts_plain'),('facts_plain','facts_all_lora')]+[('facts_'+a,'hotpot_'+a) for a in ('all_lora','plain','square')]
    contrasts={}
    for a,b in comps:
        z={}
        for k in vs:
            v,w=[np.stack([groups[n,s,k] for s in (0,1)]) for n in (a,b)];fn=np.exp if k=='ppl' else np.asarray;vx,wx=fn(v.mean(0)),fn(w.mean(0))
            sign=-1 if k in ('bpb','ppl') else 1;d=sign*(vx-wx);rat=sign*100*(vx/wx-1);pr=sign*100*(fn(v[:,0])/fn(w[:,0])-1);ci=np.quantile(d[1:],[.025,.975]).tolist()
            z[k]=dict(candidate=float(vx[0]),reference=float(wx[0]),relative_gain=float(rat[0]),per_seed=pr.tolist(),relative_ci95=np.quantile(rat[1:],[.025,.975]).tolist(),signed_delta_ci95=ci,positive_both_and_ci=bool(min(pr)>0 and ci[0]>0))
        contrasts[a+'_vs_'+b]=z
    return dict(E=E,evaluator=X,original_eval=OLD,task=task,sources=sources,raw=records,manifest=shared[0],contrasts=contrasts,
                note='Cross-training comparisons also change token count 36587 to 51252. Fixed two seeds, shared paired graph-independent QA questions or contiguous 4096-token segments.')
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    OUT.mkdir(exist_ok=True)
    with (OUT/'language_transfer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending={'twowiki','wikitext'}
        while pending:
            for t in tuple(pending):
                dest=OUT/f'paired_{t}_{X[:8]}.json'
                if not dest.exists():
                    r=generate(t)
                    if not r:continue
                    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));tmp.replace(dest);print(t,flush=True)
                pending.remove(t)
            if pending:time.sleep(15)
