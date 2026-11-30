"""Compare the fraction and depth of fully replaced Qwen3 attention layers on fixed Hotpot SFT."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from qwen_capacity_sft_report import atomic,paired,sha

VERSION='0.15_F'
SHA='e8f49a613cf1616059d5587042495c80ee2d0d5df2d57dd82797dde2256b4bac'
BASE='39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_'+VERSION)
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
LAYOUTS={'aligned':7,'shifted':7}


def submit():
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={w[4] for line in f if len(w:=line.split())==8 and w[1]=='CMD'}
        device=hashlib.sha256(f'aiclass/{GPU}/{SHA}'.encode()).hexdigest()[:12]
        for ix,(layout,nlayers) in enumerate(LAYOUTS.items()):
            folder=OUT/layout;probe=folder/f'probe_all_lora_{device}.json'
            mode='probe';cap=8.
            if probe.exists():
                r=json.loads(probe.read_bytes());assert r['notebook_sha']==SHA and r['layout']==layout and len(r['selected'])==nlayers
                assert r['steps']==2 and r['trainable']==r['grad_params']==2523136 and 0<r['reserved_gib']<=r['cap_gib']
                mode='train';cap=math.ceil((1.25*r['reserved_gib']+.25)*10)/10
            for seed in ((0,) if mode=='probe' else (0,1)):
                dest=folder/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
                job=f'basis015f_{layout}_{mode}_s{seed}_{SHA[:8]}'
                if job in known or dest.exists():continue
                env=f'NB_LAYOUT={layout},NB_MODE={mode},NB_ROW=all_lora,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
                f.write(f'-2 CMD {SHA} {VERSION} {job} {cap+2:.1f} 93 {env}\n');f.flush();known.add(job);print(job,cap,flush=True)


def report():
    gathered={};sources={};signatures={};question_ids=None;token_inputs={}
    for layout in ['none','direct','once7',*LAYOUTS]:
        expected=BASE if layout=='none' else ('ac14f091a51c812ccf6e4f1683cedfd151a00bb7975dbbf74a8700606f5ec7c1' if layout in ('direct','once7') else SHA)
        root=Path('results/sft_0.11_I') if layout=='none' else (Path('results/sft_0.15_A')/('spread7' if layout=='direct' else layout) if layout in ('direct','once7') else OUT/layout)
        for seed in (0,1):
            p=root/f'all_lora_s{seed}_e00f3ace_{expected[:8]}.json'
            if not p.exists():continue
            r=json.loads(p.read_bytes());assert r['notebook_sha']==expected and r['gpu']==GPU and r['steps']==64 and r['seed']==seed and r['trainable']==2523136
            if layout!='none':assert r['layout']==('spread7' if layout=='direct' else layout) and r['selected']==[2,6,10,14,18,22,26] and r['full_layers']==21
            sig=tuple(r[k] for k in ('weight_sha','revision','order_sha','train_manifest','dev_manifest','raw_dev','raw_train','total_train_tokens','train_answer_tokens'))
            assert signatures.setdefault(seed,sig)==sig
            ids=[(x['id'],x['answer'],x['answer_bytes']) for x in r['items']]
            if question_ids is not None:assert ids==question_ids
            question_ids=ids;assert len(ids)==128
            if layout!='none':
                before=[(x['id'],x['answer_nll']) for x in r['before_sft']];assert len(before)==16
                token_inputs[f'{layout}/{seed}']=before
            key=f'{layout}/{seed}';sources[key]=dict(path=str(p),sha256=sha(p),whole_step_s=r['step_time_s'],reserved=r['reserved_gib'],tokens=r['total_train_tokens'],trainable=r['trainable'])
            gathered[layout,seed]=np.array([[x[m] for m in ('f1','em','bpb')] for x in r['items']])
    pairs=[('aligned',comparison,.05) for comparison in ('shifted','direct','once7','none')]
    comparisons={}
    for a,b,alpha in pairs:
        if not all((key,s) in gathered for key in (a,b) for s in (0,1)):continue
        label=f'{a}-vs-{b}';comparisons[label]={}
        for i,m in enumerate(('f1','em','bpb')):
            x,y=[np.stack([gathered[key,s][:,i] for s in (0,1)]) for key in (a,b)]
            z=paired(x,y,lower=m=='bpb')
            d=(x-y)*(-1 if m=='bpb' else 1)
            draws=np.random.default_rng(150101).integers(0,d.shape[1],(10000,d.shape[1]))
            ci=np.quantile(d[:,draws].mean((0,2)),[alpha/2,1-alpha/2])
            z['decision_interval']=ci.tolist();z['coverage']=1-alpha;z['pass_preregistered']=bool(min(d.mean(1))>0 and ci[0]>0)
            comparisons[label][m]=z
    return dict(sha=SHA,sources=sources,comparisons=comparisons,before_training=token_inputs)


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.15').glob(VERSION+' *.ipynb')))==SHA
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'qwen_read_basis_015f.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            submit();count=len(list(OUT.glob('*/all_lora_s*_*.json')))
            if count!=last:
                r=report();atomic(OUT/'paired.json',r);last=count
                if count==2*len(LAYOUTS):break
            time.sleep(12)
