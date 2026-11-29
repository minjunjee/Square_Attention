"""Compare a W32 softmax window with once- and twice-read delayed memory."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from qwen_capacity_sft_report import atomic,paired,sha

VERSION='0.15_J'
SHA='57e28687fbd3886f45552999ed134f17bd2d77ab505cd48f2a0bb46d140b6ba3'
NO_WINDOW='ac14f091a51c812ccf6e4f1683cedfd151a00bb7975dbbf74a8700606f5ec7c1'
BASE='39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_'+VERSION)
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
LAYOUTS={'twice':7}


def submit():
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={w[4] for line in f if len(w:=line.split())==8 and w[1]=='CMD'}
        device=hashlib.sha256(f'aiclass/{GPU}/{SHA}'.encode()).hexdigest()[:12]
        for ix,(layout,nlayers) in enumerate(LAYOUTS.items()):
            folder=OUT/layout;probe=folder/f'probe_all_lora_{device}.json'
            mode='probe';cap=12. if nlayers<10 else 16.
            if probe.exists():
                r=json.loads(probe.read_bytes());assert r['notebook_sha']==SHA and r['layout']==layout and len(r['selected'])==nlayers
                assert r['steps']==2 and r['trainable']==r['grad_params']==2523136 and 0<r['reserved_gib']<=r['cap_gib']
                mode='train';cap=math.ceil((1.25*r['reserved_gib']+.25)*10)/10
            for seed in ((0,) if mode=='probe' else (0,1)):
                dest=folder/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
                job=f'winpos015j_{layout}_{mode}_s{seed}_{SHA[:8]}'
                if job in known or dest.exists():continue
                env=f'NB_LAYOUT={layout},NB_MODE={mode},NB_ROW=all_lora,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
                f.write(f'{-2 if ix<2 else -1} CMD {SHA} {VERSION} {job} {cap+2:.1f} 93 {env}\n');f.flush();known.add(job);print(job,cap,flush=True)


def report():
    arms={'balanced0':('0.15_A','spread7',NO_WINDOW),'balancedW':('0.15_E','twice','9381ff4488f2877ee5f7bc394a7334899d8cfefcb8438ded90bd0ba987d11f5a'),
          'protected0':('0.15_H','protected','6d4190371db43248ee4b0b44b8f119d36de209240087cd2f5fc32c6cf9720aab'),'protectedW':(VERSION,'twice',SHA),'native':('0.11_I','',BASE)}
    ids=None;sigs={};mat={};sources={}
    for arm,(ver,row,digest) in arms.items():
        scores=[]
        for seed in (0,1):
            path=Path('results')/('sft_'+ver)/row/f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json'
            if not path.is_file():continue
            r=json.loads(path.read_bytes());assert r['notebook_sha']==digest and r['steps']==64 and r['seed']==seed and r['trainable']==2523136 and r['gpu']==GPU
            if row:
                expected=[4,5,10,20,23,24,25] if arm.startswith('protected') else [2,6,10,14,18,22,26]
                assert r['selected']==expected and r['full_layers']==21
            sig=tuple(r[k] for k in ('weight_sha','revision','order_sha','train_manifest','dev_manifest','raw_dev','raw_train','total_train_tokens','train_answer_tokens'))
            assert sigs.setdefault(seed,sig)==sig
            keys=[(x['id'],x['answer'],x['answer_bytes']) for x in r['items']]
            if ids is None:ids=keys
            assert keys==ids and len(keys)==128
            scores.append([[x[m] for m in ('f1','em','bpb')] for x in r['items']])
            sources[f'{arm}/{seed}']=dict(path=str(path),sha256=sha(path),step_time_s=r['step_time_s'],reserved_gib=r['reserved_gib'])
        if len(scores)==2:mat[arm]=np.array(scores)
    result={'sha':SHA,'sources':sources,'arm_means':{k:v.mean(axis=(0,1)).tolist() for k,v in mat.items()},'metric_order':['f1','em','bpb']}
    if len(mat)==5:
        ix=np.random.default_rng(150510).integers(0,128,(10000,128));out={}
        contrasts=dict(interaction=(mat['protectedW']-mat['protected0'])-(mat['balancedW']-mat['balanced0']),
                       protected_window=mat['protectedW']-mat['protected0'],balanced_window=mat['balancedW']-mat['balanced0'],
                       standard=mat['protectedW']-mat['native'])
        for k,d in contrasts.items():
            lo,hi=np.quantile(d.mean(axis=0)[ix].mean(axis=1),[.025,.975],axis=0);out[k]={}
            for i,m in enumerate(('f1','em','bpb')):
                means=d[:,:,i].mean(axis=1)
                direction='positive' if min(means)>0 and lo[i]>0 else 'negative' if max(means)<0 and hi[i]<0 else 'unresolved'
                out[k][m]=dict(delta=d[:,:,i].mean(),per_seed=means.tolist(),ci95=[lo[i],hi[i]],direction=direction)
        result['contrasts']=out;result['primary_direction']=out['interaction']['f1']['direction']
    return result

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.15').glob(VERSION+' *.ipynb')))==SHA
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'window_position_015j.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);previous=None
        while True:
            submit();r=report()
            if r['sources']!=previous:
                atomic(OUT/'paired.json',r);previous=r['sources'];print(list(previous),flush=True)
            if 'primary_direction' in r:break
            time.sleep(12)
