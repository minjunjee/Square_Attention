"""Continue fixed Qwen checkpoints on identical real documents; score paired generated answers."""
from pathlib import Path
import fcntl, hashlib, json, math, os, time
import numpy as np
from qwen_capacity_sft_report import atomic, paired, sha

VERSION='0.15_C'
SHA='6facf072d4534475f8daadc1cbb2e211be3576aa71790b099ef4fc946828a17f'
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_'+VERSION)
ARMS={'two':'two','same_one':'one','standard':'all_lora','independent_one':'one'}


def submit():
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX)
        queue.seek(0)
        known={r[4] for line in queue if len(r:=line.split())==8 and r[1]=='CMD'}
        tag=hashlib.sha256(f'aiclass/{GPU}/{SHA}'.encode()).hexdigest()[:12]
        for arm,row in ARMS.items():
            marker=OUT/arm/f'probe_{row}_{tag}.json'
            requests=[('probe',0,6.3)]
            if marker.is_file():
                data=json.loads(marker.read_bytes())
                assert (data['notebook_sha'],data['arm'],data['host'],data['gpu'],data['steps'])==(SHA,arm,'aiclass',GPU,2)
                assert data['trainable']==data['grad_params']==(2705664 if arm=='standard' else 2822500)
                assert 0<data['reserved_gib']<=data['cap_gib']
                cap=math.ceil(10*(1.25*data['reserved_gib']+.25))/10
                requests=[('train',seed,cap) for seed in (0,1)]
            for mode,seed,cap in requests:
                name=f'warm015c_{arm}_{mode}_s{seed}_{SHA[:8]}'
                if name in known or (OUT/arm/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json').exists():continue
                env=f'NB_ARM={arm},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                assert 0<cap<=8 and cap+2<=93
                queue.write(f'-3 CMD {SHA} {VERSION} {name} {cap+2:.1f} 93 {env}\n')
                queue.flush();known.add(name)
                print(name,cap,flush=True)


def report():
    sources={};values={};orders={};stage1_orders={};questions=None
    for arm,row in {**ARMS,'direct_two':'two','direct_standard':'all_lora'}.items():
        version={'direct_two':'0.14_P','direct_standard':'0.11_C'}.get(arm,VERSION)
        digest={'direct_two':'051aa43370e4ef5e319ced1d1a73590c6a21a6ada95d01d8d96af6b7276ea4fb','direct_standard':'feb734fa'}.get(arm,SHA)
        folder=OUT/arm if version==VERSION else Path('results/sft_'+version)
        for seed in (0,1):
            path=folder/f'{row}_s{seed}_e00f3ace_{digest[:8]}.json'
            if not path.exists():continue
            r=json.loads(path.read_bytes())
            assert r['notebook_sha'].startswith(digest) and r['steps']==64 and r['gpu']==GPU and r['seed']==seed and r['row']==row
            assert r['train_manifest']=='7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416' and r['total_train_tokens']==36587
            assert orders.setdefault(seed,r['order_sha'])==r['order_sha']
            if version==VERSION:
                assert r['arm']==arm and r['stage1_tokens']==51252 and stage1_orders.setdefault(seed,r['stage1_order'])==r['stage1_order']
            ids=[(a['id'],a['answer'],a['answer_bytes']) for a in r['items']]
            assert len(ids)==128 and (questions is None or questions==ids);questions=ids
            sources[f'{arm}/{seed}']={k:r[k] for k in ('trainable','total_train_tokens','reserved_gib','step_time_s','stage1_sha','stage1_step_s') if k in r}
            sources[f'{arm}/{seed}'].update(path=str(path),sha256=sha(path))
            for label,key in [(arm,'items')]+([('frozen_one','items_one'),('frozen_off','items_off')] if arm=='two' else []):
                assert ids==[(a['id'],a['answer'],a['answer_bytes']) for a in r[key]]
                values[label,seed]=np.array([[a[m] for m in ('f1','em','bpb')] for a in r[key]])
    pairs={}
    for other in ['standard','same_one','independent_one','frozen_one','frozen_off','direct_two','direct_standard']:
        if not all((a,s) in values for a in ('two',other) for s in (0,1)):continue
        pairs[other]={m:paired(np.stack([values['two',s][:,i] for s in (0,1)]),np.stack([values[other,s][:,i] for s in (0,1)]),lower=m=='bpb') for i,m in enumerate(('f1','em','bpb'))}
    return dict(sources=sources,comparisons=pairs,preregistered=(all(pairs[ref]['f1']['pass_gate'] for ref in ('standard','same_one')) if all(ref in pairs for ref in ('standard','same_one')) else None))


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(next(Path('code/0.15').glob(VERSION+' *.ipynb')))==SHA
    OUT.mkdir(parents=True,exist_ok=True)
    with (SPOOL/'qwen_ridge_warmstart_015c.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            submit();count=len(list(OUT.glob('*/*_s?_*.json')))
            if count!=last:
                atomic(OUT/'paired.json',report());last=count
            if count==2*len(ARMS):break
            time.sleep(10)
