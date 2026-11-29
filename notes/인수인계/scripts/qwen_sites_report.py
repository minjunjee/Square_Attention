"""CPU audit of 0.11_G using the trained C adapters and the original per-question outputs."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
G='594fc42d2afed669d552882ab976a1be8d71fe0d70ec251b1f97067c9f5d12f8'
REV='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68'
TRAIN='7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416'
DEV='24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552'
WEIGHT='c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c'
ARMS=('both','only8','only20','neither')
FIELDS=('f1','em','bpb')
OUT=Path('results/sites_0.11_G')

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):return json.loads(path.read_bytes())

def save(path, data):
    # fsync the new independent file before exposing it to dashboard readers.
    body=json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
    if path.is_file() and path.read_text()==body:return
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        stream.write(body);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)
    print('saved',path,flush=True)

def trained_alpha(ckpath,source,expected,path):
    actual_sha=digest(ckpath)
    idn={'identity':expected,'weights_sha256':actual_sha,'source_sha256':digest(source),'step':64}
    if path.exists():
        r=read(path);assert r['verified']==idn
        return actual_sha,r
    import torch
    assert not torch.cuda.is_initialized()
    record=read(source)
    ck=torch.load(ckpath,map_location='cpu',weights_only=True,mmap=True)
    assert ck['step']==64 and ck['identity']==expected and ck['order']==record['order_sha']
    keys={k for k in ck['master'] if k.endswith('.square_alpha')};assert len(keys)==2
    heads={}
    for layer in (8,20):
        name,=[k for k in keys if k.endswith(f'.layers.{layer}.linear_attn.square_alpha')]
        t=ck['master'][name];v=record['read_end'][str(layer)]['alpha']
        assert t.shape==(16,) and t.dtype==torch.float32 and len(v)==16 and torch.isfinite(t).all()
        assert torch.equal(t,torch.tensor(v,dtype=t.dtype)),f'alpha mismatch at layer {layer}'
        heads[str(layer)]={'master_name':name,'alpha':t.tolist(),'nonzero_heads':int(torch.count_nonzero(t)),'end_residual_over_base':record['read_end'][str(layer)]['residual_over_base']}
    result={'verified':idn,'checkpoint':str(ckpath),'source':str(source),'layers':heads}
    save(path,result);return actual_sha,result

def score_rows(arrays,indices):
    import numpy as np
    early=arrays['only8'];late=arrays['only20'];d=late-early
    unit=1 if arrays['metric']=='bpb' else 100
    sign=-1 if arrays['metric']=='bpb' else 1
    correction=sign*100*(late.mean()/early.mean()-1) if early.mean()!=0 else None
    draws=d[indices].mean(axis=1)
    return {'scores':{k:float(arrays[k].mean()*unit) for k in ARMS},'unit':'bits/byte' if unit==1 else 'points','only20_minus_only8':float(d.mean()*unit),'only20_vs_only8_relative_improvement_pct':None if correction is None else float(correction),'paired_95':(unit*np.quantile(draws,[.025,.975])).tolist(),'improved_questions':int((sign*d>0).sum()),'worsened_questions':int((sign*d<0).sum()),'unchanged_questions':int((d==0).sum())}

def audit_seed(seed,host,gpu,token):
    import numpy as np
    key=f'square_s{seed}_{token}_{C[:8]}'
    src=Path('results/sft_0.11_C')/(key+'.json');ck=Path('ckpt/0.11/0.11_C_sft')/(key+'.pt')
    if not src.is_file():return None
    expected=[C,REV,host,gpu,TRAIN,DEV,'square',seed];r=read(src)
    assert r['identity']==expected and r['mode']=='train' and r['steps']==64 and r['trainable']==24608 and r['weight_sha']==WEIGHT and len(r['items'])==128
    stem=key+'_'+G[:8];sha,alpha=trained_alpha(ck,src,expected,OUT/(stem+'_alpha_audit.json'))
    ident=[G,*expected,sha];paired=OUT/(stem+'_paired.json')
    if not paired.is_file():return None
    result=read(paired);assert result['identity']==ident and result['N']==128 and result['host']==host and result['gpu']==gpu
    data={};sources={str(src):digest(src),str(ck):sha,str(paired):digest(paired)}
    ref=[(x['id'],x['answer'],x['type'],x['answer_tokens'],x['answer_bytes']) for x in r['items']]
    assert len({x[0] for x in ref})==128
    for cond in ARMS:
        path=OUT/(stem+'_'+cond+'.json');arm=read(path);assert arm['identity']==ident and arm['condition']==cond
        items=arm['items'];assert [(x['id'],x['answer'],x['type'],x['answer_tokens'],x['answer_bytes']) for x in items]==ref
        for x in items:
            assert all(math.isfinite(x[k]) for k in FIELDS) and x['answer_bytes']==len((' '+x['answer']).encode()) and math.isclose(x['bpb'],x['nll']/math.log(2)/x['answer_bytes'],abs_tol=1.e-8)
        sources[str(path)]=digest(path);data[cond]=items
    for new,old in zip(data['both'],r['items']):
        assert all(new[k]==old[k] for k in ('id','answer','prediction','raw_generation','em','f1')) and abs(new['nll']-old['nll'])<1.e-4
    ix=np.random.default_rng(876).integers(0,128,size=(3000,128));metrics={};values={}
    for f in FIELDS:
        arr={k:np.array([x[f] for x in data[k]],dtype=float) for k in ARMS}
        est=score_rows({**arr,'metric':f},ix);factor=1 if f=='bpb' else 100
        assert np.allclose(est['paired_95'],factor*np.array(result['metrics'][f]['late_minus_early']['ci95']),rtol=0,atol=1.e-9)
        assert abs(est['only20_minus_only8']-factor*result['metrics'][f]['late_minus_early']['mean'])<1.e-9
        metrics[f]=est;values[f]=arr
    raw=OUT/(stem+'_audited_raw.json');save(raw,{'identity':ident,'input_sha256':sources,'alpha_audit':alpha,'items':data})
    return {'seed':seed,'metrics':metrics,'raw':str(raw),'raw_sha256':digest(raw)},values,ref

def publish():
    import numpy as np
    host=os.uname().nodename;gpu='NVIDIA GB10' if host=='penguin' else 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
    token=hashlib.sha256(f'{host}/{gpu}'.encode()).hexdigest()[:8]
    seeds={s:t for s in (0,1) if (t:=audit_seed(s,host,gpu,token)) is not None}
    report={'G_sha':G,'C_sha':C,'host':host,'gpu':gpu,'seeds':[t[0] for t in seeds.values()],'decision':'두 시드 대기','interpretation':'같은 장치 기종·같은 시드 안에서 학습된 두 LoRA를 유지한 128문항의 계수 소거 효과. 위치 판정은 생성 F1만 사용.','pooled':{}}
    if len(seeds)==2:
        assert seeds[0][2]==seeds[1][2]
        ci=[t[0]['metrics']['f1']['paired_95'] for t in seeds.values()]
        report['decision']='20번만 켠 조건 우세' if all(lo>0 for lo,hi in ci) else '8번만 켠 조건 우세' if all(hi<0 for lo,hi in ci) else '위치 미정'
        # Fixed two trained seed mean. Resample the same question, and optionally the two seeds, in every arm.
        rng=np.random.default_rng(876);ix=rng.integers(0,128,size=(3000,128));si=rng.integers(0,2,size=(3000,2))
        for f in FIELDS:
            counts={k:np.stack([seeds[s][1][f][k] for s in (0,1)]) for k in ARMS}
            summary=score_rows({**{k:v.mean(0) for k,v in counts.items()},'metric':f},ix)
            delta=counts['only20']-counts['only8'];draw=delta[si[:,:,None],ix[:,None,:]].mean(axis=(1,2));factor=1 if f=='bpb' else 100
            summary['seed_and_question_paired_95']=(factor*np.quantile(draw,[.025,.975])).tolist();report['pooled'][f]=summary
    save(OUT/f'position_summary_{token}_{G[:8]}.json',report)
    # penguin currently schedules seed 1 only. Continue watching if seed 0 arrives later.
    return len(seeds)==2

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    nb,=Path('code/0.11').glob('0.11_G *.ipynb');assert digest(nb)==G
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'position_summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if '--watch' in sys.argv:
            while not publish():time.sleep(30)
        else:publish()
