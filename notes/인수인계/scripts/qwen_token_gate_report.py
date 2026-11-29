from pathlib import Path
import json,hashlib,math,os,time
import fcntl
import numpy as np

ROOT=Path.cwd();K='c5e789dc55335eb1289ee06a59b5361a2663de9df803c5118ec537f25cd54a52';D='794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3'
E='4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca';H='4642ce7a3c165e1fa94a9f32473deedde7f996197c8c0731d424d68ec03d274f'
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition';OUT=ROOT/'results/sft_0.12_K';ROWS=('content','constant','on','off');prefix='e00f3ace'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def path(task,row,s):
    if row in ('content','constant'):return OUT/f'{task}_{row}_s{s}_{prefix}_{K[:8]}.json'
    if row=='off':return ROOT/'results/frozen_sites_0.12_H'/f'{task}_neither_s{s}_{prefix}_{H[:8]}.json'
    if task=='hotpot':return ROOT/'results/sft_0.11_D'/f'square_s{s}_{prefix}_{D[:8]}.json'
    return ROOT/'results/general_0.12_E'/f'{task}_square_s{s}_{prefix}_{E[:8]}.json'
def member(task,row,s):
    p=path(task,row,s);v=json.loads(p.read_bytes());dfile=path('hotpot','on',s);d=json.loads(dfile.read_bytes());train=ROOT/'ckpt/0.11/0.11_D_sft'/f'square_s{s}_{prefix}_{D[:8]}.pt'
    assert v['host']=='aiclass' and v['gpu']==GPU and v['seed']==s and d['steps']==64 and d['notebook_sha']==D
    dsha=sha(dfile);cksha=sha(train);assert d['weight_sha']==v['weight_sha']
    isfit=row in ('content','constant')
    if isfit:
        assert v['mode']=='train' and v['notebook_sha']==K and v['adapter_sha']==cksha and v['source_file_sha']==dsha and v['task']==task and v['row']==row
        fit=OUT/f'fit_{row}_s{s}_{prefix}_{K[:8]}.json';f=json.loads(fit.read_bytes());assert f['gate_sha']==v['gate_sha'] and f['fit_steps']==64
        checkpoint=ROOT/'ckpt/0.12/0.12_K_sft'/f'{row}_s{s}_{prefix}_{K[:8]}.pt';assert sha(checkpoint)==v['gate_sha'];training=(v['qa_train'],v['wt_train'],v['wt_file'],f['order_sha'])
    else:
        training=None
        if row=='off':assert v['evaluator_sha']==H and v['adapter_sha']==cksha and v['source_file_sha']==dsha and v['phase']=='eval'
        elif task!='hotpot':assert v['evaluator_sha']==E and v['source_sha']==D and v['source_file_sha']==dsha and v['phase']=='eval'
    m=v['dev_manifest'] if task=='hotpot' and row=='on' else v['manifest']
    if task in ('twowiki','hotpot'):
        items=v['items'];ids=[(x['id'],x['answer'],x['answer_bytes'],x['answer_tokens']) for x in items];assert len(items)==len({x[0] for x in ids})==128
        den=np.ones(128);values={k:np.array([i[k] for i in items]) for k in ('f1','em','bpb')}
    else:
        blocks=v['blocks'];ids=[(i['first'],i['end'],i['count']) for i in blocks];assert ids[0][0]==1 and sum(x[2] for x in ids)==261409 and all(l[1]==r[0] for l,r in zip(ids,ids[1:]))
        starts=np.arange(0,len(ids),16);den=np.add.reduceat([i['count'] for i in blocks],starts);values={k:np.add.reduceat([i[col] for i in blocks],starts) for k,col in [('ppl','nll'),('token_accuracy','correct')]}
    return m,ids,den,values,training,dict(path=str(p.relative_to(ROOT)),sha=sha(p),source_d=dsha,checkpoint=cksha,gate=v.get('gate_sha'))
def calc(task):
    if not all(path(task,r,s).is_file() for r in ROWS for s in (0,1)):return None
    sets={(r,s):member(task,r,s) for r in ROWS for s in (0,1)};first=sets['content',0];sources={};data={};raw={}
    draw=np.random.default_rng(120212).integers(0,len(first[2]),(5000,len(first[2])))
    for (r,s),(m,ids,den,arrays,tr,src) in sets.items():
        assert (m,ids)==first[:2] and np.array_equal(den,first[2]);sources[f'{r}_s{s}']=src
        if tr:assert tr==first[4]
        for k,a in arrays.items():
            values=np.r_[a.sum()/den.sum(),a[draw].sum(1)/den[draw].sum(1)];data[r,s,k]=values
            raw.setdefault(r,{}).setdefault(str(s),{})[k]=float(np.exp(values[0]) if k=='ppl' else values[0])
    result={}
    for treatment,ref in [('content','constant'),('content','on'),('content','off'),('constant','on'),('constant','off')]:
        con=result.setdefault(treatment+'_vs_'+ref,{})
        for k in first[3]:
            a,b=[np.stack([data[n,s,k] for s in (0,1)]) for n in (treatment,ref)];sign=-1 if k in ('bpb','ppl') else 1
            func=np.exp if k=='ppl' else np.asarray
            x=func(a.mean(0));y=func(b.mean(0));delta=sign*(x-y);rel=sign*100*(x/y-1);per=sign*100*(func(a[:,0])/func(b[:,0])-1);ci=np.quantile(delta[1:],[.025,.975])
            con[k]=dict(value=float(x[0]),reference=float(y[0]),relative_improvement_percent=float(rel[0]),per_seed=per.tolist(),difference=float(delta[0]),difference_ci95=ci.tolist(),relative_ci95=np.quantile(rel[1:],[.025,.975]).tolist(),both_seeds_and_ci_positive=bool(min(per)>0 and ci[0]>0))
    return dict(notebook_sha=K,D=D,H=H,E=E,manifest=first[0],fixed_seeds=[0,1],sampling='같은 질문 또는 연속 4,096토큰 묶음',raw=raw,sources=sources,contrasts=result)
def atomic(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1)+'\n');os.replace(tmp,p)
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'gate_report.lock').open('a') as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reports={};needed=('hotpot','twowiki','wikitext')
        while len(reports)<3:
            for task in needed:
                if task not in reports:
                    r=calc(task)
                    if r:
                        reports[task]=r;atomic(OUT/f'paired_{task}_{K[:8]}.json',r);print('saved',task,flush=True)
            if len(reports)<3:time.sleep(20)
        def passed(task,control,metric):return reports[task]['contrasts']['content_vs_'+control][metric]['both_seeds_and_ci_positive']
        atomic(OUT/f'overall_{K[:8]}.json',dict(notebook_sha=K,question_text_tradeoff_resolved=passed('hotpot','constant','f1') and passed('wikitext','constant','ppl'),beats_fixed_extremes=passed('hotpot','off','f1') and passed('wikitext','on','ppl'),twowiki=passed('twowiki','constant','f1'),source={t:sha(OUT/f'paired_{t}_{K[:8]}.json') for t in needed}))
