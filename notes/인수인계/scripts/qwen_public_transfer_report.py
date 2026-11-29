"""Paired transfer effects for completed public Qwen checkpoints and original Hotpot LoRA."""
from functools import lru_cache
from pathlib import Path
import hashlib,json,os,time,fcntl
import numpy as np

EVA='eb5f5eca1d818d5a2a0741d145259766f8161a9d228b4c7f5060c31e62d8250c'
OLD='4345b1d51224b7c5a9733dfffb85e2a790d4c7a1227fefe9b0a8033d6a6fe8ca'
SOURCES={'0.14_C':'0e8b501a23ab503d4cf0986474ce6bcf4737197f0d40c049b6252a4572dd0690',
         '0.14_E':'740ecfa853f4cbea9209d25986b82380fa1b0f1d001f1549a3e51946405355dc',
         '0.14_F':'0a1860fc1b5c212ba5457b38d652f1d371aede617cc00f3f2f10ccbb94de29c3',
         '0.13_H':'d1d95f3a33c819352aa275bb9350ba340c1528dc7ded0908ecb341017f9f0fff',
         '0.11_C':'feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'}
ARMS={'0.14_C':{'answer':('head_delta','head_endpoint')},'0.14_E':{'roles':('two','one')},
      '0.14_F':{'aligned':('two','one')},'0.13_H':{'answer':('all_lora','square'),'pair':('all_lora','square')}}
SPELL_PROFILE=os.environ.get('NB_TRANSFER_PROFILE')=='spelling'
MAIN_EVA=EVA
if SPELL_PROFILE:
    EVA='b8e07bde9ec955778c80dddf9d29e3c2390b4af7dd6e6376f56bce52c89509d7'
    SOURCES['0.14_H']='338c9404d53f51fe62ba4b23755566b498bf2d568a8c86d01bddb79b15096e59'
    ARMS={'0.14_H':{'join':('two','one')}}
LATENT_PROFILE=os.environ.get('NB_TRANSFER_PROFILE')=='latent'
if LATENT_PROFILE:
    EVA='c741dad279f5f0712a0bca62d1bdf2923a73ae4f12ddcde4889453d9ecb2ad3d'
    SOURCES['0.14_L']='387de1bccbca41611b9ae3beda46e4a6a7d77f2ce8cffe2654098b01a91ee912'
    ARMS={'0.14_L':{'roles':('learned','one')}}
HOT='0.11_C/hotpot/all_lora'
OUT=Path('results/general_public_0.14')


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@lru_cache(maxsize=100)
def parsed(path,mtime,size,task,tag,seed,evaluator):
    family,arm,row=tag.split('/')
    src=SOURCES[family];stem=f'{row}_s{seed}_e00f3ace_{src[:8]}'
    old=(tag==HOT)
    result=Path('results/sft_'+family);ck=Path('ckpt',family.split('_')[0],family+'_sft')
    if not old:result=result/arm;ck=ck/arm
    origin=result/(stem+'.json');weights=ck/(stem+'.pt')
    r=json.loads(path.read_bytes());o=json.loads(origin.read_bytes())
    assert (r['phase'],r['task'],r['row'],r['seed'],r['source_sha'],r['evaluator_sha'])==('eval',task,row,seed,src,evaluator)
    assert o['steps']==64 and r['host']==o['host']=='aiclass' and r['gpu']==o['gpu']=='NVIDIA RTX PRO 6000 Blackwell Server Edition'
    assert r['revision']==r['tokenizer_revision']==o['revision'] and r['weight_sha']==o['weight_sha'] and r['source_file_sha']==digest(origin)
    assert o['notebook_sha']==src and o['total_train_tokens']==(36587 if old else 51252)
    adapter=digest(weights)
    if not old:
        assert r['adapter_sha']==adapter and r['hotpot_anchor']['raw']==o['items'][0]['raw_generation']
        assert r['train_manifest']==o['train_manifest'] and r['train_order']==o['order_sha'] and r['standard_lora_initial_sha']==o['standard_lora_initial_sha']
    if task=='twowiki':
        rows=r['items'];ids=[(x['id'],x['answer'],x['answer_bytes'],x['answer_tokens']) for x in rows]
        assert len(rows)==len({i[0] for i in ids})==128
        den=np.ones(len(rows));matrix={k:np.asarray([x[k] for x in rows]) for k in ('f1','em','bpb')}
    else:
        rows=r['blocks'];ids=[(x['first'],x['end'],x['count']) for x in rows]
        assert ids[0][0]==1 and sum(i[2] for i in ids)==261409 and all(a[1]==b[0] for a,b in zip(ids,ids[1:]))
        cuts=np.arange(0,len(rows),16);den=np.add.reduceat([x[2] for x in ids],cuts)
        matrix={k:np.add.reduceat([v[col] for v in rows],cuts) for k,col in [('ppl','nll'),('token_accuracy','correct')]}
    draw=np.random.default_rng(140457).integers(0,len(den),(5000,len(den)))
    vals={k:np.r_[v.sum()/den.sum(),v[draw].sum(1)/den[draw].sum(1)] for k,v in matrix.items()}
    info=dict(path=str(path),sha=digest(path),training_record=str(origin),training_sha=digest(origin),adapter_sha=adapter,
              train_order=o['order_sha'],tokens=o['total_train_tokens'],trainable=o['trainable'],source_sha=src,
              train_manifest=o['train_manifest'],initial_lora=o['standard_lora_initial_sha'] if not old else None)
    key=(r['manifest'],r['dataset_sha'],r['weight_sha'],r['revision'],tuple(ids))
    return vals,info,key


def obtain(task,tag,seed):
    family,arm,row=tag.split('/');old=tag==HOT
    folder=Path('results/general_0.12_E') if old else OUT/family/arm
    eva=OLD if old else (MAIN_EVA if family=='0.14_F' else EVA)
    path=folder/f'{task}_{row}_s{seed}_e00f3ace_{eva[:8]}.json'
    if not path.exists():return
    st=path.stat();return parsed(path,st.st_mtime_ns,st.st_size,task,tag,seed,eva)


def make(task):
    groups={};raw={};records={};key=None
    tags=[HOT]+[f'{family}/{arm}/{row}' for family,goals in ARMS.items() for arm,rows in goals.items() for row in rows]
    if SPELL_PROFILE:tags.extend(['0.14_F/aligned/two','0.14_F/aligned/one'])
    for tag in tags:
        for seed in (0,1):
            found=obtain(task,tag,seed)
            if found is None:continue
            vals,source,identity=found
            if key is None:key=identity
            assert key==identity
            for k,v in vals.items():
                groups[tag,seed,k]=v;raw.setdefault(tag,{}).setdefault(str(seed),{})[k]=float(np.exp(v[0]) if k=='ppl' else v[0])
            records[f'{tag}/s{seed}']=source
    if key is None:return
    comparisons={}
    prespecified=[(t,HOT) for t in tags if t!=HOT]
    prespecified.extend([('0.14_C/answer/head_delta','0.14_C/answer/head_endpoint'),
                         ('0.14_E/roles/two','0.14_E/roles/one'),('0.14_F/aligned/two','0.14_F/aligned/one'),
                         ('0.13_H/answer/square','0.13_H/answer/all_lora'),('0.13_H/pair/square','0.13_H/pair/all_lora'),
                         ('0.13_H/pair/square','0.13_H/answer/square'),('0.13_H/pair/all_lora','0.13_H/answer/all_lora')])
    if SPELL_PROFILE:
        prespecified=[(t,HOT) for t in tags if t!=HOT]
        prespecified.extend([('0.14_H/join/two','0.14_H/single/two'),
                             ('0.14_H/join/two','0.14_H/sham/two'),
                             ('0.14_H/join/two','0.14_H/join/one'),
                             ('0.14_H/join/two','0.14_F/aligned/two'),
                             ('0.14_H/join/one','0.14_F/aligned/one')])
    if LATENT_PROFILE:prespecified=[(t,HOT) for t in tags if t!=HOT]+[('0.14_L/roles/learned','0.14_L/roles/one')]
    for a,b in prespecified:
        if not all(f'{t}/s{s}' in records for t in (a,b) for s in (0,1)):continue
        if b!=HOT:
            for s in (0,1):
                first,second=(records[f'{t}/s{s}'] for t in (a,b))
                assert first['train_order']==second['train_order'] and first['train_manifest']==second['train_manifest']
                assert first['initial_lora']==second['initial_lora'] and first['tokens']==second['tokens']
        result={}
        for k in raw[a]['0']:
            x,y=[np.stack([groups[t,s,k] for s in (0,1)]) for t in (a,b)]
            convert=np.exp if k=='ppl' else np.asarray
            v,w=convert(x.mean(0)),convert(y.mean(0));direction=-1 if k in ('bpb','ppl') else 1
            rate=direction*100*(v/w-1);each=direction*100*(convert(x[:,0])/convert(y[:,0])-1)
            low,high=np.quantile(rate[1:],[.025,.975]);signed=direction*(v-w)
            result[k]=dict(candidate=float(v[0]),reference=float(w[0]),gain_relative=float(rate[0]),seed_rel=each.tolist(),
                           relative_ci95=[float(low),float(high)],delta=float(signed[0]),delta_ci95=np.quantile(signed[1:],[.025,.975]).tolist(),
                           improved_both_seeds_with_ci=bool(min(each)>0 and low>0))
        comparisons[a+' vs '+b]=result
    return dict(evaluator=EVA,task=task,sources=records,raw=raw,comparisons=comparisons,manifest=key[0],
                evaluator_dataset=key[1],complete=len(records)==2*len(tags),notes='Paired 128 2Wiki questions or contiguous 4096-target WikiText blocks. Fixed two training seeds. Compared to Hotpot LoRA, facts SFT has 40.08% more tokens; comparisons within one family use identical training tokens and order.')


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    OUT.mkdir(exist_ok=True)
    with (OUT/('paired_latent_report.lock' if LATENT_PROFILE else 'paired_spelling_report.lock' if SPELL_PROFILE else 'paired_report.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending={'wikitext','twowiki'};last={}
        while pending:
            for task in tuple(pending):
                report=make(task)
                if report is None:continue
                stamp={k:s['sha'] for k,s in report['sources'].items()}
                if last.get(task)!=stamp:
                    dest=OUT/f'paired_{task}_{EVA[:8]}.json';tmp=dest.with_suffix('.tmp')
                    tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(dest);last[task]=stamp
                    print(task,len(stamp),report['complete'],flush=True)
                if report['complete']:pending.remove(task)
            if pending:time.sleep(25)
