"""Compare four matching readout routes and same-checkpoint interventions, clustered by graph."""
import fcntl,hashlib,json,os,time
from pathlib import Path
import numpy as np

C='387de1bccbca41611b9ae3beda46e4a6a7d77f2ce8cffe2654098b01a91ee912'
H='d1d95f3a'
DIR=Path('results/sft_0.14_L')
ARM=('learned','constant','shuffled','one')
TRAIN='2ff49ca5996e72eb188f5befdf491beddc23b071009375590d11435458da683b'
J='9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc'


def summary(raw):
    stat={}
    for n in (16,64):
        groups={(x['graph'],x['hops'],x['variant']):x for x in raw if x['size']==n}
        assert len(groups)==256
        pair=lambda h,g:[groups[g,h,v] for v in (0,1)]
        metrics={}
        for g in range(64):
            one,two=pair(1,g),pair(2,g)
            assert [r['mid'] for r in one]==[r['mid'] for r in two] and one[0]['mid']==one[1]['mid']
            assert two[0]['end_target']!=two[1]['end_target']
            assert all(i['target']==i['mid'] for i in one) and all(i['target']==i['end_target'] for i in two)
            add=lambda k,v:metrics.setdefault(k,[]).append(float(v))
            add('four_within_128',all(x['combined_guess']==x['target'] for x in one+two))
            add('four_open',all(x['open_correct'] for x in one+two))
            add('four_BC_margin_positive',all(x['margin']>0 for x in one+two))
            for name,rr in [('one',one),('two',two)]:
                add(name+'_open',np.mean([r['open_correct'] for r in rr]))
                add(name+'_within_128',np.mean([r['combined_guess']==r['target'] for r in rr]))
                add(name+'_margin',np.mean([r['margin'] for r in rr]))
                if 'mid_logit' in rr[0]:
                    add(name+'_B_logit',np.mean([r['mid_logit'] for r in rr]))
                    add(name+'_C_logit',np.mean([r['end_logit'] for r in rr]))
                add(name+'_open_B',np.mean([r['open_guess']==r['mid'] for r in rr]))
        stat[str(n)]={k:np.array(v) for k,v in metrics.items()}
    return stat


def paired(a,b):
    d=a-b;sample=np.random.default_rng(876).integers(0,d.shape[1],(3000,d.shape[1]))
    lo,hi=np.quantile(d[:,sample].mean((0,2)),(.025,.975));ref=float(b.mean())
    return dict(candidate=float(a.mean()),reference=ref,delta=float(d.mean()),relative_pct=float(100*d.mean()/ref) if ref else None,
                ci95=[float(lo),float(hi)],per_seed=d.mean(1).tolist())


def report():
    data={};sources={};ident={};times={}
    def add(label,seed,raw,hot):
        data[label,seed]=summary(raw)
        if hot is not None:
            data[label,seed]['Hotpot']={k:np.asarray([x[k] for x in hot]) for k in ('f1','em','bpb')}
    for family,rows,prefix in [('0.14_L',ARM,C[:8]),('0.13_H',('all_lora','plain','square'),H)]:
        for row in rows:
            for seed in (0,1):
                p=Path('results/sft_'+family)/('roles' if family=='0.14_L' else 'answer')/f'{row}_s{seed}_e00f3ace_{prefix}.json'
                if not p.is_file():continue
                raw=p.read_bytes();r=json.loads(raw)
                assert r['mode']=='train' and r['host']=='aiclass' and r['gpu']=='NVIDIA RTX PRO 6000 Blackwell Server Edition' and r['steps']==64
                assert r['notebook_sha'].startswith(prefix) and r['train_manifest']==TRAIN and r['j_manifest']==J
                assert r['total_train_tokens']==51252 and (len(r['items']),len(r['recall']),len(r['same_start']))==(128,512,256)
                ident[family,row,seed]=(r['weight_sha'],r['revision'],r['order_sha'],r['train_manifest'],r['dev_manifest'],
                    r['standard_lora_initial_sha'],tuple((x['id'],x['answer']) for x in r['items']),
                    tuple((x['id'],x['target']) for x in r['same_start']))
                label=family+'/'+row;sources[label+str(seed)]={'path':str(p),'sha256':hashlib.sha256(raw).hexdigest()}
                joined=r['same_start']+[x for x in r['recall'] if x['hops']==2]
                add(label,seed,joined,r['items'])
                times[label+str(seed)]=dict(median_shared_step_seconds=r['step_time_s'],peak_reserved_gib=r['reserved_gib'],quiet_before=r['quiet_before'],quiet_after=r['quiet_after'])
                if family=='0.14_L' and row=='learned':
                    for kind in ('off','empty','constant','one'):
                        x=r['same_start_'+kind]
                        assert [(i['id'],i['target']) for i in x]==[(i['id'],i['target']) for i in r['same_start']]
                        add('frozen/'+kind,seed,x+[a for a in r['recall_'+kind] if a['hops']==2],None)
    for seed in (0,1):
        assert len({v for (f,n,s),v in ident.items() if s==seed})<=1
    pairs={}
    for label in sorted({n for n,s in data} - {'0.14_L/learned'}):
        if not all((v,s) in data for v in (label,'0.14_L/learned') for s in (0,1)):continue
        entry={}
        for task,metrics in data[label,0].items():
            entry[task]={k:paired(*[np.stack([data[v,s][task][k] for s in (0,1)]) for v in ('0.14_L/learned',label)]) for k in metrics}
        pairs[label]=entry
    gates=None
    if all(x in pairs for x in ('0.14_L/one','0.14_L/shuffled','0.14_L/constant','frozen/one','frozen/empty')):
        signal=[pairs[x]['64']['four_within_128'] for x in ('0.14_L/one','0.14_L/shuffled','0.14_L/constant')]
        gates={'structural_signal': all(q['delta']>=.05 and q['ci95'][0]>0 and min(q['per_seed'])>0 for q in signal),
               'beats_same_weight_one':pairs['frozen/one']['64']['four_within_128']['delta']>0,
               'beats_same_weight_empty':pairs['frozen/empty']['64']['four_within_128']['delta']>0}
        if '0.13_H/all_lora' in pairs:gates['natural_F1_at_least_standard']=pairs['0.13_H/all_lora']['Hotpot']['f1']['delta']>=0
    return dict(notebook_sha=C,train_manifest=TRAIN,j_manifest=J,sources=sources,preregistered=gates,contrasts=pairs,cost=times,
                completed_014l=sum(f=='0.14_L' for f,n,s in ident),completed_013h=sum(f=='0.13_H' for f,n,s in ident))


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    DIR.mkdir(exist_ok=True,parents=True)
    with (DIR/'latent_report.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dst=DIR/f'paired_roles_{C[:8]}.json'
        while True:
            res=report()
            tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(res,allow_nan=False)+'\n');tmp.replace(dst)
            if (res['completed_014l'],res['completed_013h'])==(8,6):break
            time.sleep(17)
