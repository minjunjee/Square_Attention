"""Separate item heterogeneity, first-token competition and prefix-conditioned continuation."""
import fcntl,hashlib,json,os,time
from pathlib import Path
import numpy as np
SHA='5164a67d2b1959ae5f397a9c2b0a28c6122cf6dc9872207537ff79b319eeb10a'
OUT=Path('results/answer_path_0.15_B')
def build():
    tables={};files={}
    for s in (0,1):
        for row in ('early_two','all_lora'):
            p=OUT/f'{row}_s{s}_e00f3ace_{SHA[:8]}.json'
            if p.exists():
                b=p.read_bytes();r=json.loads(b)
                assert r['identity'][0]==SHA and r['n']==len(r['items'])==128 and r['mode']=='eval'
                tables[s,row]=r;files[f'{row}_s{s}']={'file':str(p),'sha':hashlib.sha256(b).hexdigest()}
    if len(tables)<4:return {'sha':SHA,'sources':files,'complete':False}
    pairs=[]
    for s in (0,1):
        left=tables[s,'early_two'];right=tables[s,'all_lora'];assert left['identity'][4:10]==right['identity'][4:10]
        def get(z):return [(x['id'],x['answer'],x['answer_tokens'],x['answer_bytes']) for x in z['items']]
        assert get(left)==get(right) and get(left)==get(tables[0,'early_two'])
        pairs.append(list(zip(left['items'],right['items'])))
    boot=np.random.default_rng(150002).integers(0,128,(4000,128))
    access={'f1':lambda x:x['f1'],'em':lambda x:x['em'],'bpb':lambda x:x['bpb'],'first_bpb':lambda x:x['first_bpb'],'later_bpb':lambda x:x['later_bpb'],
            'first_rank':lambda x:x['tokens'][0]['rank_low'],'first_argmax_correct':lambda x:x['tokens'][0]['argmax']==x['tokens'][0]['target'],
            'first_margin':lambda x:x['tokens'][0]['gold_minus_wrong_logit'],'gold_first_em':lambda x:x['gold_first']['em'],'wrong_first_em':lambda x:x['wrong_first']['em']}
    summary={}
    for key,fn in access.items():
        a=np.array([[fn(l) for l,r in row] for row in pairs],dtype=float);b=np.array([[fn(r) for l,r in row] for row in pairs],dtype=float);d=a-b
        summary[key]=dict(early_two=float(a.mean()),all_lora=float(b.mean()),relative_pct=float(100*(a.mean()/b.mean()-1)) if b.mean() else None,
                          per_seed_delta=d.mean(1).tolist(),ci95=np.quantile(d.mean(0)[boot].mean(1),[.025,.975]).tolist())
    assert abs(summary['bpb']['early_two']-summary['first_bpb']['early_two']-summary['later_bpb']['early_two'])<1e-5
    rows=[]
    for s,pair in enumerate(pairs):
        for l,r in pair:
            first=l['tokens'][0];right=r['tokens'][0]
            rows.append(dict(seed=s,id=l['id'],answer=l['answer'],length=l['answer_tokens'],em_lost=r['em']>l['em'],em_gained=l['em']>r['em'],f1_delta=l['f1']-r['f1'],
                       bpb_delta=l['bpb']-r['bpb'],first_bpb_delta=l['first_bpb']-r['first_bpb'],later_bpb_delta=l['later_bpb']-r['later_bpb'],
                       first_margin_delta=first['gold_minus_wrong_logit']-right['gold_minus_wrong_logit'],native_em=l['em'],gold_first_em=l['gold_first']['em'],
                       wrong_first_em=l['wrong_first']['em'],rank_early=first['rank_low'],rank_standard=right['rank_low']))
    def detail(sample):
        return dict(n=len(sample),bpb_improved=sum(x['bpb_delta']<0 for x in sample),
            first_margin_worse=sum(x['first_margin_delta']<0 for x in sample),native_correct=sum(x['native_em'] for x in sample),
            gold_forced_correct=sum(x['gold_first_em'] for x in sample),wrong_forced_correct=sum(x['wrong_first_em'] for x in sample),
            mean_bpb_delta=float(np.mean([x['bpb_delta'] for x in sample])) if sample else None)
    lost=[x for x in rows if x['em_lost']];gained=[x for x in rows if x['em_gained']]
    groups={'lost':detail(lost),'lost_multitoken':detail([x for x in lost if x['length']>=2]),'gained':detail(gained),
            'multitoken_native_wrong':detail([x for x in rows if x['length']>=2 and not x['native_em']]),'all':detail(rows)}
    return dict(sha=SHA,sources=files,complete=True,summary=summary,subgroups=groups,largest_bpb_improvements=sorted(rows,key=lambda x:x['bpb_delta'])[:12],
        largest_bpb_losses=sorted(rows,key=lambda x:-x['bpb_delta'])[:12],all_rows=rows)
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'cpu_report.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            o=build();target=OUT/('paired_'+SHA[:8]+'.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(target)
            if o['complete']:break
            time.sleep(11)
