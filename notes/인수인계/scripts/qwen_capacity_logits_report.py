"""Pair graph variants and record endpoint/bridge preference in the actual GPU logits."""
from pathlib import Path
import hashlib,json,os,time,fcntl,statistics
import numpy as np
SHA='dec6e4276690121b74bbde7101db958884348f0d5d03022fd68a3b2c3e6c1f59'
E='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
OUT=Path('results/capacity_logits_0.13_E')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def summarize(items):
    v={(x['graph'],x['variant']):x for x in items};assert len(v)==len(items)==128
    dual=[];open_both=closed_both=original_vs_swap=middle_stays=middle_beaten_both=0
    errors=[x for x in items if x['closed_guess']==x['endpoint'] and x['open_guess']!=x['endpoint']]
    for g in range(64):
        a,b=v[g,0],v[g,1];assert (a['source'],a['middle'],a['endpoint'],b['endpoint'])==(b['source'],b['middle'],b['alternate'],a['alternate'])
        original_vs_swap+=all(z['end_minus_other_end']>0 for z in (a,b));middle_beaten_both+=all(z['end_minus_middle']>0 for z in (a,b))
        open_both+=all(z['open_guess']==z['endpoint'] for z in (a,b));closed_both+=all(z['closed_guess']==z['endpoint'] for z in (a,b));middle_stays+=all(z['open_guess']==z['middle'] for z in (a,b))
        dual.append(dict(graph=g,endpoint_switch_margin=.5*(a['end_minus_other_end']+b['end_minus_other_end']),endpoint_minus_middle=.5*(a['end_minus_middle']+b['end_minus_middle'])))
    rng=np.random.default_rng(131409);ix=rng.integers(0,64,(5000,64));stats={}
    for label in ('endpoint_switch_margin','endpoint_minus_middle'):
        arr=np.array([x[label] for x in dual]);stats[label]=dict(mean=float(arr.mean()),paired_graph_ci95=np.quantile(arr[ix].mean(1),[.025,.975]).tolist())
    return dict(questions=128,graphs=64,middle_above_end=sum(x['middle_logit']>x['end_logit'] for x in items),end_above_middle=sum(x['end_logit']>x['middle_logit'] for x in items),
       bank_right_open_wrong=len(errors),open_middle_among_errors=sum(x['open_guess']==x['middle'] for x in errors),median_C_minus_B_errors=statistics.median(x['end_minus_middle'] for x in errors) if errors else None,
       median_C_minus_B_all=statistics.median(x['end_minus_middle'] for x in items),both_variants_closed_right=closed_both,both_variants_open_right=open_both,
       both_variants_open_middle=middle_stays,both_variants_C_above_alternate_C=original_vs_swap,both_variants_C_above_B=middle_beaten_both,margins=stats,graph_values=dual)
def tick(report):
    arms=[('answer','all_lora'),('answer','plain'),('answer','square'),('mid','square'),('shuffled','square')]
    changed=False
    for obj,row in arms:
        for seed in (0,1):
            key=f'{obj}_{row}_s{seed}'
            if key in report:continue
            p=OUT/obj/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
            if not p.exists():continue
            r=json.loads(p.read_bytes());assert r['phase']=='eval' and r['canonical']==E and r['evaluator_sha']==SHA and r['objective']==obj and r['row']==row and r['seed']==seed
            org=Path('results/sft_0.13_E')/obj/f'{row}_s{seed}_e00f3ace_{E[:8]}.json';assert sha(org)==r['source_sha']
            report[key]=dict(source=str(p),source_sha=sha(p),training_sha=r['source_sha'],adapter_sha=r['adapter_sha'],tables={m:summarize(v) for m,v in r['tables'].items()});changed=True
    if changed:
        dest=OUT/f'paired_margins_{SHA[:8]}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(evaluator=SHA,canonical=E,rows=report),allow_nan=False));tmp.replace(dest);print('complete',len(report),flush=True)
    return len(report)==10
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    OUT.mkdir(exist_ok=True)
    with (OUT/'paired_margins.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);report={}
        while not tick(report):time.sleep(14)
