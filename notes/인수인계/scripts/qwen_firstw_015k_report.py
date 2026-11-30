"""Compare the estimated residual denominator with exact first-token plus W32."""
from pathlib import Path
import json
import numpy as np

SHA='4c0553ec3650a7c122ab67ee376ce3fccdd58f194ced880c42b234bc310822e9'
GATE='261e4b5e01a0c2f83c2a71e782ef88f56014208275cc95179066264b82246dcb'

def report():
    signatures={};rows={};diffs={}
    for arm,folder,digest in [('sink_value','sft_0.15_Kgate',GATE),('stream','sft_0.15_Kstream',SHA)]:
        for seed in (0,1):
            p=Path('results',folder,arm,f'all_lora_s{seed}_e00f3ace_{digest[:8]}.json')
            if not p.exists():continue
            r=json.loads(p.read_bytes())
            assert (r['seed'],r['layout'],r['notebook_sha'],r['steps'],r['trainable'])==(seed,arm,digest,64,2523136)
            signature=[r[k] for k in ('weight_sha','train_manifest','dev_manifest','order_sha','total_train_tokens','train_answer_tokens')]
            signature.append([(x['id'],x['answer']) for x in r['items']])
            assert signatures.setdefault(seed,signature)==signature and len(signature[-1])==128
            x=np.array([i['f1'] for i in r['items']])
            diffs[arm,seed]=x[16:]
            rows[f'{arm}/{seed}']=dict(f1_112=x[16:].mean(),f1_128=x.mean(),bpb=r['bpb'],em=r['em'],step_s=r['step_time_s'])
    out=dict(sha=SHA,reference=GATE,rows=rows)
    if len(rows)==4:
        d=np.stack([diffs['sink_value',s]-diffs['stream',s] for s in (0,1)])
        boot=np.random.default_rng(150115).integers(0,112,(10000,112))
        ci=np.quantile(d[:,boot].mean((0,2)),[.025,.975])
        out.update(seed_gains=d.mean(1).tolist(),ci95=ci.tolist(),passed=bool(min(d.mean(1))>0 and ci[0]>0))
    return out
if __name__=='__main__':print(json.dumps(report(),ensure_ascii=False,indent=2))
