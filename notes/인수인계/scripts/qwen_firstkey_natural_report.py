"""Question-paired inference for the frozen first-token experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np

OUT=Path('results/mass_0.15_Knatural')
SHA='5af334688b072d5c4c7bec3beaf85832916c4f1e810381170ac7c18e8d735ad1'

def summarize():
    p=OUT/f'heldout_{SHA[:8]}.json'
    d=json.loads(p.read_bytes())
    assert d['sha']==SHA and len(d['train_ids'])==32 and len(d['dev_ids'])==112
    assert not set(d['train_ids'])&set(d['dev_ids'])
    rows={(r['id'],r['style'],r['fit']):r for r in d['rows']}
    assert len(rows)==112*4
    draws=np.random.default_rng(150113).integers(0,112,(10000,112))
    out=dict(sha=SHA,file_sha=hashlib.sha256(p.read_bytes()).hexdigest(),dev_distinct_first_tokens=d['dev_distinct_first_tokens'],
             dev_already_read=d['dev_already_read'],scores={})
    for style in ('natural','read'):
        for fit in ('natural','read'):
            def measurements(k):
                return np.array([rows[i,style,fit][k] for i in d['dev_ids']])
            plain,sink=measurements('plain_mae'),measurements('sink_mae')
            assert plain.shape==sink.shape==(112,7,3)
            diff=(plain-sink).mean((1,2))
            ci=np.quantile(diff[draws].mean(1),[.025,.975])
            out['scores'][style+'/'+fit]=dict(plain_mae=plain.mean(),sink_mae=sink.mean(),mae_reduction=diff.mean(),ci95=ci.tolist(),
                                             first_share=measurements('first_share').mean(),true_mass=measurements('true_mass').mean(),
                                             gain_by_length=(plain-sink).mean((0,1)).tolist(),
                                             primary=style==fit=='natural',passed=bool(ci[0]>0) if style==fit=='natural' else None)
    return out
if __name__=='__main__':
    print(json.dumps(summarize(),ensure_ascii=False,indent=2))
