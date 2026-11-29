"""Quantify the frequency-matched permutation used by 0.16_E on train and eval inputs only."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
p=next(Path('code/0.16').glob('0.16_E *.ipynb'))
assert hashlib.sha256(p.read_bytes()).hexdigest()=='92e61ab0bdf70635376f9b772a8b7df0f80d969a2c84cfdc7348412fa5601c92'
ns={'Path':Path,'json':json,'os':os}
cell=''.join(json.loads(p.read_bytes())['cells'][3]['source'])
exec(compile(cell,str(p),'exec'),ns)
snapshot=Path('/data/daehan/hf_home/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots')/ns['REV']
tok=ns['AutoTokenizer'].from_pretrained(snapshot,local_files_only=True)
sets={s:ns['make_data'](tok,s) for s in ('train','dev')}
counts=Counter(t for x in sets['train'] for t in x['prompt']+x['answer'])
bins=defaultdict(list)
special=set(tok.all_special_ids)
for t in range(len(tok)):
    if t not in special:bins[counts[t].bit_length(),t//2048].append(t)
size=json.loads((snapshot/'config.json').read_bytes())['text_config']['vocab_size']
perm=list(range(size))
rng=random.Random(160506)
for values in bins.values():
    if len(values)>1:
        rng.shuffle(values)
        for a,b in zip(values,values[1:]+values[:1]):perm[a]=b
digest=hashlib.sha256(json.dumps(perm,separators=(',',':')).encode()).hexdigest()
coverage={}
for split,rows in sets.items():
    for key in ('prompt','answer'):
        stat=defaultdict(lambda:[0,0])
        for x in rows:
            for token in x[key]:
                freq=counts[token]
                band='never' if freq==0 else ('1' if freq==1 else ('2-3' if freq<4 else ('4-15' if freq<16 else '16+')))
                for g in ('all',band):
                    stat[g][0]+=1;stat[g][1]+=int(perm[token]!=token)
        coverage[split+'/'+key]=dict(sorted(stat.items()))
out=Path('results/sft_0.16_E/coverage.json')
out.write_text(json.dumps({'swap_sha':digest,'counts_total_scrambled':coverage,'unique_train_tokens':len(counts),
                             'train_manifest':ns['manifest'](sets['train']),'dev_manifest':ns['manifest'](sets['dev'])},indent=2)+'\n')
print(out,digest,coverage['dev/answer'],flush=True)
