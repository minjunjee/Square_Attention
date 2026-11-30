import hashlib,json,fcntl,math,time,os
from pathlib import Path
V='0.16_Eread';SHA='7333684c4f9372ef626b0f4938ac096b653ba6d048aea6c33171c20a18b4a868'
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.16').glob(V+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/state_0.16_Eread')
while True:
    with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);seen={w[4] for l in f if len(w:=l.split())==8}
        for arm in ('two',):
            for seed in (0,1):
                p=out/f'probe_{arm}_{seed}_{SHA[:8]}.json';mode='probe';cap=5.
                if p.exists():
                    r=json.loads(p.read_bytes());assert r['sha']==SHA and len(r['items'])==2
                    mode='train';cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
                name=f'estate016e_{arm}_{mode}_s{seed}_{SHA[:8]}'
                if name not in seen:
                    f.write(f'-3 CMD {SHA} {V} {name} {cap+2:.1f} 93 NB_MODE={mode},NB_SEED={seed},NB_ROW={arm},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1\n');f.flush();print(name,cap,flush=True)
    if len(list(out.glob('rows_*_'+SHA[:8]+'.json')))==2:break
    time.sleep(10)
