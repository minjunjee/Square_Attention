import hashlib,json,fcntl,math,time,os
from pathlib import Path
V='0.16_C';SHA='cd56efc578a21bc88d071e50d4e67346d77ebf823c9947385aa7e3cc83963dec'
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.16').glob(V+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/cross_0.16_C')
while True:
    with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);seen={w[4] for l in f if len(w:=l.split())==8}
        for eval_arm in ('standard','selected_one','selected_two'):
            for arm in ('selected_two','standard','selected_one'):
                for seed in (0,1):
                    p=out/eval_arm/f'probe_{arm}_{seed}_{SHA[:8]}.json';mode='probe';cap=5.
                    if p.exists():
                        r=json.loads(p.read_bytes());assert r['sha']==SHA and len(r['items'])==2
                        mode='train';cap=math.ceil(11*r['reserved_gib'])/10
                    name=f'cross016c_{eval_arm}_{arm}_{mode}_s{seed}_{SHA[:8]}'
                    if name not in seen:
                        f.write(f'-3 CMD {SHA} {V} {name} {cap+2:.1f} 93 NB_MODE={mode},NB_SEED={seed},NB_LAYOUT={arm},NB_EVAL_LAYOUT={eval_arm},NB_MEM_CAP_GB={cap:.1f},HF_HUB_OFFLINE=1\n');f.flush();print(name,cap,flush=True)
    if len(list(out.glob('*/rows_*_'+SHA[:8]+'.json')))==18:break
    time.sleep(10)
