import hashlib,json,fcntl,math,time,os
from pathlib import Path
V='0.16_Icost';SHA='48f70f826aa51090db14bcc83d7a6f8851e46cd50c2768da37c52ea5eafa8a1c'
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.16').glob(V+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/cost_0.16_Icost')
while True:
    with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);seen={w[4] for l in f if len(w:=l.split())==8}
        for arm in ('rare',):
            for seed in (0,):
                p=out/f'probe_{SHA[:8]}.json';mode='probe';cap=5.
                if p.exists():
                    r=json.loads(p.read_bytes());assert r['sha']==SHA and r['mode']=='probe' and len(r['timing'])==3
                    mode='train';cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
                name=f'slotcost016i_{arm}_{mode}_s{seed}_{SHA[:8]}'
                if name not in seen:
                    f.write(f'-3 CMD {SHA} {V} {name} {cap+2:.1f} 93 NB_MODE={mode},NB_SEED={seed},NB_ROW={arm},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1\n');f.flush();print(name,cap,flush=True)
    if (out/f'timing_{SHA[:8]}.json').is_file():break
    time.sleep(10)
