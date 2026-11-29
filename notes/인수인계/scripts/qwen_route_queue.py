"""Probe then evaluate frozen learned and oracle writes/queries on the authorized cs103 scheduler."""
from pathlib import Path
import fcntl,hashlib,json,math,os,time
SHA='349e7cd8fc1265e3398184993b2f73ebf6d18d6190d77fcd084439b8893554f5'
PARENTS={'0.14_E':('roles','740ecfa853f4cbea9209d25986b82380fa1b0f1d001f1549a3e51946405355dc'),
         '0.14_F':('aligned','0a1860fc1b5c212ba5457b38d652f1d371aede617cc00f3f2f10ccbb94de29c3'),
         '0.14_H':('join','338c9404d53f51fe62ba4b23755566b498bf2d568a8c86d01bddb79b15096e59')}
SPOOL=Path('/data/daehan/tmp/l09')
def fill():
    done=0
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0)
        known={w[4] for line in queue if len(w:=line.split())==8 and w[1]=='CMD'}
        for parent,(arm,digest) in PARENTS.items():
            for seed in (0,1):
                orig=Path('results/sft_'+parent)/arm/f'two_s{seed}_e00f3ace_{digest[:8]}.json'
                if not orig.exists():continue
                r=json.loads(orig.read_bytes());assert r['notebook_sha']==digest and r['steps']==64 and r['seed']==seed and r['row']=='two'
                d=Path('results/route_0.14_I')/parent
                f=d/f'{seed}_{SHA[:8]}.json';pr=d/('probe_'+f.name)
                if f.exists():
                    v=json.loads(f.read_bytes());assert v['evaluator']==SHA and v['phase']=='eval' and len(v['rows'])==256
                    done+=1;continue
                cap=3.7;mode='probe'
                if pr.exists():
                    v=json.loads(pr.read_bytes());assert v['evaluator']==SHA and v['phase']=='probe' and 0<v['reserved_gib']<=3.7
                    cap=math.ceil((1.25*v['reserved_gib']+.25)*10)/10;mode='train'
                name=f'fixedroute_{parent}_s{seed}_{mode}_{SHA[:8]}'
                if name in known:continue
                env=f'NB_ROW=two,NB_SEED={seed},NB_ROUTE_PARENT={parent},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                queue.write(f'-1 CMD {SHA} 0.14_I {name} {cap+2:.1f} 93 {env}\n');queue.flush();known.add(name);print(name,cap,flush=True)
    return done==6
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.14').glob('0.14_I *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'fixed_route_014i.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not fill():time.sleep(12)
