"""Run shared-device paired native-Qwen timing after its maximum-length memory measurement."""
from pathlib import Path
import hashlib,fcntl,json,math,os,time
SHA='d49f086556bb45e9839fe06aecf7617860676b694792001910a7e47fe7a30ecf'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/cost_0.14_N')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'

def submit():
    mark=OUT/('probe_'+SHA[:8]+'.json');dest=OUT/('time_'+SHA[:8]+'.json')
    if dest.exists():
        r=json.loads(dest.read_bytes())
        assert r['sha']==SHA and len(r['rows'])==160 and set(r['summary'])=={'prefill','decode'}
        return True
    mode='probe';cap=9.
    if mark.exists():
        r=json.loads(mark.read_bytes())
        assert (r['sha'],r['host'],r['gpu'],r['phase'])==(SHA,'aiclass',GPU,'probe') and len(r['rows'])==4
        assert 0<r['reserved_gib']<=r['cap_gib']
        cap=math.ceil((1.25*r['reserved_gib']+.25)*10)/10;mode='train'
    name=f'ridge_cost_{mode}_{SHA[:8]}'
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        if any(len(w:=s.split())==8 and w[4]==name for s in f):return False
        flags=f'NB_MODE={mode},NB_SEED=0,NB_ROW=two,NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
        f.write(f'-2 CMD {SHA} 0.14_N {name} {cap+2:.1f} 93 {flags}\n');f.flush()
        print(name,cap,flush=True)

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert hashlib.sha256(next(Path('code/0.14').glob('0.14_N *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'qwen_ridge_cost_014n.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not submit():time.sleep(10)
