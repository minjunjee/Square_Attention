"""Submit one full-size measurement and the matching frozen evaluation."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

VERSION='0.15_Knatural'
SHA='5af334688b072d5c4c7bec3beaf85832916c4f1e810381170ac7c18e8d735ad1'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/mass_'+VERSION)

def submit(mode,cap):
    name=f'firstkey015k_{mode}_{SHA[:8]}'
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0)
        if any(len(w:=line.split())==8 and w[4]==name for line in queue):return
        env=f'NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
        queue.write(f'-2 CMD {SHA} {VERSION} {name} {cap+2:.1f} 93 {env}\n')
        print(name,cap,flush=True)

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert hashlib.sha256(next(Path('code/0.15').glob(VERSION+' *.ipynb')).read_bytes()).hexdigest()==SHA
    device=hashlib.sha256(f'aiclass/NVIDIA RTX PRO 6000 Blackwell Server Edition/{SHA}'.encode()).hexdigest()[:12]
    submit('probe',5.)
    while not (OUT/f'probe_{device}.json').exists():time.sleep(10)
    r=json.loads((OUT/f'probe_{device}.json').read_bytes())
    assert r['sha']==SHA and r['mode']=='probe' and len(r['rows'])==4 and 0<r['reserved_gib']<=r['cap_gib']
    submit('train',math.ceil(r['reserved_gib']*11)/10)
