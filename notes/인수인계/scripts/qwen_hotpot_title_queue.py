"""Submit each public-Qwen capacity arm only after its own worst-case CUDA probe."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

SHA='50c85145361f8035cbe746a0fb7ae7b70e5da246731d6e908bf82a10ec16109a'
TRAIN='7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416'
SPOOL=Path('/data/daehan/tmp/l09')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARMS=[('title','two'),('none','two'),('rotated','two'),('title','one')]
def tick():
    complete=0
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={r[4] for line in f if len(r:=line.split())==8 and r[1]=='CMD'}
        for objective,row in ARMS:
            out=Path('results/sft_0.14_S')/objective
            matches=[r for f0 in out.glob(f'probe_{row}_*.json') if (r:=json.loads(f0.read_bytes()))['notebook_sha']==SHA and (r['gpu'],r['host'],r['write'],r['address_source'])==(GPU,'aiclass','delta_title',objective)]
            requests=[]
            if not matches:requests=[('probe',0,7.0)]
            else:
                assert len(matches)==1
                r=matches[0];assert r['steps']==2 and r['total_train_tokens']==36587 and r['train_manifest']==TRAIN
                assert r['trainable']==r['grad_params']==2822500 and 0<r['reserved_gib']<=r['cap_gib']
                cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
                for seed in (0,1):
                    item=out/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
                    if item.exists():
                        m=json.loads(item.read_bytes())
                        assert m['steps']==64 and m['notebook_sha']==SHA and m['write']=='delta_title' and len(m['items'])==128
                        complete+=1
                    else:requests.append(('train',seed,cap))
            for mode,seed,cap in requests:
                name=f'qa_title_address_{objective}_{row}_{mode}_s{seed}_{SHA[:8]}'
                if name in known:continue
                prio=-3 if objective in ('title','none') else -2
                env=f'NB_DOC_SOURCE={objective},NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                assert 0<cap<=9.0 and cap+2<=93
                f.write(f'{prio} CMD {SHA} 0.14_S {name} {cap+2:.1f} 93 {env}\n');f.flush();known.add(name);print(name,cap,flush=True)
    return complete==8

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.14').glob('0.14_S *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'hotpot_title_014s.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(11)
