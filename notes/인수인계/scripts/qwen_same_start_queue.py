"""Submit each public-Qwen capacity arm only after its own worst-case CUDA probe."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

SHA='d1d95f3a33c819352aa275bb9350ba340c1528dc7ded0908ecb341017f9f0fff'
TRAIN='2ff49ca5996e72eb188f5befdf491beddc23b071009375590d11435458da683b'
SPOOL=Path('/data/daehan/tmp/l09')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ARMS=[('answer','all_lora'),('answer','plain'),('answer','square'),('pair','all_lora'),('pair','plain'),('pair','square'),('unrelated','square')]
def tick():
    complete=0
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={r[4] for line in f if len(r:=line.split())==8 and r[1]=='CMD'}
        for objective,row in ARMS:
            out=Path('results/sft_0.13_H')/objective
            matches=[r for f0 in out.glob(f'probe_{row}_*.json') if (r:=json.loads(f0.read_bytes()))['notebook_sha']==SHA and (r['gpu'],r['host'],r['objective'])==(GPU,'aiclass',objective)]
            requests=[]
            if not matches:requests=[('probe',0,5.9)]
            else:
                assert len(matches)==1
                r=matches[0];assert r['steps']==2 and r['total_train_tokens']==51252 and r['train_manifest']==TRAIN
                assert r['trainable']==r['grad_params']==2705664+(32 if row!='all_lora' else 0) and 0<r['reserved_gib']<=r['cap_gib']
                cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
                for seed in (0,1):
                    item=out/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
                    if item.exists():
                        m=json.loads(item.read_bytes())
                        assert m['steps']==64 and m['notebook_sha']==SHA and m['objective']==objective and len(m['same_start'])==256 and len(m['recall'])==512 and len(m['items'])==128
                        complete+=1
                    else:requests.append(('train',seed,cap))
            for mode,seed,cap in requests:
                name=f'horizons_{objective}_{row}_{mode}_s{seed}_{SHA[:8]}'
                if name in known:continue
                prio=-2 if objective=='answer' else -1
                env=f'NB_ROW={row},NB_SEED={seed},NB_H_OBJECTIVE={objective},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                assert 0<cap<=5.9 and cap+2<=93
                f.write(f'{prio} CMD {SHA} 0.13_H {name} {cap+2:.1f} 93 {env}\n');f.flush();known.add(name);print(name,cap,flush=True)
    return complete==14

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.13').glob('0.13_H *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'paired_horizon_013h.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(11)
