"""Queue the small auxiliary state only after each row's longest real-shape probe."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

SHA='5a7a1a4c79281115111734e701f7cd5dd1f211d74628f736eb41f3621517d852'
TRAIN='7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416'
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
ROWS=('kda_mix','gdn_mix','kda_one','gdn_one','kda_eight','gdn_eight')
OUT=Path('results/sft_0.14_U')
SPOOL=Path('/data/daehan/tmp/l09')
def tick():
    finished=0
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={s[4] for line in f if len(s:=line.split())==8 and s[1]=='CMD'}
        for row in ROWS:
            probes=[r for path in OUT.glob(f'probe_{row}_*.json') if (r:=json.loads(path.read_bytes()))['notebook_sha']==SHA and (r['host'],r['gpu'],r['row'])==('aiclass',GPU,row)]
            requests=[]
            if not probes:requests=[('probe',0,8.)]
            else:
                assert len(probes)==1
                probe=probes[0]
                assert probe['initial_test']['init_max']==0 and probe['steps']==2 and probe['math_check']['power_output_max']<2e-8
                assert probe['trainable']==probe['grad_params']==2706208 and probe['train_manifest']==TRAIN
                cap=math.ceil(10*(1.25*probe['reserved_gib']+.25))/10
                for seed in (0,1):
                    dest=OUT/f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
                    if dest.exists():
                        j=json.loads(dest.read_bytes());assert j['notebook_sha']==SHA and j['steps']==64 and len(j['items'])==128
                        finished+=1
                    else:requests.append(('train',seed,cap))
            for mode,seed,cap in requests:
                job=f'qa_aux_power_{row}_{mode}_s{seed}_{SHA[:8]}'
                if job in known:continue
                assert 0<cap<=10 and cap+2<=93
                env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                f.write(f'-2 CMD {SHA} 0.14_U {job} {cap+2:.1f} 93 {env}\n');f.flush()
                known.add(job);print(job,cap,flush=True)
    return finished==len(ROWS)*2
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.14').glob('0.14_U *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'qwen_aux_power_u.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(12)
