"""Register ten pinned jobs once in the existing seven-device admission queue."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import time

SHA='011e58631513183758af2cd877b4c5b75ae48016db61a83ad9797227424a316f'
SP=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_0.20_A')
ARMS=('pair_two','native','linear_two','pair_one','mismatch_two')
def tick():
    done=0
    with (SP/'queue.txt').open('a+') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        file.seek(0)
        seen={w[4] for line in file if len(w:=line.split())==8 and w[1]=='CMD'}
        marker=hashlib.sha256(f'aiclass/NVIDIA RTX PRO 6000 Blackwell Server Edition/{SHA}'.encode()).hexdigest()[:12]
        for seed in (0,1):
            for arm in ARMS:
                key=f'{arm}_s{seed}_e00f3ace_{SHA[:8]}'
                end=OUT/arm/(key+'.json')
                probe=OUT/arm/f'probe_{arm}_s{seed}_{marker}.json'
                if end.exists():
                    r=json.loads(end.read_bytes())
                    assert (r['notebook_sha'],r['row'],r['seed'],r['steps'])==(SHA,arm,seed,64)
                    assert len(r['views'][arm]['qa'])==256 and r['views'][arm]['n_targets']==261302
                    done+=1
                    continue
                if probe.exists():
                    r=json.loads(probe.read_bytes())
                    assert (r['notebook_sha'],r['row'],r['seed'],r['mode'])==(SHA,arm,seed,'probe')
                    assert r['steps']==(64 if arm=='native' else 2) and r['views'][arm]['n_targets']==512
                    mode='train';cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10
                else:
                    mode='probe';cap=9.
                assert 0<cap<=14
                name=f'features020a_{arm}_s{seed}_{mode}_{SHA[:8]}'
                if name in seen:continue
                env=f'NB_ROW={arm},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                file.write(f'-3 CMD {SHA} 0.20_A {name} {cap+2:.1f} 93 {env}\n')
                file.flush();seen.add(name);print(name,cap,flush=True)
    return done==10

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert hashlib.sha256(next(Path('code/0.20').glob('0.20_A *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SP/'feature_020a.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(11)
        runpy.run_path(str(Path(__file__).with_name('qwen_feature_020a_report.py')),run_name='__main__')
