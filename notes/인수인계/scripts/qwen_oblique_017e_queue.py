"""Admit each GDN readout on its task's longest measured input."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

from qwen_oblique_017e_report import SHA,OUT,METHODS,publish

SPOOL=Path('/data/daehan/tmp/l09')


def register():
    complete=0
    with (SPOOL/'queue.txt').open('a+') as file:
        fcntl.flock(file,fcntl.LOCK_EX);file.seek(0)
        seen={w[4] for line in file if len(w:=line.split())==8 and w[1]=='CMD'}
        for task in ('wiki','qa'):
            for seed in (0,1):
                for method in METHODS[1:]:
                    tag=f's{seed}_{SHA[:8]}'
                    folder=OUT/task/method
                    final=folder/f'rows_{tag}.json';probe=folder/f'probe_{tag}.json'
                    if final.is_file():
                        row=json.loads(final.read_bytes());assert row['sha']==SHA and len(row['items'])==({'qa':256,'wiki':60}[task])
                        complete+=1;continue
                    if probe.is_file():
                        row=json.loads(probe.read_bytes())
                        assert (row['sha'],row['method'],row['task'],row['seed'],row['phase'])==(SHA,method,task,seed,'probe')
                        assert row['native_state_bytes']==1048576 and (method=='neutral' or row['probe_delta']>0)
                        mode='train';cap=math.ceil(10*(1.25*row['reserved_gib']+.25))/10
                    else:
                        mode='probe';cap=7.
                    assert 0<cap<=7.
                    name=f'native_oblique_{task}_{method}_s{seed}_{mode}_{SHA[:8]}'
                    if name not in seen:
                        env=f'NB_LAYOUT={method},NB_TASK={task},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                        file.write(f'-3 CMD {SHA} 0.17_E {name} {cap+2:.1f} 93 {env}\n')
                        file.flush();seen.add(name);print(name,cap,flush=True)
    return complete==12


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert hashlib.sha256(next(Path('code/0.17').glob('0.17_E *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'native_oblique_017e.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not register():time.sleep(9)
        baseline=Path('results/spectral_0.17_A')
        while len(list(baseline.glob('*/standard/rows_s*.json')))<4:time.sleep(12)
        publish()
