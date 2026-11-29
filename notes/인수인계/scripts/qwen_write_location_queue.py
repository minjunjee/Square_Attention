"""Safely register six frozen evaluation rows after a per-seed maximum-length probe."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

from qwen_write_location_report import SHA, OUT, ARMS, report

SPOOL=Path('/data/daehan/tmp/l09')


def tick():
    finished=0
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX)
        queue.seek(0)
        seen={parts[4] for line in queue if len(parts:=line.split())==8 and parts[1]=='CMD'}
        for arm in ARMS:
            for seed in (0,1):
                tag=f's{seed}_{SHA[:8]}'
                final=OUT/arm/f'rows_{tag}.json'
                if final.is_file():
                    data=json.loads(final.read_bytes())
                    assert data['sha']==SHA and len(data['items'])==256
                    finished+=1
                    continue
                probe=OUT/arm/f'probe_{tag}.json'
                if probe.is_file():
                    data=json.loads(probe.read_bytes())
                    assert (data['sha'],data['seed'],data['route'],data['phase'])==(SHA,seed,arm,'probe') and len(data['items'])==2
                    assert arm=='original' or max(data['probe_logit_change'])>0
                    phase='train';cap=math.ceil(10*(1.25*data['reserved_gib']+.25))/10
                else:
                    phase='probe';cap=9.
                assert 0<cap<=9
                name=f'write_locations_{arm}_s{seed}_{phase}_{SHA[:8]}'
                if name not in seen:
                    env=f'NB_LAYOUT={arm},NB_SEED={seed},NB_MODE={phase},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                    queue.write(f'-3 CMD {SHA} 0.16_Groute {name} {cap+2:.1f} 93 {env}\n')
                    queue.flush();seen.add(name);print(name,cap,flush=True)
    return finished==6


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    notebook=next(Path('code/0.16').glob('0.16_Groute *.ipynb'))
    assert hashlib.sha256(notebook.read_bytes()).hexdigest()==SHA
    with (SPOOL/'write_location_016g.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(9)
        report()
