"""Queue frozen cached/uncached generation after a separate memory measurement for each weight set."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

SHA = 'ec7612f44e7e82313576de369441290ddadef283ecd37a8e12a49872ab4ccb3d'
TRAIN = 'ea0e657843c50b0cc9123d71f66d219edc4de4f331333cc2d1def96049b55e00'
NATIVE = '39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL = Path('/data/daehan/tmp/l09')
OUT = Path('results/cache_0.15_I')
GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'


def submit():
    finished = 0
    device = hashlib.sha256(f'aiclass/{GPU}/{SHA}'.encode()).hexdigest()[:12]
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX)
        queue.seek(0)
        known = {w[4] for line in queue if len(w:=line.split())==8 and w[1]=='CMD'}
        for phase in ('s0','s1'):
            seed = int(phase[-1]) if phase!='pre' else 0
            for layout in ('once','twice','scrambled'):
                if phase!='pre':
                    native=layout=='native'
                    source=Path('results/sft_0.11_I') if native else Path('results/sft_0.15_I')/layout
                    sha=NATIVE if native else TRAIN
                    if not (source/f'all_lora_s{seed}_e00f3ace_{sha[:8]}.json').is_file():continue
                folder=OUT/layout/phase
                probe=folder/f'probe_all_lora_{device}.json'
                end=folder/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
                if end.is_file():
                    assert len(json.loads(end.read_bytes())['rows'])==16
                    finished+=1
                    continue
                mode='probe';cap=6.
                if probe.is_file():
                    rec=json.loads(probe.read_bytes())
                    assert rec['mode']=='probe' and rec['notebook_sha']==SHA and len(rec['rows'])==1
                    mode='train';cap=math.ceil((1.1*rec['reserved_gib'])*10)/10
                job=f'addresscache015i_{layout}_{phase}_{mode}_{SHA[:8]}'
                if job in known:continue
                env=f'NB_LAYOUT={layout},NB_PHASE={phase},NB_MODE={mode},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
                queue.write(f'-2 CMD {SHA} 0.15_Icache {job} {cap+2:.1f} 93 {env}\n')
                queue.flush();known.add(job);print(job,flush=True)
    return finished==6


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert hashlib.sha256(next(Path('code/0.15').glob('0.15_Icache *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'address_cache_015i.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not submit():time.sleep(12)
