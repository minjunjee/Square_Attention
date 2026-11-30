"""Submit both independent tasks as soon as each immutable parent result exists."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

V='0.16_Fgeneral'
SHA='41da92abc7b22a8bd957b1e3ee9013364abc07856b7cdb58bec57fa4282b16d1'
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.16').glob(V+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/general_0.16_F')
while True:
    with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        seen={w[4] for line in f if len(w:=line.split())==8}
        for row in ('standard','split_one','split_two'):
            source=Path('results/sft_0.15_C/standard') if row=='standard' else Path('results/sft_0.16_F')/row
            tag='all_lora' if row=='standard' else row
            digest='6facf072' if row=='standard' else '8e8a443e'
            for seed in (0,1):
                if not (source/f'{tag}_s{seed}_e00f3ace_{digest}.json').exists():continue
                for task in ('wikitext','piqa'):
                    name=f'{row}_s{seed}_{SHA[:8]}'
                    probe=out/task/f'probe_{name}.json'
                    mode='probe';cap=7.5
                    if probe.exists():
                        record=json.loads(probe.read_bytes())
                        assert record['sha']==SHA and record['identity'][-3:]==[row,seed,task]
                        mode='train';cap=math.ceil(11*record['reserved_gib'])/10
                    key=f'fg016h_{task}_{mode}_{name}'
                    if key not in seen:
                        env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_TASK={task},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                        if task=='piqa':env+=',PYTHONPATH=/data/daehan/tmp/square-eval-0.4.12/lib/python3.12/site-packages'
                        f.write(f'-3 CMD {SHA} {V} {key} {cap+2:.1f} 93 {env}\n');f.flush();print(key,cap,flush=True)
    if len(list(out.glob('*/rows_*_'+SHA[:8]+'.json')))==12:break
    time.sleep(10)
