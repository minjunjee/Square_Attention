"""Submit both independent tasks as soon as each immutable parent result exists."""
import fcntl
import hashlib
import json
import math
import os
import runpy
from pathlib import Path
import time

V='0.17_Dgeneral'
SHA='2edc02bdc89d1adffc3a2822bd6462f186753404b42a72c74b34245d9abdd3f4'
assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.17').glob(V+' *.ipynb')).read_bytes()).hexdigest()==SHA
out=Path('results/general_0.17_D')
while True:
    with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        seen={w[4] for line in f if len(w:=line.split())==8}
        for row,tag in [('unmasked','standard'),('native','standard'),('twice','aligned_two'),('once','aligned_one')]:
            source=Path('results/sft_0.16_G' if row=='unmasked' else 'results/sft_0.17_D')/tag
            digest='89d34ba4' if row=='unmasked' else 'dce58396'
            for seed in (0,1):
                if not (source/f'{tag}_s{seed}_e00f3ace_{digest}.json').exists():continue
                for task in ('wikitext','piqa'):
                    name=f'{row}_s{seed}_{SHA[:8]}'
                    probe=out/task/f'probe_{name}.json'
                    mode='probe';cap=7.5
                    if probe.exists():
                        record=json.loads(probe.read_bytes())
                        assert record['sha']==SHA and record['identity'][-3:]==[row,seed,task]
                        mode='train';cap=math.ceil(10*(1.25*record['reserved_gib']+.25))/10
                    key=f'dg017_{task}_{mode}_{name}'
                    if key not in seen:
                        env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_TASK={task},NB_MEM_CAP_GB={cap:.1f},HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                        if task=='piqa':env+=',PYTHONPATH=/data/daehan/tmp/square-eval-0.4.12/lib/python3.12/site-packages'
                        f.write(f'-3 CMD {SHA} {V} {key} {cap+2:.1f} 93 {env}\n');f.flush();print(key,cap,flush=True)
    if len(list(out.glob('*/rows_*_'+SHA[:8]+'.json')))==16:break
    time.sleep(10)

runpy.run_path(str(Path(__file__).with_name("qwen_masked_general_report.py")), run_name="__main__")
