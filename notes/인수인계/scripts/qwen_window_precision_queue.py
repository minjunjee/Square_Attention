"""Submit fixed-prefix kernel diagnostics without training or generation."""
import fcntl
import hashlib
import os
from pathlib import Path

SHA="db5d40c46878d2bb4f30d50dc5e4e81f2f4eccea86815e8477d56749b7e8021c"
VERSION="0.15_Eprecision"
assert os.uname().nodename=="aiclass" and os.environ['CUDA_VISIBLE_DEVICES']==''
assert hashlib.sha256(next(Path('code/0.15').glob(VERSION+' *.ipynb')).read_bytes()).hexdigest()==SHA
with Path('/data/daehan/tmp/l09/queue.txt').open('a+') as f:
    fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
    known={w[4] for line in f if len(w:=line.split())==8 and w[1]=='CMD'}
    for layout in ('twice','once','local','native'):
        job=f'windowprec015e_{layout}_{SHA[:8]}'
        if job in known:continue
        env=f'NB_LAYOUT={layout},NB_PHASE=pre,NB_MODE=probe,NB_SEED=0,NB_MEM_CAP_GB=6,NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
        f.write(f'-1 CMD {SHA} {VERSION} {job} 8.0 93 {env}\n')
        print(job)
