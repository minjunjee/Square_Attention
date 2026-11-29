"""Schedule measured value-residual SFT and held-out QA/text scores on cs103."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/data/daehan/Square_Attention')
SPOOL=Path('/data/daehan/tmp/l09')
SHA='0b4f3961fc4b8a1296f6ed50648036a9ae07e156410b4dd50e1961e2de9fdec1'
ROWS=('early_one','self_one','early_two','self_two')
NOTEBOOK=Path('code/0.12/0.12_I 공개 Qwen의 첫 층 값을 두 층에 더하기.ipynb')
OUT=Path('results/sft_0.12_I')
EXTRA=Path('results/general_0.12_I')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
HOST=os.uname().nodename
TOKEN=hashlib.sha256((HOST+'/'+GPU).encode()).hexdigest()[:8]

def load_if_present(path):
    return json.loads(path.read_bytes()) if path.is_file() else None

def valid_source(record,row,seed):
    return (record['notebook_sha'],record['host'],record['gpu'],record['row'],record['seed'],record['trainable'])==(SHA,HOST,GPU,row,seed,2705728)

def refresh():
    finished=0;trained=0
    with (SPOOL/'queue.txt').open('a+') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX);fp.seek(0)
        known={x[4] for text in fp if len(x:=text.split())==8 and x[1]=='CMD'}
        def enqueue(row,seed,task,mode,cap):
            name=f'values_{task}_{row}_{mode}_s{seed}_{SHA[:8]}'
            if name in known:return
            assert cap+2<=93
            env=f'NB_I_TASK={task},NB_ROW={row},NB_MODE={mode},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1,HF_HUB_CACHE=/data/daehan/hf_home/hub'
            priority=-2 if task=='sft' else 0
            fp.write(f'{priority} CMD {SHA} 0.12_I {name} {cap+2:.1f} 93 {env}\n');fp.flush();known.add(name);print('added',name,'allocator',cap,flush=True)
        for row in ROWS:
            slot=hashlib.sha256(f'{HOST}/{GPU}/{SHA}'.encode()).hexdigest()[:12]
            check=load_if_present(OUT/f'probe_{row}_{slot}.json')
            if not check:
                enqueue(row,0,'sft','probe',5.9);continue
            assert valid_source(check,row,0) and check['mode']=='probe' and check['steps']==2 and 0<check['reserved_gib']<=check['cap_gib']
            cap=math.ceil(10*(check['reserved_gib']*1.25+.25))/10
            for seed in (0,1):
                record=load_if_present(OUT/f'{row}_s{seed}_{TOKEN}_{SHA[:8]}.json')
                if not record:
                    enqueue(row,seed,'sft','train',cap);continue
                assert valid_source(record,row,seed) and record['mode']=='train' and record['steps']==64 and len(record['items'])==128
                trained+=1
                for task in ('twowiki','wikitext'):
                    key=f'{task}_{row}_s{seed}_{TOKEN}_{SHA[:8]}.json';result=load_if_present(EXTRA/key)
                    if result:
                        assert result['evaluator_sha']==SHA and result['seed']==seed and result['row']==row and result['phase']=='eval';finished+=1;continue
                    m=load_if_present(EXTRA/('probe_'+key))
                    if m:
                        assert m['evaluator_sha']==SHA and m['seed']==seed and m['row']==row and m['phase']=='probe' and m['reserved_gib']>0
                        enqueue(row,seed,task,'train',math.ceil(10*(1.25*m['reserved_gib']+.25))/10)
                    else:enqueue(row,seed,task,'probe',4.5 if task=='wikitext' else 3.5)
    return trained,finished
if __name__=='__main__':
    os.chdir(ROOT);assert HOST=='aiclass' and hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()==SHA
    with (SPOOL/'qwen_value_012i.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            trained,finished=refresh()
            if trained==8 and not (OUT/f'paired_{TOKEN}_{SHA[:8]}.json').exists():
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NB_MODE='report',NB_ROW=ROWS[0])
                subprocess.run(['scripts/nbrun.sh',str(NOTEBOOK)],env=env,check=True)
            if finished==16 and (OUT/f'paired_{TOKEN}_{SHA[:8]}.json').exists():break
            time.sleep(13)
