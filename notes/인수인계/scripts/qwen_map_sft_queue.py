"""cs103-only scheduling and final CPU report for the signed-permutation Qwen SFT."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/data/daehan/Square_Attention')
SCHED=Path('/data/daehan/tmp/l09')
SHA='f49dcb419868cf34fdec99f8cb19879e1f918f8dbe7b43d2da61a36b0e6f85b8'
MAP='b106e60b32ba07ba01fe18074e0b52d85316d605487ae5154472700a5554beeb'
D='794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3'
C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
NB=Path('code/0.12/0.12_B 공개 Qwen의 값과 질문 사이 고정 좌표.ipynb')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
HOST=os.uname().nodename
OUT=Path('results/sft_0.12_B')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def scan():
    complete=set();caps={};controls=set()
    for path in OUT.glob('*.json'):
        r=json.loads(path.read_bytes());row=r.get('row');mode=r.get('mode')
        if r.get('notebook_sha')!=SHA or r.get('host')!=HOST or r.get('gpu')!=GPU or row not in ('matched','shifted'):continue
        assert r['map_sha']==MAP and r['source_D']==D and r['trainable']==2705696
        if mode=='probe':
            assert r['steps']==2 and r['seed']==0 and 0<r['reserved_gib']<=r['cap_gib'];caps[row]=math.ceil((1.25*r['reserved_gib']+.25)*10)/10
        elif mode=='train':
            assert r['steps']==64 and len(r['items'])==128;complete.add((row,r['seed']))
    for stem,expected,rows in [('D',D,('plain','square')),('C',C,('all_lora',))]:
        for path in Path('results/sft_0.11_'+stem).glob('*_s*.json'):
            r=json.loads(path.read_bytes());row=r.get('row')
            if r.get('notebook_sha')==expected and r.get('host')==HOST and r.get('gpu')==GPU and row in rows and r.get('mode')=='train':
                assert r['steps']==64 and len(r['items'])==128;controls.add((row,r['seed']))
    with (SCHED/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX);queue.seek(0);ids={ws[4] for line in queue if len(ws:=line.split())>=8 and ws[1]=='CMD'}
        for row in ('matched','shifted'):
            mode='train' if row in caps else 'probe';cap=caps[row] if row in caps else 5.9
            for seed in ((0,1) if mode=='train' else (0,)):
                name=f'qwen_map_{row}_{mode}_s{seed}_{SHA[:8]}'
                if name in ids or (row,seed) in complete:continue
                env=f'NB_MODE={mode},NB_ROW={row},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1,HF_HUB_CACHE=/data/daehan/hf_home/hub'
                assert cap+2<=93
                queue.write(f'0 CMD {SHA} 0.12_B {name} {cap+2:.1f} 93 {env}\n');queue.flush();print('queued',name,'allocator',cap,'booking',cap+2,flush=True)
    return len(complete)==4 and len(controls)==6

if __name__=='__main__':
    os.chdir(ROOT); assert sha(NB)==SHA and sha(Path('results/qwen_map_0.12_A.json'))==MAP
    with (SCHED/'qwen_map_012B.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not scan():time.sleep(15)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NB_MODE='report',NB_ROW='matched')
        subprocess.run(['scripts/nbrun.sh',str(NB)],env=env,check=True)
        print('standard and mapping gates saved',flush=True)
