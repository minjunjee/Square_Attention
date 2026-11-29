"""Register probe → fixed gate fit → three independent held-out evaluations."""
from pathlib import Path
import hashlib,fcntl,json,math,os,time
ROOT=Path('/data/daehan/Square_Attention')
SHA='c5e789dc55335eb1289ee06a59b5361a2663de9df803c5118ec537f25cd54a52'
SCHED=Path('/data/daehan/tmp/l09')
NB=Path('code/0.12/0.12_K 토큰마다 반복 읽기의 크기 학습.ipynb')
TOKEN='e00f3ace'
def scan():
    count=0
    with (SCHED/'queue.txt').open('a+') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX);fp.seek(0);known={v[4] for line in fp if len(v:=line.split())==8 and v[1]=='CMD'}
        for row in ('content','constant'):
            for seed in (0,1):
                stem=f'{row}_s{seed}_{TOKEN}_{SHA[:8]}'
                folder=Path('results/sft_0.12_K');done=folder/f'fit_{stem}.json'
                for task in (('fit',) if not done.is_file() else ('hotpot','twowiki','wikitext')):
                    key=f'{task}_{stem}.json'
                    if (folder/key).is_file():
                        r=json.loads((folder/key).read_bytes());assert (r['notebook_sha'],r['seed'],r['row'],r['task'],r['mode'])==(SHA,seed,row,task,'train');count+=task!='fit';continue
                    m=folder/('probe_'+key);mode='probe';cap=5.9 if task=='fit' else (4.5 if task=='wikitext' else 3.5)
                    if m.is_file():
                        r=json.loads(m.read_bytes());assert (r['notebook_sha'],r['seed'],r['row'],r['task'],r['mode'])==(SHA,seed,row,task,'probe') and 0<r['reserved_gib']<=cap
                        cap=math.ceil(10*(1.25*r['reserved_gib']+.25))/10;mode='train'
                    name=f'tokengate_{task}_{row}_s{seed}_{mode}_{SHA[:8]}'
                    if name in known:continue
                    priority=-1 if task=='fit' else 0
                    env=f'NB_K_TASK={task},NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1,HF_HUB_CACHE=/data/daehan/hf_home/hub'
                    fp.write(f'{priority} CMD {SHA} 0.12_K {name} {cap+2:.1f} 93 {env}\n');fp.flush();known.add(name);print('queued',name,cap,flush=True)
    return count==12
if __name__=='__main__':
    os.chdir(ROOT);assert os.uname().nodename=='aiclass' and hashlib.sha256(NB.read_bytes()).hexdigest()==SHA
    with (SCHED/'token_gate_012K.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not scan():time.sleep(13)
