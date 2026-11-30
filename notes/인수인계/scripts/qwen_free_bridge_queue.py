"""Queue frozen intermediate-word interventions, keeping each checkpoint and GPU probe distinct."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

SHA='a7db83e72ba153ff0e6d73603d9afdee42493faa3379425a966ebc8fd91623b2'
PARENTS={'0.13_E':'805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e',
         '0.13_H':'d1d95f3a33c819352aa275bb9350ba340c1528dc7ded0908ecb341017f9f0fff'}
ARMS=[('0.13_E','answer',r) for r in ('all_lora','square','plain')]+[('0.13_H',o,r) for o in ('answer','pair') for r in ('all_lora','square')]
SPOOL=Path('/data/daehan/tmp/l09')


def scan():
    done=0
    with (SPOOL/'queue.txt').open('a+') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX)
        queue.seek(0)
        known={r[4] for line in queue if len(r:=line.split())==8 and r[1]=='CMD'}
        for parent,obj,row in ARMS:
            for seed in (0,1):
                src=Path('results/sft_'+parent)/obj/f'{row}_s{seed}_e00f3ace_{PARENTS[parent][:8]}.json'
                if not src.is_file():continue
                rec=json.loads(src.read_bytes())
                assert (rec['notebook_sha'],rec['objective'],rec['row'],rec['seed'],rec['steps'])==(PARENTS[parent],obj,row,seed,64)
                folder=Path('results/free_bridge_0.14_A')/parent/obj
                name=f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
                meta=dict(evaluator=SHA,parent=parent,notebook_sha=PARENTS[parent],row=row,seed=seed,objective=obj)
                if (folder/name).is_file():
                    data=json.loads((folder/name).read_bytes())
                    assert all(data[k]==v for k,v in meta.items()) and data['phase']=='eval' and len(data['rows'])==128
                    done+=1
                    continue
                cap=3.6
                mode='probe'
                marker=folder/('probe_'+name)
                if marker.exists():
                    data=json.loads(marker.read_bytes())
                    assert all(data[k]==v for k,v in meta.items()) and data['phase']=='probe' and 0<data['reserved_gib']<=3.6
                    cap=math.ceil((1.25*data['reserved_gib']+.25)*10)/10
                    mode='train'
                assert cap+2<=93
                job=f'freebridge_{parent}_{obj}_{row}_s{seed}_{mode}_{SHA[:8]}'
                if job in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_BRIDGE_PARENT={parent},NB_E_OBJECTIVE={obj},NB_H_OBJECTIVE={obj},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                priority=-3 if row=='all_lora' and parent=='0.13_E' else -1
                queue.write(f'{priority} CMD {SHA} 0.14_A {job} {cap+2:.1f} 93 {env}\n')
                queue.flush()
                known.add(job)
                print(job,cap,flush=True)
    return done==len(ARMS)*2

if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.14').glob('0.14_A *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'freebridge_014a.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not scan():time.sleep(12)
