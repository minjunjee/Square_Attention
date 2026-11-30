"""Track matched spelling and discrete lexical-role interventions as their seeds finish."""
import fcntl
import os
import time
from pathlib import Path

import qwen_role_learning_report as base
from qwen_crisp_queue import ARMS as J_ARMS, SHA as CRISP
from qwen_spelling_queue import ARMS as S_ARMS, SHA as SPELL

base.REGISTRY={'H':base.REGISTRY['H'],'F':('0.14_F',base.F,[('aligned','two')]),
               'S':('0.14_H',SPELL,S_ARMS),'J':('0.14_J',CRISP,J_ARMS)}
base.PAIRS={'Sjoin_two':['Hanswer_all_lora','Faligned_two','Ssingle_two','Ssham_two','Sjoin_one','Sjoin_two_one','Sjoin_two_rotated'],
            'Jall_two':['Hanswer_all_lora','Sjoin_two','Jall_one','Jkv_two','Jq_two','Jall_two_one','Jall_two_soft','Jall_two_kv','Jall_two_q']}
OUT=Path('results/spelling_role_ablation')
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            count=sum(p.is_file() for *_,p in base.result_paths())
            if count!=last:
                out=base.collect();base.atomic(OUT/'paired.json',out);print(count,out['expected'],flush=True);last=count
                if count==out['expected']:break
            time.sleep(15)
