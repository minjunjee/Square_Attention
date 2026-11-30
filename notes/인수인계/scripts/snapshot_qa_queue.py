"""Dispatch only missing evaluation work through the existing cs103 ledger scheduler."""
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

P=Path('/data/daehan/Square_Attention')
D=Path('/data/daehan/tmp/l09')
NATIVE='15781509312e648e2d87f0a425bde4c6c56509ea1225946acc0141b845d03fbe'
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
HARNESS='/data/daehan/tmp/square-eval-0.4.12/lib/python3.12/site-packages'

def read(p):return json.loads(p.read_bytes())

def submit(sha,version,settings):
    nb,=list((P/'code/0.10').glob(version+' *.ipynb'))
    assert hashlib.sha256(nb.read_bytes()).hexdigest()==sha
    jobs=[];remaining=0
    for row,step,seed in settings:
        run=f'{row}{"_hs2-4-8" if row.endswith("plain") else ""}_s{seed}'
        root=P/'results/eval_0.10_C_snapshot'/sha[:8]/'cs103'/f'step{step}'/run
        for part,tasks in [('QA',['hotpotqa']),('MC',['piqa','arc_easy','arc_challenge','hellaswag'])]:
            # One task per CMD because commas separate environment assignments in the native scheduler.
            # Complete each part in order, so two probes never replace the same receipt concurrently.
            for task in tasks:
                outputs=list(root.glob(f'*/{part}/first32/{task}.json'))
                if outputs:
                    assert len(outputs)==1
                    r=read(outputs[0]);i=r['identity'];assert i['notebook']==sha and i['run']==run and i['seed']==seed and i['step']==step and r['n']==32 and r['task']==task
                    continue
                remaining+=1
                receipts=list(root.glob(f'*/probe_{part}_b1.json'))
                assert len(receipts)<=1
                receipt=read(receipts[0]) if receipts else None
                valid=receipt and task in receipt['tasks']
                if receipt:
                    i=receipt['identity'];assert receipt['gpu']==GPU and i['notebook']==sha and i['run']==run and i['seed']==seed and i['step']==step
                mode='eval' if valid else 'probe'
                if valid:
                    peak=receipt['peak_gib'];assert 0<peak<=4
                    cap=math.ceil((1.25*peak+.5)*10)/10
                    while .85*cap<peak:cap+=.1
                else:cap=4
                env=[f'NB_PART={part}',f'NB_TASKS={task}',f'NB_SNAP_ROW={row}',f'NB_SNAPSHOT_STEP={step}',f'NB_SEED={seed}',f'NB_MODE={mode}',f'NB_{"MEM_CAP_GB" if valid else "PROBE_CAP_GB"}={cap:.1f}','NB_EVAL_BS=1','NB_LIMIT=32','NB_QA_ROOT=/data/daehan/qa_data','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1',f'PYTHONPATH={HARNESS}']
                job=f'answers_{sha[:8]}_{step}_s{seed}_{part}_{task}_{mode}'
                jobs.append((job,f'0 CMD {sha} {version} {job} {cap+2:.1f} 93 '+','.join(env)+'\n'))
                break
    with (D/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        seen={r[4] for l in f if len(r:=l.split())>=8 and r[1]=='CMD'}
        for job,line in jobs:
            if job not in seen:
                f.write(line);print('queued',job,flush=True);seen.add(job)
        f.flush()
    return remaining

if __name__=='__main__':
    version,sha=sys.argv[1:3]
    assert len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
    if version=='0.10_Ceval':
        assert sha==NATIVE
        settings=[('stack_nowin_plain',429,0),('stack_nowin',1001,0),('stack_nowin_plain',429,1),('stack_nowin',1001,1),('stack_nowin',1001,2)]
    else:
        assert version=='0.10_Chop'
        settings=[('stack_nowin_plain',429,0),('stack_nowin_plain',429,1)]
    with (D/f'answers_{sha[:8]}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while submit(sha,version,settings):time.sleep(20)
        print('all 32-question results checked',flush=True)
