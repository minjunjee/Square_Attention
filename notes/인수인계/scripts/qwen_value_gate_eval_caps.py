from pathlib import Path
import math,json,fcntl,time,os
ROOT=Path('/data/daehan/Square_Attention');S=Path('/data/daehan/tmp/l09')
assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
SHA={'0.12_I':'0b4f3961fc4b8a1296f6ed50648036a9ae07e156410b4dd50e1961e2de9fdec1','0.12_K':'c5e789dc55335eb1289ee06a59b5361a2663de9df803c5118ec537f25cd54a52'}
def apply():
 prior={}
 for task in ('hotpot','twowiki','wikitext'):
  vals=[]
  for p in (ROOT/'results/frozen_sites_0.12_H').glob(task+'_neither_s*_e00f3ace_4642ce7a.json'):
   x=json.loads(p.read_bytes());assert x['phase']=='eval' and x['task']==task;vals.append(x['reserved_gib'])
  assert len(vals)==2;prior[task]=max(vals)
 changes=[];state=(S/'sched_state.txt').read_text()
 with (S/'queue.txt').open('r+') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX);orig=fp.readlines();result=[]
  for line in orig:
   r=line.split()
   if len(r)==8 and r[1]=='CMD' and r[3] in SHA and r[2]==SHA[r[3]] and ('CMD_'+r[4]+' ') not in state:
    env=dict(v.split('=',1) for v in r[7].split(','));key='NB_K_TASK' if r[3]=='0.12_K' else 'NB_I_TASK';task=env[key];mode=env['NB_MODE'];row=env['NB_ROW'];seed=env['NB_SEED'];ver=r[3]
    if task in prior:
     if ver=='0.12_K' and task in ('hotpot','wikitext') and int(r[0])> -1:r[0]='-1'
     if mode=='train':
      folder='sft_0.12_K' if ver=='0.12_K' else 'general_0.12_I'
      p=ROOT/'results'/folder/f'probe_{task}_{row}_s{seed}_e00f3ace_{r[2][:8]}.json';x=json.loads(p.read_bytes())
      assert (x.get('notebook_sha',x.get('evaluator_sha')),x['row'],x['seed'],x['task'])==(r[2],row,int(seed),task)
      measured=max(prior[task],x['reserved_gib']);cap=math.ceil(11*measured)/10
      if cap<float(env['NB_MEM_CAP_GB']):
       old=env['NB_MEM_CAP_GB'];env['NB_MEM_CAP_GB']=f'{cap:.1f}';r[5]=f'{cap+2:.1f}';r[7]=','.join(k+'='+v for k,v in env.items());changes.append((r[4],old,cap,round(measured,4)))
     new=' '.join(r)+'\n'
     if line!=new:line=new
   result.append(line)
  assert [r.split()[1:5] for r in result]==[r.split()[1:5] for r in orig]
  if result!=orig:
   fp.seek(0);fp.writelines(result);fp.flush();fp.truncate()
 if changes:print('verified pending evaluation caps',changes,flush=True)
 done=[p for f in ('general_0.12_I','sft_0.12_K') for p in (ROOT/'results'/f).glob('paired_*_*.json')]
 return len(done)>=5
with (S/'value_gate_measured_eval_caps.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not apply():time.sleep(20)
