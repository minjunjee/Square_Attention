"""Score the single preregistered Hotpot task, with matched IDs, SFT and checkpoint identity."""
import fcntl,hashlib,json,os,time
from pathlib import Path
import numpy as np
SHA='5a7a1a4c79281115111734e701f7cd5dd1f211d74628f736eb41f3621517d852'
C='feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39'
OUT=Path('results/sft_0.14_U')
ROWS=('kda_mix','gdn_mix','kda_one','gdn_one','kda_eight','gdn_eight')
def build():
    records={};source={}; fingerprints={}
    for key in ('standard',*ROWS):
        row='all_lora' if key=='standard' else key
        origin=C if key=='standard' else SHA
        directory=Path('results/sft_0.11_C') if key=='standard' else OUT
        for seed in (0,1):
            p=directory/f'{row}_s{seed}_e00f3ace_{origin[:8]}.json'
            if not p.exists():continue
            b=p.read_bytes();r=json.loads(b)
            assert (r['notebook_sha'],r['host'],r['gpu'],r['steps'],r['total_train_tokens'],r['seed'],r['row'])==(origin,'aiclass','NVIDIA RTX PRO 6000 Blackwell Server Edition',64,36587,seed,row)
            ids=tuple((x['id'],x['answer'],x['answer_tokens'],x['answer_bytes']) for x in r['items']);assert len(ids)==len(set(i[0] for i in ids))==128
            sign=(r['revision'],r['weight_sha'],r['train_manifest'],r['dev_manifest'],r['order_sha'],ids);assert fingerprints.setdefault(seed,sign)==sign
            records[key,seed]=r;source[f'{key}_s{seed}']={'file':str(p),'sha256':hashlib.sha256(b).hexdigest()}
    if len(fingerprints)==2:assert fingerprints[0][-1]==fingerprints[1][-1]
    boot=np.random.default_rng(140021).integers(0,128,(4000,128))
    def comparison(left,right):
        diffs={};result={}
        for seed in (0,1):
            if (left,seed) not in records:return
            lr=records[left,seed];la=lr['items']
            if right=='frozen_off':ra=lr['frozen_off_items']
            else:
                if (right,seed) not in records:return
                rr=records[right,seed];ra=rr['items']
                if right!='standard':assert lr['standard_lora_initial_sha']==rr['standard_lora_initial_sha']
            assert [x['id'] for x in la]==[x['id'] for x in ra]
            for metric in ('em','f1','bpb'):
                a=np.array([x[metric] for x in la]);b=np.array([x[metric] for x in ra]);diffs.setdefault(metric,[]).append((a,b))
        for metric,vals in diffs.items():
            a,b=map(np.stack,zip(*vals));delta=a-b;ci=np.quantile(delta.mean(0)[boot].mean(1),[.025,.975]);each=delta.mean(1)
            result[metric]=dict(left=float(a.mean()),right=float(b.mean()),relative_pct=float(100*(a.mean()/b.mean()-1)) if b.mean() else None,per_seed_abs=each.tolist(),ci95=ci.tolist(),win=bool(min(each)>0 and ci[0]>0) if metric!='bpb' else bool(max(100*(a.mean(1)/b.mean(1)-1))<=-2))
        return result
    pairs=[('kda_mix',r) for r in ['standard','gdn_mix','kda_one','frozen_off']]+[('gdn_mix','gdn_one'),('kda_one','gdn_one'),('kda_eight','kda_mix'),('kda_eight','gdn_eight')]
    contrasts={f'{l}_vs_{r}':v for l,r in pairs if (v:=comparison(l,r)) is not None}
    req=[f'kda_mix_vs_{r}' for r in ['standard','gdn_mix','kda_one']]
    passed=all(contrasts[k]['f1']['win'] for k in req) if all(k in contrasts for k in req) else False if any(k in contrasts and not contrasts[k]['f1']['win'] for k in req) else None
    costs={f'{r}_s{s}':{k:x[k] for k in ('step_time_s','allocated_gib','reserved_gib','quiet_before','quiet_after','trainable','total_train_tokens')} for (r,s),x in records.items()}
    return dict(sha=SHA,sources=source,contrasts=contrasts,cost=costs,primary=passed,complete=len(records)==14)
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'cpu_report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            o=build();f=OUT/('paired_'+SHA[:8]+'.json');t=f.with_suffix('.tmp');t.write_text(json.dumps(o,allow_nan=False)+'\n');t.replace(f)
            if o['complete']:break
            time.sleep(12)
