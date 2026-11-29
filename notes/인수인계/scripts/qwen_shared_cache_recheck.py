"""Dispatch only the cache-precision diagnostic for an original G job that actually failed its greedy stress test."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
S=Path('/data/daehan/tmp/l09')
ORIG='73caef29aea72f888479f50ea207e8d35ef82907fac4d841818985aeed98fbca'
FIX='4dfb90d1f63faba168c9bad08d4ce3a99d2745ed2e1b43ebdec2add19f310da7'
OUT=Path('results/sft_0.13_G/answer');MARK=Path('results/verification_0.13_G')
ROWS=('one','two','raw_two','rotated')
def tick():
    with (S/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={r[4] for line in f if len(r:=line.split())==8 and r[1]=='CMD'}
        for row in ROWS:
            if all((OUT/f'{row}_s{s}_e00f3ace_{ORIG[:8]}.json').exists() for s in (0,1)):continue
            offenders=[str(p) for p in Path('logs/sched').glob(f'CMD_shared_address_answer_{row}_*_{ORIG[:8]}.out') if 'AssertionError: cached greedy generation differs on native-stable prompt' in p.read_text(errors='replace')]
            if not offenders:continue
            markers=[x for p in MARK.glob('probe_'+row+'_*.json') if (x:=json.loads(p.read_text()))['initial_test']['verification_sha']==FIX and x['notebook_sha']==ORIG]
            requests=[('probe',0,6.3)] if not markers else []
            if markers:
                r,=markers;assert r['steps']==2 and r['trainable']==r['grad_params']==2822500
                for s in (0,1):
                    if (OUT/f'{row}_s{s}_e00f3ace_{ORIG[:8]}.json').exists():continue
                    label=f'shared_address_answer_{row}_train_s{s}_{ORIG[:8]}'
                    if label in known and not any(label in o for o in offenders):continue
                    requests.append(('train',s,math.ceil(10*(1.25*r['reserved_gib']+.25))/10))
            for mode,seed,cap in requests:
                key=f'shared_cache_{row}_{mode}_s{seed}_{FIX[:8]}'
                if key in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                assert 0<cap<=6.3
                f.write(f'-4 CMD {FIX} 0.13_Gcache {key} {cap+2:.1f} 93 {env}\n');f.flush();known.add(key);print(key,flush=True)
    return all((OUT/f'{row}_s{s}_e00f3ace_{ORIG[:8]}.json').exists() for row in ROWS for s in (0,1))
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.13').glob('0.13_Gcache *.ipynb')).read_bytes()).hexdigest()==FIX
    with (S/'shared_addr_cachechecks.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(9)
