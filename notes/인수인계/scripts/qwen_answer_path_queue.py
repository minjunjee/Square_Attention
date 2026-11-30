"""Register same-device frozen diagnostics; each seed gets its own worst-case probe."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
SHA='5164a67d2b1959ae5f397a9c2b0a28c6122cf6dc9872207537ff79b319eeb10a'
SP=Path('/data/daehan/tmp/l09');OUT=Path('results/answer_path_0.15_B')
def tick():
    done=0
    with (SP/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);known={c[4] for l in f if len(c:=l.split())==8 and c[1]=='CMD'}
        for seed in (0,1):
            for row in ('early_two','all_lora'):
                key=f'{row}_s{seed}_e00f3ace_{SHA[:8]}';full=OUT/(key+'.json');probe=OUT/('probe_'+key+'.json')
                if full.is_file():
                    j=json.loads(full.read_bytes());assert j['identity'][0]==SHA and j['n']==128;done+=1;continue
                if probe.is_file():
                    j=json.loads(probe.read_bytes());assert j['identity'][0]==SHA and j['mode']=='probe' and j['n']>=2
                    mode='eval';cap=math.ceil(10*(1.25*j['reserved_gib']+.25))/10
                else:mode='probe';cap=5.9
                assert 0<cap<=8
                name=f'qa_answer_path_{row}_s{seed}_{mode}_{SHA[:8]}'
                if name in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                f.write(f'-3 CMD {SHA} 0.15_B {name} {cap+2:.1f} 93 {env}\n');f.flush();known.add(name);print(name,cap,flush=True)
    return done==4
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.15').glob('0.15_B *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SP/'qwen_answer_path_015b.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(11)
