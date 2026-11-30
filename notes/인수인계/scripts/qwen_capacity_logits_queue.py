"""Measure saved E source/bridge/endpoint logits on the original GPU and checkpoints."""
from pathlib import Path
import fcntl,hashlib,json,math,os,time

E='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
SHA='dec6e4276690121b74bbde7101db958884348f0d5d03022fd68a3b2c3e6c1f59'
SPOOL=Path('/data/daehan/tmp/l09')
ARMS=[('answer','all_lora'),('answer','square'),('answer','plain'),('mid','square'),('shuffled','square')]
def scan():
    completed=0
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);known={r[4] for line in f if len(r:=line.split())==8 and r[1]=='CMD'}
        for obj,row in ARMS:
            for seed in (0,1):
                src=Path('results/sft_0.13_E')/obj/f'{row}_s{seed}_e00f3ace_{E[:8]}.json'
                if not src.is_file():continue
                train=json.loads(src.read_bytes());assert (train['notebook_sha'],train['objective'],train['row'],train['seed'],train['steps'])==(E,obj,row,seed,64)
                root=Path('results/capacity_logits_0.13_E')/obj;name=f'{row}_s{seed}_e00f3ace_{SHA[:8]}.json'
                if (root/name).exists():
                    end=json.loads((root/name).read_bytes());assert end['canonical']==E and end['evaluator_sha']==SHA and end['phase']=='eval' and len(end['tables']['recall'])==128
                    completed+=1;continue
                marker=root/('probe_'+name);mode='probe';cap=3.0
                if marker.exists():
                    m=json.loads(marker.read_bytes());assert m['canonical']==E and m['evaluator_sha']==SHA and m['phase']=='probe' and 0<m['reserved_gib']<=cap
                    cap=math.ceil(12*m['reserved_gib'])/10;mode='train'
                job=f'capacitylogits_{obj}_{row}_s{seed}_{mode}_{SHA[:8]}'
                if job in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_E_OBJECTIVE={obj},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                prio=-1 if obj=='answer' and row in ('square','all_lora') else 0
                f.write(f'{prio} CMD {SHA} 0.13_Elogits {job} {cap+2:.1f} 93 {env}\n');f.flush();known.add(job);print(job,cap,flush=True)
    return completed==10
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.13').glob('0.13_Elogits *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'capacity_logits_013e.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not scan():time.sleep(12)
