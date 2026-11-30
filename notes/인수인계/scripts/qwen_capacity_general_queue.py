"""Evaluate the six original E checkpoints on the two pinned 0.12_E tasks."""
from pathlib import Path
import fcntl,hashlib,json,math,os,time
SHA='5e4ca832c1e75113533c6c511d120d2d816ff0bb67e43a43e69c5275e465851f'
E='805b8f87b507b52bd23403204239f7aa8faad18d9c3009a735b08ff55580eb3e'
SPOOL=Path('/data/daehan/tmp/l09');OUT=Path('results/general_0.13_E')
def tick():
    done=0
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={r[4] for line in f if len(r:=line.split())==8 and r[1]=='CMD'}
        for row in ('all_lora','square','plain'):
            for seed in (0,1):
                src=Path('results/sft_0.13_E/answer')/f'{row}_s{seed}_e00f3ace_{E[:8]}.json'
                if not src.exists():continue
                trained=json.loads(src.read_bytes());assert len(trained['recall'])==512 and trained['steps']==64 and trained['notebook_sha']==E
                for task in ('twowiki','wikitext'):
                    name=f'{task}_{row}_s{seed}_e00f3ace_{SHA[:8]}.json';target=OUT/name
                    if target.exists():
                        r=json.loads(target.read_bytes());assert (r['phase'],r['task'],r['seed'],r['row'],r['source_sha'],r['evaluator_sha'])==('eval',task,seed,row,E,SHA)
                        assert len(r['items'])==128 if task=='twowiki' else r['tokens']==261409
                        done+=1;continue
                    marker=OUT/('probe_'+name);cap=3.5 if task=='wikitext' else 3.;mode='probe'
                    if marker.exists():
                        m=json.loads(marker.read_bytes());assert (m['phase'],m['source_sha'],m['evaluator_sha'],m['row'],m['seed'],m['task'])==('probe',E,SHA,row,seed,task)
                        assert 0<m['reserved_gib']<=cap;cap=math.ceil(12*m['reserved_gib'])/10;mode='train'
                    job=f'capacitygeneral_{task}_{row}_s{seed}_{mode}_{SHA[:8]}'
                    if job in known:continue
                    env=f'NB_ROW={row},NB_SEED={seed},NB_E_OBJECTIVE=answer,NB_E_TASK={task},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1'
                    f.write(f'0 CMD {SHA} 0.13_Egeneral {job} {cap+2:.1f} 93 {env}\n');f.flush();known.add(job);print(job,cap,flush=True)
    return done==12
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.13').glob('0.13_Egeneral *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SPOOL/'capacity_general_013E.lock').open('a') as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(12)
