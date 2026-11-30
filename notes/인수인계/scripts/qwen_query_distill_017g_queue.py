"""Register 10 Qwen training rows only after the corresponding full-length GPU probe."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
SHA='7c742fc33f8952fa19279b89889dd03eaf1312b5eaa8cff9e24f28a01316a821'
SP=Path('/data/daehan/tmp/l09');OUT=Path('results/sft_0.17_G')
def tick():
    done=0
    with (SP/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);known={c[4] for l in f if len(c:=l.split())==8 and c[1]=='CMD'}
        for seed in (0,1):
            for row in ('two','standard','native','one','shuffled'):
                key=f'{row}_s{seed}_e00f3ace_{SHA[:8]}';full=OUT/row/(key+'.json'); marker=hashlib.sha256(f'aiclass/NVIDIA RTX PRO 6000 Blackwell Server Edition/{SHA}'.encode()).hexdigest()[:12];probe=OUT/row/f'probe_{row}_s{seed}_{marker}.json'
                if full.is_file():
                    j=json.loads(full.read_bytes());assert j['identity'][0]==SHA and len(j['items'])==256 and j['steps']==64;done+=1;continue
                if probe.is_file():
                    j=json.loads(probe.read_bytes());assert j['identity'][0]==SHA and j['mode']=='probe' and j['steps']==2
                    mode='train';cap=math.ceil(10*(1.25*j['reserved_gib']+.25))/10
                else:mode='probe';cap=18.0
                assert 0<cap<=22
                name=f'qa_gdn_qdistill_{row}_s{seed}_{mode}_{SHA[:8]}'
                if name in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                f.write(f'-3 CMD {SHA} 0.17_G {name} {cap+2:.1f} 93 {env}\n');f.flush();known.add(name);print(name,cap,flush=True)
    return done==10
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.17').glob('0.17_G *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SP/'qwen_gdn_query_017g.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(11)
        import runpy
        runpy.run_path(str(Path(__file__).with_name("qwen_query_distill_017g_report.py")),run_name="__main__")
