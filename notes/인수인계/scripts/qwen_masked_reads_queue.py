"""Register SFT on unchanged input tokens, with each mask condition measured on its longest input."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
SHA='dce58396597c550fc4b343cf93aa0a70f457ed39bae440ceca0a54e8372121af'
SP=Path('/data/daehan/tmp/l09');OUT=Path('results/sft_0.17_D')
def tick():
    done=0
    with (SP/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);known={c[4] for l in f if len(c:=l.split())==8 and c[1]=='CMD'}
        for seed in (0,1):
            for row in ('standard','aligned_two','aligned_one'):
                key=f'{row}_s{seed}_e00f3ace_{SHA[:8]}';full=OUT/row/(key+'.json'); marker=hashlib.sha256(f'aiclass/NVIDIA RTX PRO 6000 Blackwell Server Edition/{SHA}'.encode()).hexdigest()[:12];probe=OUT/row/f'probe_{row}_s{seed}_{marker}.json'
                if full.is_file():
                    j=json.loads(full.read_bytes());assert j['identity'][0]==SHA and len(j['items'])==256 and j['steps']==64;done+=1;continue
                if probe.is_file():
                    j=json.loads(probe.read_bytes());assert j['identity'][0]==SHA and j['mode']=='probe' and j['steps']==2
                    assert j['grad_params']==j['trainable']==2705664+(0 if row=='standard' else 32)
                    if row!='standard':
                        # The installed GDN kernel receives FP32 queries at this hook.
                        assert j['extra_state_bytes']==16*128*4+1 and j['nonzero_probe']['logit_max']>0
                    assert j['mask_delta']>0 and len(set(j['masked_calls_per_full_layer']))==1 and min(j['masked_calls_per_full_layer'])>=5
                    mode='train';cap=math.ceil(10*(1.25*j['reserved_gib']+.25))/10
                else:mode='probe';cap=18.
                assert 0<cap<=18
                name=f'qa_mask_document_{row}_s{seed}_{mode}_{SHA[:8]}'
                if name in known:continue
                env=f'NB_ROW={row},NB_SEED={seed},NB_MODE={mode},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub,HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1'
                f.write(f'-3 CMD {SHA} 0.17_D {name} {cap+2:.1f} 93 {env}\n');f.flush();known.add(name);print(name,cap,flush=True)
    return done==6
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and hashlib.sha256(next(Path('code/0.17').glob('0.17_D *.ipynb')).read_bytes()).hexdigest()==SHA
    with (SP/'qwen_masked_reads_017d.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        while not (OUT/f'segments_{SHA[:8]}.json').is_file():time.sleep(5)
        while not tick():time.sleep(11)
        from qwen_masked_reads_report import summarize
        summarize()
