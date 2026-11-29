"""Compare a W32 softmax window with once- and twice-read delayed memory."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
from qwen_capacity_sft_report import sha

VERSION='0.15_Kgate'
SHA='261e4b5e01a0c2f83c2a71e782ef88f56014208275cc95179066264b82246dcb'
NO_WINDOW='ac14f091a51c812ccf6e4f1683cedfd151a00bb7975dbbf74a8700606f5ec7c1'
BASE='39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
SPOOL=Path('/data/daehan/tmp/l09')
OUT=Path('results/sft_'+VERSION)
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'
LAYOUTS={'plain':7,'sink':7,'sink_value':7}


def submit():
    with (SPOOL/'queue.txt').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        known={w[4] for line in f if len(w:=line.split())==8 and w[1]=='CMD'}
        device=hashlib.sha256(f'aiclass/{GPU}/{SHA}'.encode()).hexdigest()[:12]
        for ix,(layout,nlayers) in enumerate(LAYOUTS.items()):
            folder=OUT/layout;probe=folder/f'probe_all_lora_{device}.json'
            mode='probe';cap=12. if nlayers<10 else 16.
            if probe.exists():
                r=json.loads(probe.read_bytes());assert r['notebook_sha']==SHA and r['layout']==layout and len(r['selected'])==nlayers
                assert r['steps']==2 and r['trainable']==r['grad_params']==2523136 and 0<r['reserved_gib']<=r['cap_gib']
                mode='train';cap=math.ceil((1.1*r['reserved_gib'])*10)/10
            for seed in ((0,) if mode=='probe' else (0,1)):
                dest=folder/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
                job=f'massgate015k_{layout}_{mode}_s{seed}_{SHA[:8]}'
                if job in known or dest.exists():continue
                env=f'NB_LAYOUT={layout},NB_MODE={mode},NB_ROW=all_lora,NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_OFFLINE=1'
                f.write(f'{-2 if ix<2 else -1} CMD {SHA} {VERSION} {job} {cap+2:.1f} 93 {env}\n');f.flush();known.add(job);print(job,cap,flush=True)


if __name__=="__main__":
    assert os.uname().nodename=="aiclass" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert sha(next(Path("code/0.15").glob(VERSION+" *.ipynb")))==SHA
    with (SPOOL/"qwen_massgate_015k.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            submit()
            if len(list(OUT.glob("*/all_lora_s*_"+SHA[:8]+".json")))==6:break
            time.sleep(12)
