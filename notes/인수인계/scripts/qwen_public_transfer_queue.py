"""Queue per-checkpoint maximum-length probes and language evaluations on the existing ledger."""
from pathlib import Path
import fcntl,hashlib,json,math,os,time

EVA='eb5f5eca1d818d5a2a0741d145259766f8161a9d228b4c7f5060c31e62d8250c'
SOURCES={'0.14_C':'0e8b501a23ab503d4cf0986474ce6bcf4737197f0d40c049b6252a4572dd0690',
         '0.14_E':'740ecfa853f4cbea9209d25986b82380fa1b0f1d001f1549a3e51946405355dc',
         '0.14_F':'0a1860fc1b5c212ba5457b38d652f1d371aede617cc00f3f2f10ccbb94de29c3',
         '0.13_H':'d1d95f3a33c819352aa275bb9350ba340c1528dc7ded0908ecb341017f9f0fff'}
ARMS={'0.14_C':{'answer':('head_delta','head_endpoint')},'0.14_E':{'roles':('two','one')},
      '0.14_F':{'aligned':('two','one')},'0.13_H':{'answer':('all_lora','square'),'pair':('all_lora','square')}}
SPELL_PROFILE=os.environ.get('NB_TRANSFER_PROFILE')=='spelling'
NOTEBOOK='0.14_Hgeneral' if SPELL_PROFILE else '0.14_Cgeneral'
if SPELL_PROFILE:
    EVA='b8e07bde9ec955778c80dddf9d29e3c2390b4af7dd6e6376f56bce52c89509d7'
    SOURCES={'0.14_H':'338c9404d53f51fe62ba4b23755566b498bf2d568a8c86d01bddb79b15096e59'}
    ARMS={'0.14_H':{'join':('two','one')}}
LATENT_PROFILE=os.environ.get('NB_TRANSFER_PROFILE')=='latent'
if LATENT_PROFILE:
    NOTEBOOK='0.14_Lgeneral'
    EVA='c741dad279f5f0712a0bca62d1bdf2923a73ae4f12ddcde4889453d9ecb2ad3d'
    SOURCES={'0.14_L':'387de1bccbca41611b9ae3beda46e4a6a7d77f2ce8cffe2654098b01a91ee912'}
    ARMS={}  # Hotpot primary failed; preserve any evaluation that already started.
HOTPOT_PROFILE=os.environ.get('NB_TRANSFER_PROFILE')=='hotpot'
if HOTPOT_PROFILE:
    NOTEBOOK='0.14_Pgeneral'
    EVA='be3942b3e20ae6b483664e92cf625c4db76ee91f5e978c95dad6b388348e3da7'
    SOURCES={'0.14_P':'051aa43370e4ef5e319ced1d1a73590c6a21a6ada95d01d8d96af6b7276ea4fb'}
    # P's prespecified Hotpot comparisons have finished without superiority. Its two external tasks remain held.
    ARMS={}
SPOOL=Path('/data/daehan/tmp/l09')
ROOT=Path('results/general_public_0.14')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'


def tick():
    done=0
    with (SPOOL/'queue.txt').open('a+') as q:
        fcntl.flock(q,fcntl.LOCK_EX);q.seek(0)
        known={w[4] for line in q if len(w:=line.split())==8 and w[1]=='CMD'}
        for family,objectives in ARMS.items():
            src=SOURCES[family]
            for arm,rows in objectives.items():
                for row in rows:
                    for seed in (0,1):
                        key=f'{row}_s{seed}_e00f3ace'
                        folder_src=Path('results/sft_'+family) if HOTPOT_PROFILE else Path('results/sft_'+family)/arm
                        original=folder_src/f'{key}_{src[:8]}.json'
                        if not original.exists():continue
                        origin=json.loads(original.read_bytes())
                        assert (origin['steps'],origin['total_train_tokens'],origin['gpu'],origin['host'],origin['notebook_sha'])==(64,36587 if HOTPOT_PROFILE else 51252,GPU,'aiclass',src)
                        assert origin['row']==row and origin['seed']==seed and len(origin['items'])==128
                        for task in ('twowiki','wikitext'):
                            folder=ROOT/family/arm;name=f'{task}_{key}_{EVA[:8]}.json'
                            target=folder/name
                            def validate(record,phase):
                                assert (record['family'],record['objective'],record['row'],record['seed'],record['task'],record['phase'],record['source_sha'],record['evaluator_sha'])==(family,arm,row,seed,task,phase,src,EVA)
                            if target.exists():
                                r=json.loads(target.read_bytes());validate(r,'eval')
                                assert (r['count']==128 if task=='twowiki' else r['tokens']==261409)
                                done+=1;continue
                            mode='probe'
                            # A separate CUDA cap covers the larger 512-token score block and the full 24-token cache decode.
                            cap=5.0 if task=='twowiki' else (7.0 if LATENT_PROFILE else 6.0)
                            marker=folder/('probe_'+name)
                            if marker.exists():
                                m=json.loads(marker.read_bytes());validate(m,'probe')
                                assert m['cap_gib']==cap and 0<m['reserved_gib']<=cap
                                cap=math.ceil(10*(1.25*m['reserved_gib']+.25))/10;mode='train'
                            job=f'publiclang_{family.replace(".","")}_{arm}_{row}_{task}_s{seed}_{mode}_{EVA[:8]}'
                            if job in known:continue
                            env=dict(NB_LANGUAGE_FAMILY=family,NB_LANGUAGE_OBJECTIVE=arm,NB_ROW=row,NB_SEED=str(seed),
                                     NB_E_TASK=task,NB_MODE=mode,NB_MEM_CAP_GB=f'{cap:.1f}',NB_QA_ROOT='/data/daehan/qa_data',
                                     HF_HUB_CACHE='/data/daehan/hf_home/hub',HF_HUB_OFFLINE='1')
                            if family=='0.13_H':env['NB_H_OBJECTIVE']=arm
                            if family=='0.14_E':env['NB_ROLE_OBJECTIVE']=arm
                            if family=='0.14_F':env['NB_RIDGE_KIND']=arm
                            if family=='0.14_H':env['NB_SPELL']=arm
                            args=','.join(f'{k}={v}' for k,v in env.items())
                            q.write(f'-1 CMD {EVA} {NOTEBOOK} {job} {cap+2:.1f} 93 {args}\n')
                            q.flush();known.add(job);print(job,cap,flush=True)
    return done==4*sum(len(rows) for goals in ARMS.values() for rows in goals.values())


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    path=next(Path('code/0.14').glob(NOTEBOOK+' *.ipynb'))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==EVA
    with (SPOOL/('qwen_hotpot_language_014.lock' if HOTPOT_PROFILE else 'qwen_latent_language_014.lock' if LATENT_PROFILE else 'qwen_spelling_language_014.lock' if SPELL_PROFILE else 'qwen_public_language_014.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(15)
