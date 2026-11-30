"""Same-input ablations of supervised writes and regularized least squares in two Qwen layers."""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

from qwen_capacity_sft_report import HOT, J, atomic, paired, sha
from qwen_role_learning_queue import ARMS as E_ARMS, SHA as E
from qwen_ridge_learning_queue import ARMS as F_ARMS, SHA as F
from qwen_same_start_queue import SHA as H, TRAIN
from qwen_same_start_report import graph_scores

REGISTRY={'H':('0.13_H',H,[('answer','all_lora')]),'E':('0.14_E',E,E_ARMS),'F':('0.14_F',F,F_ARMS)}
PAIRS={'Eroles_two':['Hanswer_all_lora','Eroles_one','Eanswer_two','Ewrites_two','Esham_two','Eroles_two_one','Eroles_two_rotated'],
       'Faligned_two':['Hanswer_all_lora','Faligned_one','Fmisaligned_two','Eroles_two','Faligned_two_one','Faligned_two_rotated']}
OUT=Path('results/role_ridge_ablation')
GPU='NVIDIA RTX PRO 6000 Blackwell Server Edition'


def result_paths():
    for family,(version,digest,arms) in REGISTRY.items():
        for kind,row in arms:
            for seed in (0,1):
                name=f'{row}_s{seed}_e00f3ace_{digest[:8]}.json'
                yield family,version,digest,kind,row,seed,Path('results/sft_'+version)/kind/name


def collect():
    data={};source={};inputs={};graphs=None;diagnostics={};splits=None
    for family,version,digest,kind,row,seed,path in result_paths():
        if not path.is_file():continue
        r=json.loads(path.read_bytes());label=family+kind+'_'+row
        assert (r['notebook_sha'],r['host'],r['gpu'],r['steps'],r['mode'],r['seed'],r['row'],r['train_manifest'],r['dev_manifest'],r['j_manifest'],r['total_train_tokens'])==(digest,'aiclass',GPU,64,'train',seed,row,TRAIN,HOT,J,51252)
        field={'0.14_F':'write_mode','0.14_H':'spelling_mode','0.14_J':'selection'}.get(version,'objective')
        assert r[field]==kind
        assert len(r['recall'])==512 and len(r['same_start'])==256 and len(r['items'])==128
        identity=(r['revision'],r['weight_sha'],r['order_sha'],r['standard_lora_initial_sha'],r['train_answer_tokens'])
        assert inputs.setdefault(seed,identity)==identity
        sig=(r['bridge_bank'],r['answer_bank'],[(a['id'],a['target']) for a in r['same_start']+r['recall']],[(a['id'],a['answer']) for a in r['items']])
        if graphs is not None:assert sig==graphs
        graphs=sig
        source[label,str(seed)]={'file':str(path),'sha256':sha(path),'parameters':r['trainable'],'reserved_gib':r['reserved_gib'],'step_s':r['step_time_s']}
        if 'selector_readout' in r:diagnostics[label,str(seed)]=r['selector_readout']
        if 'source_bpe_lengths' in r:
            form=r['source_bpe_lengths']
            selected=np.array([max(form[f'64/{g}/0/2'])>1 for g in range(64)])
            assert all(form[f'64/{g}/0/2']==form[f'64/{g}/1/2'] for g in range(64))
            if splits is not None:assert np.array_equal(splits,selected)
            splits=selected
        for extra in ('','_one','_rotated','_soft','_kv','_q'):
            if 'same_start'+extra not in r:continue
            stats={str(n):graph_scores(r['same_start'+extra],r['recall'+extra],n) for n in (16,64)}
            if extra=='':
                stats['Hotpot']={m:np.asarray([x[m] for x in r['items']]) for m in ('f1','em','bpb')}
            data[label+extra,seed]=stats
    if splits is not None:
        for group in data.values():
            for key,mask in [('64_with_split',splits),('64_without_split',~splits)]:
                group[key]={m:v[mask] for m,v in group['64'].items()}
    tables={};raw={}
    for (label,seed),tasks in data.items():
        raw.setdefault(label,{})[seed]={t:{m:float(v.mean()) for m,v in metrics.items()} for t,metrics in tasks.items()}
    for cand,refs in PAIRS.items():
        for ref in refs:
            if not all((x,s) in data for x in (cand,ref) for s in (0,1)):continue
            ck=cand+'_vs_'+ref
            tables[ck]={}
            for task in data[cand,0].keys() & data[ref,0].keys():
                current={}
                for m in data[cand,0][task]:
                    aa,bb=[np.stack([data[arm,s][task][m] for s in (0,1)]) for arm in (cand,ref)]
                    stat=paired(aa,bb,lower=(m=='bpb'))
                    if m in ('one_margin','two_margin'):
                        stat.pop('relative_percent');stat.pop('per_seed_relative_percent')
                    current[m]=stat
                tables[ck][task]=current
    return dict(sources={'/'.join(k):v for k,v in source.items()},selectors={'/'.join(k):v for k,v in diagnostics.items()},
                raw=raw,contrasts=tables,split_graph_count=int(splits.sum()) if splits is not None else None,count=len(source),expected=sum(2*len(v[2]) for v in REGISTRY.values()))


if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=-1
        while True:
            count=sum(path.is_file() for *_,path in result_paths())
            if count!=last:
                result=collect()
                atomic(OUT/'paired.json',result);last=count
                print(count,result['expected'],flush=True)
                if count==result['expected']:break
            time.sleep(15)
