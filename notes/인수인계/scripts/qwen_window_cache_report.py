"""Summarize completed 128-item frozen runs and pair arm differences under each decode mode."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

SHA='05840d3c1f3a9a7c3d0aa6c930dd2bbca57e1e9970dfae0e0f8ab1af7dd9d1d0'
TRAIN='9381ff4488f2877ee5f7bc394a7334899d8cfefcb8438ded90bd0ba987d11f5a'
NATIVE='39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e'
OUT=Path('results/cache_0.15_E')
ARMS=('native','local','once','twice')


def read_results():
    runs={};sources={};ids=None;validation={}
    for arm in ARMS:
        for phase in ('pre','s0','s1'):
            seed=int(phase[-1]) if phase!='pre' else 0
            path=OUT/arm/phase/f'all_lora_s{seed}_e00f3ace_{SHA[:8]}.json'
            if not path.is_file():continue
            data=path.read_bytes();r=json.loads(data);rows=r['rows']
            assert len(rows)==128 and r['layout']==arm and r['phase']==phase and r['identity'][0]==SHA
            keys=[(x['id'],x['answer']) for x in rows]
            if ids is None:ids=keys
            assert keys==ids and len({k[0] for k in keys})==128
            key=f'{arm}/{phase}';sources[key]=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())
            runs[(arm,phase)]=rows
            if phase=='pre':continue
            is_native=arm=='native';version=NATIVE if is_native else TRAIN
            base=Path('results/sft_0.11_I') if is_native else Path('results/sft_0.15_E')/arm
            orig=json.loads((base/f'all_lora_s{seed}_e00f3ace_{version[:8]}.json').read_bytes())
            assert orig['notebook_sha']==version and [(x['id'],x['answer']) for x in orig['items']]==keys and orig['steps']==64
            validation[key]=dict(original_disagreements=sum(x['prediction']!=y['cached']['prediction'] for x,y in zip(orig['items'],rows)),
                                 saved_checkpoint_sha=r['source_checkpoint_sha'])
    return runs,sources,validation


def array(runs,arm,phases,mode,metric):
    return np.array([[x[mode][metric] for x in runs[arm,phase]] for phase in phases])


def pair(a,b,indices):
    diffs=a-b
    bounds=np.quantile(diffs.mean(axis=0)[indices].mean(axis=1),[.025,.975])
    return dict(candidate=float(a.mean()),reference=float(b.mean()),delta=float(diffs.mean()),
                ci95=bounds.tolist(),per_seed=diffs.mean(axis=1).tolist())


def build():
    runs,sources,validation=read_results()
    ix=np.random.default_rng(150505).integers(0,128,(10000,128))
    impacts={};contrasts={}
    for arm,phase in runs:
        rows=runs[arm,phase]
        impacts[f'{arm}/{phase}']=dict(changed_answers=sum(x['cached']['prediction']!=x['full']['prediction'] for x in rows),
            changed_tokens=sum(x['cached']['tokens']!=x['full']['tokens'] for x in rows),
            changed_ids=[x['id'] for x in rows if x['cached']['prediction']!=x['full']['prediction']],
            metrics={m:pair(array(runs,arm,[phase],'cached',m),array(runs,arm,[phase],'full',m),ix) for m in ('f1','em')})
    for phases,phasekey in ((('pre',),'pre'),(('s0','s1'),'trained')):
        for a,b in (('once','local'),('twice','local'),('twice','once'),('twice','native'),('local','native')):
            if any((arm,p) not in runs for arm in (a,b) for p in phases):continue
            contrasts[f'{phasekey}/{a}-vs-{b}']={mode:{m:pair(array(runs,a,phases,mode,m),array(runs,b,phases,mode,m),ix)
                                                       for m in ('f1','em')} for mode in ('cached','full')}
    return dict(sources=sources,trained_replay=validation,cache_minus_full=impacts,arm_comparisons=contrasts)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    previous=None
    while True:
        result=build()
        if result['sources']!=previous:
            end=OUT/'paired_generation.json';tmp=end.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(end)
            previous=result['sources'];print(list(previous),flush=True)
        if len(previous)==12:break
        time.sleep(25)
