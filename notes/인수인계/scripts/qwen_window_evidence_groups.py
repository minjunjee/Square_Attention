"""Post-hoc lexical-distance groups in the existing 128 HotpotQA evidence prompts."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

SHA="9381ff4488f2877ee5f7bc394a7334899d8cfefcb8438ded90bd0ba987d11f5a"
REV="da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
PARENT="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
DEV_MANIFEST="1dcec89b23ab188765313adaa52f190450465834ed3c8548156477db0d46350e"
RAW_DEV="eab198c5551569ea1946f7e0ba0495b226270603c8106e6b9faef9a2018b7ef6"
OUT=Path("results/sft_0.15_E")
LABELS=("near_only","far_only","both","crossing_only","absent")


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def make_groups():
    source=json.loads((Path("tmp/q35_sft_oracle")/PARENT/"dev.json").read_bytes())
    assert len(source)==128 and digest(source)=="24edbf95519b77fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"
    parent=AutoTokenizer.from_pretrained(Path("/data/daehan/hf_home/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots")/PARENT,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(Path("/data/daehan/tmp/l09/public_models/qwen3_06_base")/REV,local_files_only=True)
    check=[];raw=[];groups=[]
    for row in source:
        prompt=parent.decode(row["prompt"],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        prefix="Read the evidence and answer briefly.\n"
        left=len(prefix);right=prompt.rindex("\nQuestion: ")
        assert prompt.startswith(prefix) and prompt.endswith("\nAnswer:")
        tokens=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
        spans=tokens["offset_mapping"]
        positions=[i for i,(a,b) in enumerate(spans) if a<right and b>left]
        near=set(positions[-32:]);far=set(positions[:-32])
        gold=row["gold"]
        pattern=r"(?<!\w)"+r"\s+".join(re.escape(w) for w in gold.split())+r"(?!\w)"
        matches=[]
        for hit in re.finditer(pattern,prompt[left:right],flags=re.IGNORECASE):
            a,b=left+hit.start(),left+hit.end()
            ix={i for i in positions if spans[i][0]<b and spans[i][1]>a}
            assert ix
            side="near" if ix<=near else "far" if ix<=far else "crossing"
            matches.append(dict(first_token=min(ix),last_token=max(ix),side=side))
        sides={x["side"] for x in matches}
        group=("both" if {"near","far"}<=sides else "near_only" if "near" in sides else "far_only" if "far" in sides else "crossing_only" if matches else "absent")
        groups.append(dict(id=row["id"],answer=gold,group=group,matches=matches,evidence_tokens=len(positions),
                           near_first=min(near),near_last=max(near),prompt_tokens=len(tokens["input_ids"])))
        check.append(dict(id=row["id"],prompt=tokens["input_ids"],answer=tok.encode(" "+gold,add_special_tokens=False),gold=gold,group=row["group"]))
        raw.append([row["id"],prompt,gold,row["group"]])
    assert digest(check)==DEV_MANIFEST and digest(raw)==RAW_DEV
    return groups


def compare(groups):
    arms={};sources={}
    for name,version,prefix in [('local',SHA,OUT/'local'),('once',SHA,OUT/'once'),('twice',SHA,OUT/'twice'),
                                ('no_window','ac14f091a51c812ccf6e4f1683cedfd151a00bb7975dbbf74a8700606f5ec7c1',Path('results/sft_0.15_A/spread7')),
                                ('native','39e11ea54bcb997fe92a252ed39242839d8e1b3f09f771bf2b852926dc7f0e4e',Path('results/sft_0.11_I'))]:
        rows=[]
        for seed in (0,1):
            path=prefix/f'all_lora_s{seed}_e00f3ace_{version[:8]}.json'
            if not path.exists():break
            data=path.read_bytes();rec=json.loads(data)
            assert rec['notebook_sha']==version and rec['dev_manifest']==DEV_MANIFEST and rec['raw_dev']==RAW_DEV and rec['steps']==64
            assert [(i['id'],i['answer']) for i in rec['items']]==[(g['id'],g['answer']) for g in groups]
            rows.append([[i[m] for m in ('f1','em','bpb')] for i in rec['items']])
            sources[f'{name}/{seed}']={'path':str(path),'sha256':hashlib.sha256(data).hexdigest()}
        if len(rows)==2:arms[name]=np.array(rows)
    results={}
    for left,right in [('once','local'),('twice','local'),('twice','once'),('local','no_window'),('local','native')]:
        if left not in arms or right not in arms:continue
        table={}
        for group in ('all',*LABELS):
            indices=[i for i,g in enumerate(groups) if group=='all' or g['group']==group]
            if not indices:continue
            a,b=arms[left][:,indices,:],arms[right][:,indices,:];d=(a-b).mean(axis=0)
            lo,hi=np.quantile(d[np.random.default_rng(150501).integers(0,len(indices),size=(10000,len(indices)))].mean(axis=1),[.025,.975],axis=0)
            table[group]=dict(n=len(indices),metrics={m:dict(candidate=a[:,:,i].mean(),reference=b[:,:,i].mean(),delta=d[:,i].mean(),
                             ci95=[lo[i],hi[i]] if len(indices)>1 else None,per_seed=(a-b).mean(axis=1)[:,i].tolist()) for i,m in enumerate(('f1','em','bpb'))})
        results[left+'-vs-'+right]=table
    return {'posthoc':True,'counts':{k:sum(g['group']==k for g in groups) for k in LABELS},'items':groups,'sources':sources,'comparisons':results}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    groups=make_groups();previous=None
    while True:
        report=compare(groups)
        if report['sources']!=previous:
            end=OUT/'evidence_distance.json';tmp=end.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(end)
            previous=report['sources'];print(report['counts'],list(report['comparisons']),flush=True)
        if len(report['comparisons'])==5 or not args.watch:break
        time.sleep(20)
