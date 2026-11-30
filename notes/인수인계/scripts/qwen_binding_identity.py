"""Measure address closure on a disjoint word bank using ideal edge boundaries and real Qwen embeddings."""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
from random import Random

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

REV="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
ROOT=Path.cwd()
OUT=ROOT/"results/binding_identity_qwen"


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def corpus():
    snap=Path(snapshot_download("Qwen/Qwen3.5-0.8B-Base",revision=REV,cache_dir=os.environ["HF_HUB_CACHE"],local_files_only=True))
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    pool=[]
    for i in range(256,18000):
        raw=tok.decode([i],clean_up_tokenization_spaces=False)
        if re.fullmatch(r" [a-z]{3,7}",raw) and tok.encode(raw,add_special_tokens=False)==[i]:
            pool.append(raw[1:])
    Random(221109).shuffle(pool)
    words=pool[384:576]
    assert len(words)==len(set(words))==192 and not set(pool[:384])&set(words)
    forms=[[tok.encode(prefix+w,add_special_tokens=False) for w in words] for prefix in (" ","")]
    with safe_open(next(snap.glob("*.safetensors")),framework="pt",device="cpu") as f:
        key=next(k for k in f.keys() if k.endswith("language_model.embed_tokens.weight"))
        emb=f.get_slice(key)
        table=np.stack([np.stack([torch.stack([emb[t:t+1][0].float() for t in ids]).mean(0).numpy() for ids in rows]) for rows in forms])
    return words,forms,table


def main():
    assert os.uname().nodename=="aiclass" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    result=OUT/"healthy_binding_oracle.json"
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if result.exists():return
        words,forms,table=corpus()
        rng_seed=830013
        results={}
        for dim in (64,128):
            for sd in (0,1):
                rnd=np.random.default_rng(rng_seed+sd)
                proj=rnd.normal(size=(dim,table.shape[-1])).astype(np.float32)/np.sqrt(dim)
                code=unit((table@proj.T).astype(np.float32))
                identity=np.eye(dim,dtype=np.float32)
                for count in (16,64,96,128):
                    half=count//2
                    for style in ("canonical","surface"):
                        for init in ("identity","zero"):
                            storage=[]
                            for graph in range(64):
                                rng=Random(891041+count*10000+graph)
                                src,mid,dst=(rng.sample(range(i,i+64),half) for i in (0,64,128))
                                order=list(range(count));rng.shuffle(order)
                                sums=np.zeros((3,2),int)
                                for v in (0,1):
                                    ends=list(dst)
                                    if v:ends[:2]=ends[1::-1]
                                    links=list(zip(src,mid))+list(zip(mid,ends))
                                    state=identity.copy() if init=="identity" else np.zeros_like(identity)
                                    for j in order:
                                        a,b=links[j]
                                        k=code[int(style=="surface"),a]
                                        state+=np.outer(code[0,b]-state@k,k)
                                    # Same code norm, dimension and 2nd matrix multiply. Only correspondence at the hop changes.
                                    for h,word in enumerate((mid[0],src[0])):
                                        q=code[0,word]
                                        first=unit(state@q)
                                        for mode,x in enumerate((first,unit(state@first),unit(state@np.roll(first,dim//2)))):
                                            correct=int(np.argmax(code[0,128:]@x))+128==ends[0]
                                            sums[mode,h]+=int(correct)
                                storage.append(sums.tolist())
                            results[f"{dim}/{sd}/{count}/{style}/{init}"]=storage
        info=dict(version=1,revision=REV,word_bank_sha=hashlib.sha256(json.dumps(words).encode()).hexdigest(),
                  graph_seeds=64,projection_seeds=[0,1],roles="oracle edges",read_modes=["one","two","rotated_two"],
                  using_eval_or_train_words=False,one_token_at_start=sum(len(x)==1 for x in forms[1]),
                  different_spelling_ids=sum(a!=b for a,b in zip(*forms)),results=results)
        temp=result.with_suffix(".tmp");temp.write_text(json.dumps(info,separators=(",",":")));temp.replace(result)
        for dim in (64,128):
            for style in ("canonical","surface"):
                for init in ("identity","zero"):
                    items=np.array([results[f"{dim}/{sd}/64/{style}/{init}"] for sd in (0,1)])
                    print(dim,style,init, np.round(items.mean(axis=(0,1))/2,4).tolist(),flush=True)


if __name__=="__main__":
    main()
