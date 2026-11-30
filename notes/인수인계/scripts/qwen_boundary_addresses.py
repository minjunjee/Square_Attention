"""Bounded causal spelling reconstruction for Qwen's lexical branch. The native token stream is unchanged."""
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from random import Random

import torch

def build_table(tok, vocab_size):
    vocab=tok.get_vocab()
    single=torch.arange(vocab_size+1,dtype=torch.long)
    ends=torch.zeros(vocab_size+1,dtype=torch.bool)
    triples={2:{},3:{}}
    records={}
    special=set(tok.all_special_ids)
    for symbol,i in vocab.items():
        if i in special or i>=vocab_size:continue
        # A pattern can never begin inside a preceding ASCII or Unicode word.
        text=tok.decode([i],clean_up_tokenization_spaces=False)
        ends[i]=bool(text and text[-1].isalpha())
        target=vocab.get('Ġ'+symbol)
        if target is not None and target not in special and text.isalpha() and tok.decode([target],clean_up_tokenization_spaces=False)==' '+text:
            single[i]=target
        if not symbol.startswith('Ġ') or not re.fullmatch(r' [A-Za-z]{1,32}',text):continue
        word=text[1:]
        raw=tuple(tok.encode(word,add_special_tokens=False))
        if not raw or tok.decode(list(raw),clean_up_tokenization_spaces=False)!=word:continue
        records[word]=(raw,i)
        if len(raw) in triples:
            assert raw not in triples[len(raw)]
            triples[len(raw)][raw]=i
    base=vocab_size+1
    assert base**3<2**63 and vocab_size not in vocab.values()
    def integer(pattern):
        key=0
        for token in pattern:key=key*base+token
        return key
    tables=[]
    for size in (2,3):
        vals=sorted((integer(pattern),v) for pattern,v in triples[size].items())
        k=torch.tensor([x[0] for x in vals],dtype=torch.long)
        v=torch.tensor([x[1] for x in vals],dtype=torch.long)
        assert k.numel()>0 and k.unique().numel()==k.numel()
        # Derange destinations only among patterns of the same token length.
        g=torch.Generator().manual_seed(60140+size)
        order=torch.randperm(len(v),generator=g)
        perm=v.clone();perm[order]=v[order.roll(1)]
        assert (perm!=v).all()
        tables.append((k,v,perm))
    digest=hashlib.sha256()
    for t in (single,ends,*[v for group in tables for v in group]):digest.update(t.numpy().tobytes())
    return (vocab_size,single,ends,tables),records,digest.hexdigest()


def to_device(table,device):
    limit,one,boundary,groups=table
    return limit,one.to(device),boundary.to(device),[tuple(t.to(device) for t in g) for g in groups]


def addresses(ids,previous,table,mode):
    assert mode in ('join','single','sham')
    size,one,boundary,groups=table
    if previous is None:previous=ids.new_full((ids.shape[0],3),size)
    all_ids=torch.cat((previous,ids),dim=1)
    result=one[ids]
    base=size+1
    for n,(keys,targets,perm) in enumerate(groups,2):
        at=3-n+1
        code=all_ids[:,at:at+ids.shape[1]]
        for j in range(1,n):code=code*base+all_ids[:,at+j:at+j+ids.shape[1]]
        loc=torch.searchsorted(keys,code.contiguous()).clamp_max(keys.numel()-1)
        candidate=(keys[loc]==code)&(~boundary[all_ids[:,at-1:at-1+ids.shape[1]]])
        use=targets[loc] if mode!='sham' else perm[loc]
        result=torch.where(candidate & (mode!='single'),use,result)
    return result,all_ids[:,-3:]


def cpu_audit():
    assert os.uname().nodename=='aiclass' and os.environ['CUDA_VISIBLE_DEVICES']==''
    from transformers import AutoConfig,AutoTokenizer
    from huggingface_hub import snapshot_download
    snap=Path(snapshot_download('Qwen/Qwen3.5-0.8B-Base',revision='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',
                                cache_dir=os.environ['HF_HUB_CACHE'],local_files_only=True))
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    size=AutoConfig.from_pretrained(snap,local_files_only=True).text_config.vocab_size
    table,records,sha=build_table(tok,size)
    pool=[]
    for i in range(256,18000):
        raw=tok.decode([i],clean_up_tokenization_spaces=False)
        if re.fullmatch(r' [a-z]{3,7}',raw) and tok.encode(raw,add_special_tokens=False)==[i]:pool.append((raw[1:],i))
    Random(221109).shuffle(pool)
    report={}
    for bank,words in [('J',pool[:192]),('Htrain',pool[192:384]),('oracle',pool[384:576])]:
        scores=Counter()
        for word,target in words:
            msg='\n'+word+' ->'
            feat=tok(msg,add_special_tokens=False,return_offsets_mapping=True)
            idx=[i for i,(a,b) in enumerate(feat['offset_mapping']) if max(a,1)<min(b,1+len(word))][-1]
            ids=torch.tensor([feat['input_ids']])
            for m in ('single','join','sham'):
                out,_=addresses(ids,None,table,m)
                parts=[];carry=None
                for token in ids.split(1,dim=1):
                    x,carry=addresses(token,carry,table,m);parts.append(x)
                assert torch.equal(out,torch.cat(parts,1))
                scores[m]+=int(out[0,idx]==target)
                scores[m+'_early']+=int(any(out[0,j]==target for j in range(idx)))
            scores['raw_split']+=len(tok.encode(word,add_special_tokens=False))>1
        report[bank]=dict(scores,n=len(words))
    p=Path('results/boundary_addresses');p.mkdir(exist_ok=True)
    result=dict(table_sha=sha,words=len(records),bpe_lengths=dict(Counter(len(v[0]) for v in records.values())),coverage=report)
    temp=p/'audit.tmp';temp.write_text(json.dumps(result)+'\n');temp.replace(p/'audit.json');print(json.dumps(result),flush=True)

if __name__=='__main__':cpu_audit()
