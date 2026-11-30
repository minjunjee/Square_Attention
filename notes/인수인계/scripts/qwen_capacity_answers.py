"""Classify saved open-vocabulary guesses as source, actual intermediate, endpoint, or another word."""
import hashlib,os,time,fcntl
from pathlib import Path
import json,collections,re,random
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
assert not os.environ['CUDA_VISIBLE_DEVICES']
path=snapshot_download('Qwen/Qwen3.5-0.8B-Base',revision='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',cache_dir='/data/daehan/hf_home/hub',local_files_only=True)
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
nb=next(Path('code/0.12').glob('0.12_J *.ipynb'));exec(''.join(json.loads(nb.read_bytes())['cells'][2]['source']))
js,bank=make_graphs(tok);ref={x['id']:x for x in js}
words=[]
for t in range(256,18000):
 x=tok.decode([t],clean_up_tokenization_spaces=False)
 if re.fullmatch(r' [a-z]{3,7}',x) and tok.encode(x,add_special_tokens=False)==[t]:words.append(t)
random.Random(BANK_SEED).shuffle(words);train_out=set(words[320:384]);train_mid=set(words[256:320]);train_in=set(words[192:256])

source=Path('results/sft_0.13_E');origin=source/'answer';dest=source/'middle_errors_805b8f87.json'
meta={}
for uid,row in ref.items():
    if row['size']!=64 or row['hops']!=2:continue
    text=tok.decode(row['ids']);edges=dict(re.findall(r'^([a-z]+) -> ([a-z]+)$',text,flags=re.M));assert len(edges)==64
    src=re.search(r'Follow exactly 2 links from ([a-z]+)\.',text)[1];mid=edges[src];target=edges[mid]
    ids=tok.encode(' '+mid,add_special_tokens=False);assert len(ids)==1 and tok.decode([row['target']]).strip()==target
    meta[uid]=(src,mid,target,ids[0],set(edges))
def describe(items):
    counts=collections.Counter();disagreements=collections.Counter();document=[]
    for x in items:
        if x['id'] not in meta:continue
        uid=x['id'];src,mid,word,mid_id,keys=meta[uid];pred_id=x['open_guess'];pred=tok.decode([pred_id]).strip()
        label=('endpoint' if pred_id==x['target'] else 'actual_middle' if pred_id==mid_id else 'actual_source' if pred==src else 'other_source_or_middle_in_graph' if pred in keys else 'train_output_bank' if pred_id in train_out else 'other_training_node' if pred_id in (train_in|train_mid) else 'other')
        counts[label]+=1
        if x['closed_correct'] and not x['open_correct']:disagreements[label]+=1
        document.append(dict(id=uid,first=src,bridge=mid,answer=word,predicted=pred,category=label,closed_correct=x['closed_correct'],open_correct=x['open_correct']))
    assert len(document)==128
    return dict(all_counts=counts,closed_correct_open_wrong=disagreements,items=document)
arms=[('answer','all_lora'),('answer','plain'),('answer','square'),('mid','square'),('shuffled','square')];summary={}
with (source/'middle_errors.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while len(summary)<12:
        changed=False
        for objective,arm in arms:
            for seed in (0,1):
                member=f'{objective}_{arm}_s{seed}'
                if member in summary:continue
                f=source/objective/f'{arm}_s{seed}_e00f3ace_805b8f87.json'
                if not f.is_file():continue
                r=json.loads(f.read_bytes());assert r['j_manifest']=='9fe24aa0930db13906c8cfa1dd6fe7dd3dd4166a43c9059b9910063e6bccbedc' and r['row']==arm and r['objective']==objective and r['seed']==seed
                assert len(r['recall'])==512 and r['steps']==64
                out=describe(r['recall']);out['file']=str(f);out['source_sha']=hashlib.sha256(f.read_bytes()).hexdigest();summary[member]=out
                if r.get('recall_disabled'):summary['frozen_first_s'+str(seed)]={**describe(r['recall_disabled']),'file':str(f),'source_sha':out['source_sha']}
                changed=True;print(member,dict(out['all_counts']),dict(out['closed_correct_open_wrong']),flush=True)
        if changed:
            temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(dict(exploratory=True,subset='size=64,hops=2',rows=summary),allow_nan=False));temp.replace(dest)
        if len(summary)<12:time.sleep(16)
