"""Copy the two live 0.10_C repetition bests at one requested step; never modify a run directory."""
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
import torch

def signature(p):
    st=p.stat()
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns

def main():
    assert sys.platform=="linux" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    root=Path.cwd();step=int(os.environ.get("NB_SNAPSHOT_STEP","429"))
    assert step>0 and (root/"ckpt/0.10/0.10_C_tok6e8").is_dir()
    dest=root/f"ckpt/0.10/snap{step}/0.10_C";dest.mkdir(parents=True,exist_ok=True)
    with (dest/".qa_snapshot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for seed in (0,1):
            name=f"stack_nowin_plain_hs2-4-8_s{seed}"
            target=dest/(name+".pt"); run=root/"ckpt/0.10/0.10_C_tok6e8"/(name+".run")
            if target.is_file():
                assert json.loads((dest/(name+".json")).read_bytes())["step"]==step
                assert json.loads((dest/(name+".args.json")).read_bytes())["seed"]==seed
                print("already frozen",target,flush=True);continue
            assert shutil.disk_usage(dest).free>=60*2**30
            weights,meta=run/"best.pt",run/"best.json"
            ws,ms=signature(weights),signature(meta); raw=meta.read_bytes()
            assert json.loads(raw)["step"]==step and ws[3]<=ms[3],(name,json.loads(raw))
            with tempfile.TemporaryDirectory(dir=dest,prefix=".qa_freeze_") as td:
                d=Path(td);tmp=d/target.name;shutil.copyfile(weights,tmp)
                assert signature(weights)==ws and signature(meta)==ms and meta.read_bytes()==raw
                args=torch.load(run/"last.pt",map_location="cpu",weights_only=False,mmap=True)["args"]
                assert args["row"]=="stack_nowin_plain" and args["seed"]==seed and args["tag"]=="0.10_C" and Path(args["save"]).stem==name
                (d/(name+".json")).write_bytes(raw);(d/(name+".args.json")).write_text(json.dumps(args))
                assert signature(weights)==ws and signature(meta)==ms and tmp.stat().st_size==ws[2]
                for ext in (".args.json",".json",".pt"):
                    path=d/(name+ext)
                    # The .pt goes last and marks the immutable set complete for readers.
                    if (dest/path.name).exists():
                        assert (dest/path.name).read_bytes()==path.read_bytes()
                    else:os.link(path,dest/path.name)
                print("frozen",target,"step",step,"weight SHA256",hashlib.file_digest(tmp.open("rb"),"sha256").hexdigest(),flush=True)

if __name__=="__main__":main()
