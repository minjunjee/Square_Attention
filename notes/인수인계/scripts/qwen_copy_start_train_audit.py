"""Describe proposed answer onsets in saved train generations on the CPU."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
import pyarrow.parquet as pq

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
ROOT = Path.cwd()
parent = next(Path("code/0.15").glob("0.15_Lgate *.ipynb"))
assert hashlib.sha256(parent.read_bytes()).hexdigest() == "0cfcce32b5c1b9222d1f34d71ca1e394ecb1710a440d62ef97509ada525eeb5c"
src = "".join(json.loads(parent.read_bytes())["cells"][3]["source"])
start_info = {}
needle = '                EVIDENCE[x["id"]]=positions'
src = src.replace(needle, needle + '''
                valid=[]
                for j in positions:
                    a,b=encoding.offset_mapping[j]
                    while a<b and prompt[a].isspace():a+=1
                    if a<b and prompt[a].isalnum() and (a==start or not (prompt[a-1].isalnum() or prompt[a-1]=="_")):
                        valid.append(j)
                start_info[x["id"]]=valid''')
assert src.count('start_info[x["id"]]') == 1
exec(src[src.index("REPO_ID ="):src.index("def manifest")], globals())
snap = Path("/data/daehan/hf_home/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots") / REV
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
train = {r["id"]: r for r in make_data(tok, "train")}
assert len(train) == 256
summary = []
for i in (0, 1):
    path = Path(f"results/copy_gate_0.15_Lgate/all_lora_s{i}_e00f3ace_0cfcce32.train.partial.json")
    rows = json.loads(path.read_bytes())["items"]
    counts = {arm: Counter() for arm in ("one", "two", "scrambled")}
    for r in rows:
        x = train[r["id"]]
        all_ids = {x["prompt"][j] for j in EVIDENCE[x["id"]]}
        start_ids = {x["prompt"][j] for j in start_info[x["id"]]}
        for arm, c in counts.items():
            a, b = r["arms"][arm], r["arms"]["standard"]
            c["n"] += 1
            c["gold_any"] += x["answer"][0] in all_ids
            c["gold_start"] += x["answer"][0] in start_ids
            if a["first"] == b["first"]:
                continue
            c["changed"] += 1
            unsupported = a["first"] in all_ids and a["first"] not in start_ids
            c["changed_without_start"] += unsupported
            c["recovered"] += a["em"] > b["em"]
            c["lost"] += a["em"] < b["em"]
            c["recovered_without_start"] += unsupported and a["em"] > b["em"]
            c["lost_without_start"] += unsupported and a["em"] < b["em"]
    summary.append(dict(seed=i, counts=counts))
print(json.dumps(summary))
if all(r["counts"]["two"]["n"] == 256 for r in summary):
    dest = Path("results/copy_gate_0.15_Lgate/train_word_start_audit.json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2)+"\n")
    temp.replace(dest)
