"""CPU synthetic diagnostic. Only the server loads the pinned lexical embeddings."""
import hashlib
import json
import os
import re
from pathlib import Path
from random import Random

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

REV = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
SHA = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
ROOT = Path("/data/daehan/hf_home/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots") / REV
SLOTS = 63
DIM = 128
ROWS = ("direct", "resolve", "fifo", "delta")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def get_bank():
    weight = next(ROOT.glob("*.safetensors"))
    with weight.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    tok = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    words = []
    for t in range(256, 18000):
        w = tok.decode([t], clean_up_tokenization_spaces=False)
        if re.fullmatch(r" [a-z]{3,7}", w) and tok.encode(w, add_special_tokens=False) == [t]:
            words.append(t)
    Random(221109).shuffle(words)
    ids = words[:384]
    assert len(set(ids)) == 384
    with safe_open(str(weight), framework="pt", device="cpu") as source:
        emb_key, = [s for s in source.keys() if s.endswith("embed_tokens.weight")]
        table = source.get_slice(emb_key)
        emb = np.stack([table[i:i + 1].float().numpy()[0] for i in ids])
    rng = np.random.default_rng(1311185)
    proj = rng.standard_normal((emb.shape[1], DIM), dtype=np.float32)
    return unit(emb @ proj), hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def read_slots(key, value, live, q):
    scores = key @ unit(q)
    weights = np.exp(30 * (scores - scores[live].max())) * live
    return (weights @ value) / weights.sum()


def predict(bank, slots, events, query_ids):
    predictions = {}
    for kind in ROWS:
        key = np.zeros((SLOTS, DIM), np.float32)
        value = np.zeros_like(key)
        live = np.zeros(SLOTS, dtype=bool)
        matrix = np.zeros((DIM, DIM), np.float32)
        pointer = collisions = 0
        for src, dst in events:
            k, v = bank[src], bank[dst]
            if kind == "delta":
                matrix += np.outer(v - matrix @ k, k)
                continue
            first = slots[src]
            order = (np.arange(SLOTS) + first) % SLOTS
            matches = (key @ k > 0.999) & live
            empty = order[~live[order]]
            collisions += int(live[first] and not matches[first])
            if kind == "direct":
                slot = first
            elif kind == "fifo":
                slot = pointer
                pointer = (pointer + 1) % SLOTS
            elif matches.any():
                slot = matches.argmax()
            elif len(empty):
                slot = int(empty[0])
            else:
                slot = pointer
                pointer = (pointer + 1) % SLOTS
            key[slot], value[slot], live[slot] = k, v, True
        guesses = []
        for i, hops in query_ids:
            q = bank[i]
            for _ in range(hops):
                q = matrix @ q if kind == "delta" else read_slots(key, value, live, q)
            guesses.append(int((bank[128:192] @ q).argmax()) + 128)
        predictions[kind] = (guesses, collisions)
    return predictions


def evaluate(bank):
    # Independent addresses depend only on the key, including when it reappears.
    planes = np.random.default_rng(77301).normal(size=(DIM, 20)).astype(np.float32)
    bits = (bank @ planes > 0).astype(np.int64)
    slots = (bits @ (1 << np.arange(20))) % SLOTS
    groups = {}
    for count in (16, 64, 96, 128):
        for mode in (("base", "rewrite", "filler") if count == 64 else ("base",)):
            hits = {k: [] for k in ROWS}
            for graph in range(128):
                rng = np.random.default_rng(22281011 + 10000 * count + graph)
                n = count // 2
                src, mid, dst = (rng.choice(64, n, replace=False) + s for s in (0, 64, 128))
                order = rng.permutation(count)
                variants = {k: [] for k in ROWS}
                for variant in range(2):
                    target = dst.copy()
                    if variant:
                        target[[0, 1]] = target[[1, 0]]
                    # Rewrites must restore the new answer before or after other arbitrary facts.
                    inputs = np.concatenate([src, mid])
                    outputs = np.concatenate([mid, dst if mode == "rewrite" else target])
                    events = list(zip(inputs[order], outputs[order]))
                    if mode == "rewrite":
                        events.extend([(mid[0], target[0]), (mid[1], target[1])])
                    if mode == "filler":
                        events.extend(zip(range(192, 256), range(256, 320)))
                    q = [(mid[0], 1), (src[0], 2)]
                    ans = predict(bank, slots, events, q)
                    for k, (guess, coll) in ans.items():
                        variants[k].append([guess[0] == target[0], guess[1] == target[0], coll])
                for k in ROWS:
                    a, b = variants[k]
                    hits[k].append([int(a[0]) + int(b[0]), int(a[1]) + int(b[1]), int(a[1] and b[1]), (a[2] + b[2]) / 2])
            keyed = {}
            for k in ROWS:
                arr = np.asarray(hits[k])
                keyed[k] = dict(hop1_correct=int(arr[:, 0].sum()), hop2_correct=int(arr[:, 1].sum()),
                                hop_total=256, both=int(arr[:, 2].sum()), pairs=128,
                                hash_collisions_mean=float(arr[:, 3].mean()) if k != "delta" else None)
            a = np.asarray(hits["resolve"])[:, 2]
            for k in ("direct", "fifo", "delta"):
                b = np.asarray(hits[k])[:, 2]
                samples = np.random.default_rng(876).integers(0, len(a), (3000, len(a)))
                keyed["resolve_vs_" + k] = dict(wins=int(sum(a > b)), losses=int(sum(a < b)),
                                                  ci_pp=np.percentile((a-b)[samples].mean(1) * 100, [2.5, 97.5]).tolist())
            groups[str(count) + "_" + mode] = keyed
    return groups


if __name__ == "__main__":
    assert os.uname().nodename == "aiclass" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    bank, bank_sha = get_bank()
    result = dict(qwen_revision=REV, weight_sha=SHA, lexical_bank_sha=bank_sha, dims=DIM,
                  slots=SLOTS, graph_seed_base=22281011, independent_graphs=128,
                  caveat="Oracle fact boundaries and matched lexical key/value codes; not Qwen model outputs.",
                  groups=evaluate(bank))
    print(json.dumps(result, ensure_ascii=False, indent=2))
