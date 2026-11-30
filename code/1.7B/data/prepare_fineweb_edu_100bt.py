"""Build the FineWeb-Edu sample-100BT token stream for the Square_Attention large run (Llama-2 tokenizer, uint16).

Inputs (both pinned to a commit, so a rerun reads the same bytes)
  - Dataset HuggingFaceFW/fineweb-edu, config sample-100BT = the 140 parquet files sample/100BT/*.parquet
    (97,270,686 documents) at revision REVISION. A training file is downloaded whole, checked against its LFS sha256,
    tokenised and deleted; the validation rows are read over HTTP.
  - Tokenizer hf-internal-testing/llama-tokenizer (public copy of the Llama-2 tokenizer, 32,000 ids, as used by
    Gated DeltaNet and Titans) at revision TOKENIZER_REVISION, file tokenizer.json, run with the `tokenizers` library.

Which documents go where (fixed before any token is counted)
  The 140 files are sorted by name and numbered i = 0..139. Inside a file every 1,000-row row group holds documents of
  a single CommonCrawl dump, and neighbouring files hold the same dumps, so a contiguous run of files covers only a
  few crawl years (files 0-45 contain no 2016, 2019 or 2022 crawl at all). Files are therefore taken by stride 3:
    - training positions 0..46  = group A, files with i % 3 == 0, in a seeded random order (SEED);
    - training positions 47..92 = group B, files with i % 3 == 2, in a seeded random order (extension only);
    - validation: files with i % 3 == 1 (47 files); from each, the first 250 rows of the 4 row groups at positions
      floor((j + 0.5) * n_row_groups / 4), j = 0..3 (47 x 4 x 250 = 47,000 whole documents).
  Every row of a training file is used; its row groups are written in the seeded order
  default_rng([SEED, i]).permutation(n_row_groups), so the stream changes crawl about every million tokens.
  Validation files are never training files (asserted). A training document whose id or exact text (sha1 of the
  UTF-8 text) equals a validation document's is dropped and counted.
  The training stream is the concatenation of the shards in position order 0, 1, 2, ... (fixed by SEED, not by which
  machine finished first), so several machines can tokenise disjoint positions in parallel.

Format (as in the fla / flame recipe used by Gated DeltaNet)
  Each document is encoded with the tokenizer's own template, which puts BOS "<s>" (id 1) in front of it and adds no
  EOS (tokenizer_config: add_bos_token true, add_eos_token false); flame's varlen collator finds document boundaries
  from the positions of bos_token_id. So the stream is  1 d1 ... 1 d2 ... 1 d3 ...  Strings such as "<s>" or "</s>"
  that occur literally inside a text are encoded as plain text (encode_special_tokens = True), so id 1 occurs exactly
  once per document, at its start, and id 2 (EOS) never occurs. All outputs are flat little-endian uint16 arrays
  (vocabulary 32,000 < 65,536) to be read with numpy.memmap(path, dtype=np.uint16, mode="r").

Stages (--stage)
  smoke     tokenise --smoke row groups of the first training file over HTTP, write nothing, print rate and checks
  val       write val.bin, val_doc_keys.tsv ("id<TAB>sha1" per document, stream order) and val.json
  train     tokenise the training positions --positions (e.g. "0:20" or "20:27,40") into shards/pNNN_<file>.bin with a
            record shards/pNNN_<file>.json; needs val_doc_keys.tsv (for the dedup). Resumable per file: a shard is
            done iff its .json exists; partial .tmp files are redone.
  finalize  (on the training machine) verify val and the shards of positions [--from-pos, N), where N is the smallest
            position with at least --min-tokens tokens in [--from-pos, N); append them in order into --into (default
            train.bin; a new file per call, never rewritten), deleting each shard .bin once its bytes are verified in
            the stream; then write meta.json (atomically, last) with every stream file, every training file in order
            (rows, row groups, documents, tokens, byte range, sha256), the validation pieces, the tokenizer, the
            separator, the script sha256, times and the self-check results. The full training stream is the
            concatenation of meta.json["streams"] in order.
  package   (the portable deliverable) verify val and the shards of --positions 0:N in place (nothing is moved) and
            write meta.json (shards in stream order with tokens, documents, offsets, sha256; tokenizer name, revision
            and sha256; separator; dataset revision; script versions), README.md and SHA256SUMS (every file).
            With --tokenized-by <script> (the exact file the val/train stages ran, when it differs from this one)
            it checks that file's sha256 against the shard records, compares both files unit by unit (every
            top-level function, class, constant and statement, via ast) and refuses unless every unit that
            produces tokens is identical; both files are copied into provenance/ and the diff summary goes into
            meta.json and README.md.

Guards: before downloading a file the train stage waits (re-checking every minute) until the free space minus the
parquet size and the expected output stays at or above --min-free-frac of the filesystem size (statvfs f_blocks, the
"Size" column of df). With --max-temp it stops submitting work while the hottest /sys/class/thermal zone is at or above
that temperature and resumes 3 C below. It deletes only files it created (parquet downloads, temporary files, and shard
copies that are verified inside a stream file).

Final self-check (finalize): byte sizes equal 2 x token counts; every shard's sha256, BOS count (= documents), EOS
count (= 0) and largest id (< 32,000) recomputed from the stream file; decode round trips of documents re-read from
the pinned dataset over HTTP (5 shards and 2 validation pieces) plus the round trips recorded while tokenising;
validation and training files disjoint; the shard records agree with the position order.

Usage (CPU only)
  python prepare_fineweb_edu_100bt.py --stage smoke --smoke 64 --workers 16
  python prepare_fineweb_edu_100bt.py --stage val
  python prepare_fineweb_edu_100bt.py --stage train --positions 0:20 --workers 20
  python prepare_fineweb_edu_100bt.py --stage finalize --min-tokens 21e9
In a notebook cell: main(["--stage", "train", "--positions", "0:20"]).
"""
import argparse
import fcntl
import glob
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import shutil
import socket
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

# One thread per worker process: the parallelism is the worker count, nothing else.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")     # no hidden chunk cache next to the downloads
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-100BT"
SUBDIR = "sample/100BT"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"           # dataset commit, read 2026-11-29
N_FILES = 140
TOKENIZER = "hf-internal-testing/llama-tokenizer"
TOKENIZER_REVISION = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"  # tokenizer commit, read 2026-11-29
SEED = 20261129
STRIDE = 3
VAL_RG_PER_FILE = 4
VAL_ROWS_PER_RG = 250
RT_EVERY = 20             # round-trip check of 2 documents in every 20th row group while tokenising
BOS, EOS, VOCAB = 1, 2, 32000
DEFAULT_OUT = "/data/daehan/lm_data/hf-internal-testing__llama-tokenizer/fwedu100BT"
KST = timezone(timedelta(hours=9))
LITERAL_SPECIALS = ("<s>", "</s>", "<unk>")


# ----------------------------------------------------------------------------------------------- small helpers
def now_kst():
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")


def log(msg):
    print(f"[{now_kst()}] {msg}", flush=True)


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path, data):
    """Write to <path>.tmp, fsync, rename over <path>, fsync the folder."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode())


def disk_state(path):
    st = os.statvfs(str(path))
    return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize


def wait_for_disk(path, need, min_free_frac, what, poll=60):
    """Block until (free - need) >= min_free_frac * filesystem size; log every 10 minutes while waiting."""
    waited, last = False, 0.0
    while True:
        total, avail = disk_state(path)
        floor = min_free_frac * total
        if avail - need >= floor:
            if waited:
                log(f"disk ok for {what}: free {avail / 1e9:.1f} GB, need {need / 1e9:.1f} GB, floor {floor / 1e9:.1f} GB")
            return
        if time.time() - last >= 600:
            log(f"WAIT disk for {what}: free {avail / 1e9:.1f} GB - need {need / 1e9:.1f} GB < floor {floor / 1e9:.1f} GB "
                f"({min_free_frac:.0%} of {total / 1e9:.1f} GB); needs {(floor + need - avail) / 1e9:.1f} GB more; "
                f"rechecking every {poll} s")
            last = time.time()
        waited = True
        time.sleep(poll)


def hottest_zone():
    temps = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            temps.append(int(open(p).read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def wait_cool(max_temp):
    t = hottest_zone()
    if max_temp is None or t is None or t < max_temp:
        return
    log(f"THERMAL pause: hottest zone {t:.1f} C >= {max_temp} C")
    t0 = time.time()
    while True:
        time.sleep(5)
        t = hottest_zone()
        if t is not None and t <= max_temp - 3:
            log(f"THERMAL resume: hottest zone {t:.1f} C after {time.time() - t0:.0f} s")
            return


def hf_url(path_in_repo):
    """HfFileSystem path of a dataset file at the pinned revision (prefixed with hf:// for the workers)."""
    return f"hf://datasets/{DATASET}@{REVISION}/{path_in_repo}"


def open_remote_parquet(url, block_size=8 << 20):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fh = HfFileSystem().open(url[len("hf://"):], "rb", block_size=block_size)
    return pq.ParquetFile(fh), fh


def rg_order(file_index, n_rg):
    """Seeded order in which the row groups of a training file are written (all of them)."""
    return [int(x) for x in np.random.default_rng([SEED, file_index]).permutation(n_rg)]


def val_row_groups(n_rg):
    return sorted({int((j + 0.5) * n_rg / VAL_RG_PER_FILE) for j in range(VAL_RG_PER_FILE)})


def lfs_sha256(entry):
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict) and "sha256" in lfs:
        return lfs["sha256"]
    return getattr(lfs, "sha256", None)


def shard_stem(pos, f):
    return f"p{pos:03d}_{f['name']}"


# ----------------------------------------------------------------------------------------------- worker side
_W = {}


def _init_worker(tok_path):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    tok.encode_special_tokens = True          # literal "<s>" in a text stays text
    _W.clear()
    _W.update(tok=tok, pf_key=None, pf=None, fh=None, keys_path=None, val_ids=frozenset(), val_sha=frozenset())


def _parquet(path):
    import pyarrow.parquet as pq
    if _W["pf_key"] != path:
        if _W["fh"] is not None:
            _W["fh"].close()
        if path.startswith("hf://"):
            pf, fh = open_remote_parquet(path)
        else:
            fh = open(path, "rb")
            pf = pq.ParquetFile(fh)
        _W.update(pf_key=path, pf=pf, fh=fh)
    return _W["pf"]


def _load_keys(keys_path):
    if keys_path and _W["keys_path"] != keys_path:
        ids, shas = set(), set()
        with open(keys_path, encoding="utf-8") as f:
            for line in f:
                i, s = line.rstrip("\n").split("\t")
                ids.add(i)
                shas.add(s)
        _W.update(keys_path=keys_path, val_ids=frozenset(ids), val_sha=frozenset(shas))


def _tokenize_task(task):
    try:
        return _tokenize_inner(task)
    except Exception as e:      # add the location, keep the cause
        raise RuntimeError(f"row group {task['rg']} of {task['path']}: {type(e).__name__}: {e}\n"
                           f"{traceback.format_exc()}") from None


def _tokenize_inner(task):
    import pyarrow.compute as pc
    tok = _W["tok"]
    pf = _parquet(task["path"])
    tab = pf.read_row_group(task["rg"], columns=["text", "id", "token_count"])
    if task["nrows"] is not None:
        tab = tab.slice(0, task["nrows"])
    n_rows = tab.num_rows
    texts = tab.column("text").to_pylist()
    ids = tab.column("id").to_pylist()
    gpt2 = int(pc.sum(tab.column("token_count")).as_py() or 0)
    _load_keys(task["keys"])
    hashing = bool(task["keys"]) or task["want_keys"]
    keep_t, keep_id, keep_sha, skipped = [], [], [], []
    for r, (t, i) in enumerate(zip(texts, ids)):
        s = hashlib.sha1(t.encode("utf-8")).hexdigest() if hashing else None
        if task["keys"]:
            if i in _W["val_ids"]:
                skipped.append([task["rg"], r, "val_id"])
                continue
            if s in _W["val_sha"]:
                skipped.append([task["rg"], r, "val_text"])
                continue
        keep_t.append(t)
        keep_id.append(i)
        keep_sha.append(s)
    t0 = time.perf_counter()
    encs = tok.encode_batch(keep_t, add_special_tokens=True)
    n_docs = len(encs)
    lens = np.fromiter((len(e.ids) for e in encs), dtype=np.int64, count=n_docs)
    total = int(lens.sum())
    arr = np.fromiter(itertools.chain.from_iterable(e.ids for e in encs), dtype=np.int64, count=total)
    t_tok = time.perf_counter() - t0
    starts = np.zeros(n_docs, dtype=np.int64)
    if n_docs > 1:
        np.cumsum(lens[:-1], out=starts[1:])
    # Format checks on every row group: ids in range, BOS once per document at its start, no EOS.
    if total:
        assert int(arr.min()) >= 0 and int(arr.max()) < VOCAB, "token id out of range"
    assert (lens >= 1).all() and (arr[starts] == BOS).all(), "a document does not start with BOS"
    assert int(np.count_nonzero(arr == BOS)) == n_docs, "BOS inside a document"
    assert int(np.count_nonzero(arr == EOS)) == 0, "EOS in the stream"
    literal = sum(1 for t in keep_t if any(s in t for s in LITERAL_SPECIALS))
    rt_checked, rt_bad = 0, []
    if task["rt"] and n_docs:
        for k in sorted({0, n_docs // 2, n_docs - 1})[: max(1, task["rt"])]:
            dec = tok.decode(arr[starts[k] + 1: starts[k] + lens[k]].tolist())     # without the leading BOS
            rt_checked += 1
            if dec != keep_t[k]:
                j = next((p for p, (a, b) in enumerate(zip(dec, keep_t[k])) if a != b), min(len(dec), len(keep_t[k])))
                rt_bad.append({"rg": task["rg"], "doc": k, "id": keep_id[k], "len_text": len(keep_t[k]),
                               "len_decoded": len(dec), "first_diff": j,
                               "text_near": keep_t[k][max(0, j - 20): j + 20], "decoded_near": dec[max(0, j - 20): j + 20],
                               "text_has_U2581": "▁" in keep_t[k]})
    out = {"rg": task["rg"], "rows": n_rows, "docs": n_docs, "tokens": total, "gpt2_tokens": gpt2,
           "skipped": skipped, "literal_special_docs": literal, "t_tok": t_tok,
           "rt_checked": rt_checked, "rt_bad": rt_bad, "arr": arr.astype(np.uint16)}
    if task["want_keys"]:
        out["keys"] = list(zip(keep_id, keep_sha))
    return out


# ----------------------------------------------------------------------------------------------- main side
def get_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok_path = hf_hub_download(TOKENIZER, "tokenizer.json", revision=TOKENIZER_REVISION)
    cfg_path = hf_hub_download(TOKENIZER, "tokenizer_config.json", revision=TOKENIZER_REVISION)
    cfg = json.load(open(cfg_path))
    tok = Tokenizer.from_file(tok_path)
    bos, eos, vocab = tok.token_to_id("<s>"), tok.token_to_id("</s>"), tok.get_vocab_size()
    assert (vocab, bos, eos) == (VOCAB, BOS, EOS), (vocab, bos, eos)
    assert tok.token_to_id("▁the") == 278, "not the Llama-2 vocabulary"
    assert cfg.get("add_bos_token", True) is True and cfg.get("add_eos_token", False) is False, cfg
    probe = tok.encode("Hello world", add_special_tokens=True).ids
    assert probe[0] == bos and eos not in probe, probe       # the template adds BOS only
    assert hasattr(tok, "encode_special_tokens"), "tokenizers too old for encode_special_tokens"
    tok.encode_special_tokens = True
    assert tok.encode("a <s> b </s>", add_special_tokens=True).ids.count(bos) == 1
    info = {"name": TOKENIZER, "revision": TOKENIZER_REVISION, "file": "tokenizer.json",
            "tokenizer_json_sha256": sha256_file(tok_path), "tokenizer_config_sha256": sha256_file(cfg_path),
            "add_bos_token": cfg.get("add_bos_token"), "add_eos_token": cfg.get("add_eos_token"),
            "vocab_size": vocab, "bos_id": bos, "eos_id": eos, "encode_special_tokens": True,
            "probe_Hello_world": probe}
    return tok, tok_path, info


def list_files():
    from huggingface_hub import HfApi
    entries = [e for e in HfApi().list_repo_tree(DATASET, path_in_repo=SUBDIR, repo_type="dataset", revision=REVISION)
               if e.path.endswith(".parquet")]
    entries.sort(key=lambda e: e.path)
    files = [{"index": i, "path": e.path, "name": Path(e.path).stem, "size": int(e.size), "sha256": lfs_sha256(e)}
             for i, e in enumerate(entries)]
    assert len(files) == N_FILES, f"expected {N_FILES} parquet files, found {len(files)}"
    assert all(f["sha256"] for f in files), "missing LFS sha256"
    return files


def select(files):
    """Training sequence (position -> file) and validation files, fixed by SEED."""
    rng = np.random.default_rng(SEED)
    group_a = [f for f in files if f["index"] % STRIDE == 0]
    group_b = [f for f in files if f["index"] % STRIDE == 2]
    val_files = [f for f in files if f["index"] % STRIDE == 1]
    train_seq = [dict(group_a[i], group="A") for i in rng.permutation(len(group_a))] + \
                [dict(group_b[i], group="B") for i in rng.permutation(len(group_b))]
    assert not {f["path"] for f in val_files} & {f["path"] for f in train_seq}, "validation and training files overlap"
    assert len({f["path"] for f in train_seq}) == len(train_seq)
    return train_seq, val_files


def parse_positions(spec, n):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            a, b = part.split(":")
            out += list(range(int(a or 0), int(b) if b else n))
        elif part:
            out.append(int(part))
    assert out and all(0 <= p < n for p in out) and len(set(out)) == len(out), f"bad --positions {spec}"
    return out


def run_tasks(pool, tasks, label, window, max_temp=None, every=60.0):
    """Submit at most `window` tasks at a time (checking the temperature before each), yield results in task order."""
    t0 = last = time.time()
    tokens = 0
    it = iter(tasks)
    q = deque()

    def submit():
        t = next(it, None)
        if t is None:
            return False
        wait_cool(max_temp)
        q.append(pool.apply_async(_tokenize_task, (t,)))
        return True

    for _ in range(window):
        if not submit():
            break
    j = 0
    while q:
        res = q.popleft().get()
        submit()
        tokens += res["tokens"]
        j += 1
        now = time.time()
        if now - last >= every:
            log(f"  {label}: row group {j}/{len(tasks)}, {tokens / 1e6:.1f}M tokens, "
                f"{tokens / max(now - t0, 1e-9) / 1e6:.2f}M tok/s")
            last = now
        yield res


def stage_smoke(pool, train_seq, args):
    """Tokenise row groups of the first training file over HTTP; write nothing; print the rate and checks."""
    f = train_seq[0]
    pf, fh = open_remote_parquet(hf_url(f["path"]), block_size=1 << 20)
    md = pf.metadata
    fh.close()
    order = rg_order(f["index"], md.num_row_groups)[: args.smoke]
    tasks = [{"path": hf_url(f["path"]), "rg": rg, "nrows": None, "keys": None, "rt": 3, "want_keys": False}
             for rg in order]
    log(f"SMOKE: {len(tasks)} of {md.num_row_groups} row groups of {f['path']} ({md.num_rows} rows), "
        f"{args.workers} workers, over HTTP, nothing written")
    t0 = time.time()
    agg = {"rows": 0, "docs": 0, "tokens": 0, "gpt2_tokens": 0, "t_tok": 0.0, "rt_checked": 0, "literal": 0}
    bad = []
    for j, r in enumerate(run_tasks(pool, tasks, "smoke", 2 * args.workers, args.max_temp, every=15)):
        for k in ("rows", "docs", "tokens", "gpt2_tokens", "t_tok", "rt_checked"):
            agg[k] += r[k]
        agg["literal"] += r["literal_special_docs"]
        bad += r["rt_bad"]
    el = time.time() - t0
    tok_per_byte = agg["tokens"] / (agg["rows"] / md.num_rows * f["size"])
    a_bytes = sum(x["size"] for x in train_seq if x["group"] == "A")
    per_worker = agg["tokens"] / agg["t_tok"]
    log(f"SMOKE RESULT: rows {agg['rows']}, docs {agg['docs']}, tokens {agg['tokens']}, tokens/doc "
        f"{agg['tokens'] / max(agg['docs'], 1):.1f}, Llama-2/GPT-2 token ratio {agg['tokens'] / max(agg['gpt2_tokens'], 1):.4f} "
        f"(BOS included), docs with literal special strings {agg['literal']}")
    log(f"SMOKE RESULT: round trips {agg['rt_checked']} checked, {len(bad)} mismatched {bad[:2]}")
    log(f"SMOKE RESULT: wall {agg['tokens'] / el / 1e6:.2f}M tok/s with {args.workers} workers (HTTP reads included); "
        f"tokenizer-only {per_worker / 1e6:.3f}M tok/s per worker -> {per_worker * args.workers / 1e6:.2f}M tok/s bound")
    log(f"SMOKE RESULT: {tok_per_byte:.4f} tokens per parquet byte -> group A (47 files, {a_bytes / 1e9:.1f} GB parquet) "
        f"~ {tok_per_byte * a_bytes / 1e9:.2f}B tokens = {2 * tok_per_byte * a_bytes / 1e9:.1f} GB uint16")


class Prefetch(threading.Thread):
    def __init__(self, fn, *a):
        super().__init__(daemon=True)
        self.fn, self.a, self.result, self.error = fn, a, None, None
        self.start()

    def run(self):
        try:
            self.result = self.fn(*self.a)
        except BaseException as e:   # surfaced in the main thread
            self.error = e

    def get(self):
        self.join()
        if self.error is not None:
            raise self.error
        return self.result


def stage_val(pool, val_files, out, args):
    if (out / "val.json").exists():
        log("validation already built")
        return
    wait_for_disk(out, 0.3e9, args.min_free_frac, "validation slice")
    pieces = []
    for vf in val_files:
        pf, fh = open_remote_parquet(hf_url(vf["path"]), block_size=1 << 20)
        md = pf.metadata
        fh.close()
        row0 = np.concatenate([[0], np.cumsum([md.row_group(k).num_rows for k in range(md.num_row_groups)])])
        for rg in val_row_groups(md.num_row_groups):
            n = min(VAL_ROWS_PER_RG, md.row_group(rg).num_rows)
            pieces.append({"file": vf["path"], "index": vf["index"], "parquet_sha256": vf["sha256"], "row_group": rg,
                           "row_start": int(row0[rg]), "row_end": int(row0[rg] + n)})
    log(f"validation: {len(pieces)} pieces from {len(val_files)} files, read over HTTP")
    tasks = [{"path": hf_url(p["file"]), "rg": p["row_group"], "nrows": p["row_end"] - p["row_start"], "keys": None,
              "rt": 2, "want_keys": True} for p in pieces]
    tmp = out / "val.bin.tmp"
    h = hashlib.sha256()
    keys, n_tok, rt_checked, rt_bad, literal = [], 0, 0, [], 0
    with open(tmp, "wb") as fo:
        for p, r in zip(pieces, run_tasks(pool, tasks, "validation", 2 * args.workers, args.max_temp)):
            assert r["rows"] == r["docs"] == p["row_end"] - p["row_start"]
            b = r["arr"].tobytes()
            fo.write(b)
            h.update(b)
            p.update(token_start=n_tok, tokens=r["tokens"], docs=r["docs"])
            n_tok += r["tokens"]
            keys += r["keys"]
            rt_checked += r["rt_checked"]
            rt_bad += r["rt_bad"]
            literal += r["literal_special_docs"]
        fo.flush()
        os.fsync(fo.fileno())
    assert len({k[0] for k in keys}) == len(keys), "duplicate id inside the validation slice"
    atomic_write_bytes(out / "val_doc_keys.tsv", "".join(f"{i}\t{s}\n" for i, s in keys).encode("utf-8"))
    os.replace(tmp, out / "val.bin")
    fsync_dir(out)
    val = {"file": "val.bin", "tokens": n_tok, "documents": len(keys), "sha256": h.hexdigest(),
           "keys_file": "val_doc_keys.tsv", "keys_sha256": sha256_file(out / "val_doc_keys.tsv"),
           "distinct_texts": len({k[1] for k in keys}), "literal_special_docs": literal,
           "roundtrip_checked": rt_checked, "roundtrip_bad": rt_bad, "pieces": pieces,
           "host": socket.gethostname(), "script_sha256": script_sha256()[0], "finished": now_kst()}
    atomic_write_json(out / "val.json", val)
    log(f"validation done: {len(keys)} documents, {n_tok} tokens, sha256 {h.hexdigest()}, "
        f"round trips {rt_checked} checked / {len(rt_bad)} mismatched")


def stage_train(pool, train_seq, out, args):
    keys_path = out / "val_doc_keys.tsv"
    val = json.load(open(out / "val.json"))
    assert sha256_file(keys_path) == val["keys_sha256"], "val_doc_keys.tsv differs from val.json"
    shards, work = out / "shards", out / "work"
    shards.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    mine = parse_positions(args.positions, len(train_seq))
    todo = [p for p in mine if not (shards / f"{shard_stem(p, train_seq[p])}.json").exists()]
    log(f"train: positions {args.positions} = {len(mine)} files, {len(mine) - len(todo)} already done, "
        f"{len(todo)} to do: {todo}")
    ratio = {"v": 0.80}          # output bytes per parquet byte; replaced by the measured value (+5 %)

    def download(f, extra_need):
        wait_for_disk(out, f["size"] * (1 + ratio["v"]) + extra_need, args.min_free_frac, f["path"])
        for attempt in range(1, 7):
            try:
                from huggingface_hub import hf_hub_download
                t0 = time.time()
                p = Path(hf_hub_download(DATASET, f["path"], repo_type="dataset", revision=REVISION,
                                         local_dir=str(work / "dl")))
                if p.stat().st_size != f["size"] or sha256_file(p) != f["sha256"]:
                    p.unlink()
                    raise IOError("size or sha256 differs from the LFS record")
                log(f"downloaded {f['path']} ({f['size'] / 1e9:.2f} GB, sha256 ok) in {time.time() - t0:.0f} s "
                    f"({f['size'] / max(time.time() - t0, 1e-9) / 1e6:.0f} MB/s)")
                return p
            except Exception as e:
                log(f"download {f['path']} attempt {attempt} failed: {type(e).__name__}: {e}")
                if attempt == 6:
                    raise
                time.sleep(30 * attempt)

    run_t0, run_tok = time.time(), 0
    pre, pre_pos = None, None
    import pyarrow.parquet as pq
    def taken(p):   # done here, copied here from the other machine, or marked as done on the other machine
        st = shard_stem(p, train_seq[p])
        return (shards / f"{st}.json").exists() or (shards / f"{st}.elsewhere").exists()

    for k, pos in enumerate(todo):
        f = train_seq[pos]
        stem = shard_stem(pos, f)
        if taken(pos):
            if pre is not None and pre_pos == pos:      # prefetched, but the other machine finished it first
                p_ = pre.get()
                pre = None
                if p_ is not None and p_.exists():
                    p_.unlink()
            log(f"skip p{pos:03d} {f['name']}: done on the other machine")
            continue
        assert pre is None or pre_pos == pos
        path = pre.get() if pre is not None else download(f, 0)
        pre_pos = next((q for q in todo[k + 1:] if not taken(q)), None)
        pre = Prefetch(download, train_seq[pre_pos], f["size"] * ratio["v"]) if pre_pos is not None else None
        md = pq.ParquetFile(str(path)).metadata
        order = rg_order(f["index"], md.num_row_groups)
        tasks = [{"path": str(path), "rg": rg, "nrows": None, "keys": str(keys_path),
                  "rt": 2 if j % RT_EVERY == 0 else 0, "want_keys": False} for j, rg in enumerate(order)]
        t0 = time.time()
        h = hashlib.sha256()
        acc = {"rows": 0, "docs": 0, "tokens": 0, "gpt2_tokens": 0, "literal": 0, "rt_checked": 0, "t_tok": 0.0}
        skipped, rt_bad = [], []
        tmp = shards / f"{stem}.bin.tmp"
        with open(tmp, "wb") as fo:
            for r in run_tasks(pool, tasks, f"p{pos:03d} {f['name']}", 2 * args.workers, args.max_temp):
                b = r["arr"].tobytes()
                fo.write(b)
                h.update(b)
                for key in ("rows", "docs", "tokens", "gpt2_tokens", "rt_checked", "t_tok"):
                    acc[key] += r[key]
                acc["literal"] += r["literal_special_docs"]
                skipped += r["skipped"]
                rt_bad += r["rt_bad"]
            fo.flush()
            os.fsync(fo.fileno())
        assert acc["rows"] == md.num_rows and acc["docs"] + len(skipped) == md.num_rows, "row count mismatch"
        assert tmp.stat().st_size == 2 * acc["tokens"]
        os.replace(tmp, shards / f"{stem}.bin")
        fsync_dir(shards)
        rec = {"position": pos, "file": f["path"], "index": f["index"], "group": f["group"], "size": f["size"],
               "parquet_sha256": f["sha256"], "rows": md.num_rows, "row_groups": md.num_row_groups,
               "rg_order_seed": [SEED, f["index"]], "rg_order": order, "docs": acc["docs"], "tokens": acc["tokens"],
               "gpt2_tokens_of_all_rows": acc["gpt2_tokens"], "bytes": 2 * acc["tokens"], "sha256": h.hexdigest(),
               "skipped": skipped, "skipped_counts": {"val_id": sum(s[2] == "val_id" for s in skipped),
                                                      "val_text": sum(s[2] == "val_text" for s in skipped)},
               "literal_special_docs": acc["literal"], "roundtrip_checked": acc["rt_checked"],
               "roundtrip_bad": rt_bad, "seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
               "workers": args.workers, "script_sha256": script_sha256()[0], "val_keys_sha256": val["keys_sha256"],
               "finished": now_kst()}
        atomic_write_json(shards / f"{stem}.json", rec)
        path.unlink()                       # the parquet file is no longer needed once its shard is committed
        ratio["v"] = max(ratio["v"], 1.05 * 2 * acc["tokens"] / f["size"])
        run_tok += acc["tokens"]
        el = time.time() - run_t0
        rate = run_tok / max(el, 1e-9)
        left = sum(train_seq[p]["size"] for p in todo[k + 1:]) * ratio["v"] / 2
        log(f"done {k + 1}/{len(todo)} p{pos:03d} {f['name']}: {md.num_rows} rows, {acc['docs']} docs, "
            f"{acc['tokens'] / 1e6:.1f}M tokens in {time.time() - t0:.0f} s ({acc['tokens'] / (time.time() - t0) / 1e6:.2f}M "
            f"tok/s; tokenizer {acc['tokens'] / max(acc['t_tok'], 1e-9) / 1e6:.3f}M/s per worker), dropped {len(skipped)}, "
            f"round trips {acc['rt_checked']}/{len(rt_bad)} bad | this run {run_tok / 1e9:.3f}B tokens, {rate / 1e6:.2f}M "
            f"tok/s, ~{left / 1e9:.2f}B left, ETA "
            f"{(datetime.now(KST) + timedelta(seconds=left / max(rate, 1))).strftime('%m-%d %H:%M KST')}")
    shutil.rmtree(work, ignore_errors=True)
    log(f"TRAIN STAGE DONE: positions {args.positions}")


def docs_at(m, start, end, k):
    """First k documents of m[start:end] (split at BOS), as id lists."""
    L = 1 << 18
    while True:
        seg = np.asarray(m[start: min(start + L, end)])
        pos = np.flatnonzero(seg == BOS)
        if len(pos) > k or start + L >= end:
            pos = list(pos[: k + 1]) + ([len(seg)] if len(pos) <= k else [])
            return [seg[pos[i]: pos[i + 1]].tolist() for i in range(min(k, len(pos) - 1))]
        L *= 4


def check_array(a, rec, label):
    """sha256, BOS count, EOS count and id range of one shard's tokens."""
    h, nb, ne, mx = hashlib.sha256(), 0, 0, 0
    chunk = 1 << 27
    for s in range(0, len(a), chunk):
        c = np.asarray(a[s: s + chunk])
        h.update(c.view(np.uint8))
        nb += int(np.count_nonzero(c == BOS))
        ne += int(np.count_nonzero(c == EOS))
        mx = max(mx, int(c.max()) if len(c) else 0)
    assert len(a) == rec["tokens"], f"{label}: {len(a)} tokens, record says {rec['tokens']}"
    assert h.hexdigest() == rec["sha256"], f"{label}: sha256 differs from its record"
    assert nb == rec["docs"] and (len(a) == 0 or int(a[0]) == BOS), f"{label}: BOS count {nb} != documents {rec['docs']}"
    assert ne == 0 and mx < VOCAB, f"{label}: EOS or out-of-range id"
    return h


def stage_finalize(train_seq, val_files, out, tok, tok_info, files, args):
    """Verify, append shards [from_pos, N) into a new stream file, write meta.json."""
    t_start = time.time()
    shards = out / "shards"
    meta_path = out / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else None
    streams = meta["streams"] if meta else []
    from_pos = streams[-1]["pos_end"] if streams else 0
    if args.from_pos is not None:
        assert args.from_pos == from_pos, f"--from-pos {args.from_pos} but the streams end at {from_pos}"
    into = out / args.into
    assert not into.exists() and not any(s["file"] == args.into for s in streams), \
        f"{into} already exists (stream files are never rewritten; use a new --into)"
    # ---- validation
    val = json.load(open(out / "val.json"))
    vm = np.memmap(out / "val.bin", dtype=np.uint16, mode="r")
    assert len(vm) == val["tokens"] and sha256_file(out / "val.bin") == val["sha256"], "val.bin differs from val.json"
    assert int(np.count_nonzero(vm == BOS)) == val["documents"] and int(np.count_nonzero(vm == EOS)) == 0
    assert int(vm.max()) < VOCAB and int(vm[0]) == BOS
    assert sha256_file(out / "val_doc_keys.tsv") == val["keys_sha256"]
    vfiles = {p["file"] for p in val["pieces"]}
    assert vfiles == {f["path"] for f in val_files}, "validation pieces are not the selected validation files"
    # ---- which shards
    recs, total, pos = [], 0, from_pos
    while total < args.min_tokens:
        assert pos < len(train_seq), f"all positions used, only {total} tokens"
        f = train_seq[pos]
        jp = shards / f"{shard_stem(pos, f)}.json"
        if not jp.exists():
            raise SystemExit(f"shard p{pos:03d} ({f['path']}) is not done yet; have {total / 1e9:.3f}B tokens of "
                             f"{args.min_tokens / 1e9:.1f}B from position {from_pos}")
        rec = json.load(open(jp))
        assert rec["position"] == pos and rec["file"] == f["path"] and rec["parquet_sha256"] == f["sha256"]
        assert rec["val_keys_sha256"] == val["keys_sha256"], f"p{pos:03d} was deduplicated with other validation keys"
        assert rec["file"] not in vfiles
        assert rec["rg_order"] == rg_order(f["index"], rec["row_groups"])
        recs.append(rec)
        total += rec["tokens"]
        pos += 1
    log(f"finalize: positions {from_pos}..{pos - 1} ({len(recs)} files, {total / 1e9:.3f}B tokens) into {into.name}")
    # ---- append the verified shards into the stream file (resumable: .partial + recorded offsets)
    part = out / f"{args.into}.partial"
    state_path = out / f"{args.into}.assemble.json"
    state = json.load(open(state_path)) if state_path.exists() else {"done": []}
    if not part.exists():
        assert not state["done"], "assemble state without its .partial file"
        part.touch()
    committed = sum(r["bytes"] for r in recs[: len(state["done"])])
    assert state["done"] == [r["position"] for r in recs[: len(state["done"])]]
    if part.stat().st_size > committed:
        os.truncate(part, committed)
    assert part.stat().st_size == committed
    for r in recs[len(state["done"]):]:
        sb = shards / f"{shard_stem(r['position'], train_seq[r['position']])}.bin"
        check_array(np.memmap(sb, dtype=np.uint16, mode="r"), r, sb.name)
        with open(part, "r+b") as fo, open(sb, "rb") as fi:
            fo.seek(committed)
            shutil.copyfileobj(fi, fo, 64 << 20)
            fo.flush()
            os.fsync(fo.fileno())
        committed += r["bytes"]
        assert part.stat().st_size == committed
        state["done"].append(r["position"])
        atomic_write_json(state_path, state)
        sb.unlink()                         # its bytes are now in the stream file (re-verified below)
        log(f"  appended p{r['position']:03d} {Path(r['file']).stem} ({r['tokens'] / 1e6:.1f}M tokens)")
    # ---- re-read the whole stream file
    mm = np.memmap(part, dtype=np.uint16, mode="r")
    whole, off = hashlib.sha256(), 0
    t0 = time.time()
    layout = []
    for r in recs:
        n = r["tokens"]
        seg = mm[off: off + n]
        check_array(seg, r, f"{into.name}[p{r['position']:03d}]")
        whole.update(np.asarray(seg).view(np.uint8))
        layout.append(dict({k: v for k, v in r.items() if k not in ("rg_order",)}, token_start=off, token_end=off + n,
                           rg_order=r["rg_order"]))
        off += n
    assert off == len(mm)
    stream_sha = whole.hexdigest()
    log(f"  {into.name}: {off} tokens, sha256 {stream_sha}, re-read in {time.time() - t0:.0f} s")
    # ---- decode round trips against the pinned dataset (re-read over HTTP)
    checks = []
    pick = sorted({0, len(recs) - 1} | {int(x) for x in np.random.default_rng(SEED + from_pos).choice(
        len(recs), min(3, len(recs)), replace=False)})
    for idx in pick:
        r, lay = recs[idx], layout[idx]
        rg = r["rg_order"][0]
        pf, fh = open_remote_parquet(hf_url(r["file"]), block_size=4 << 20)
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        fh.close()
        drop = {row for (g, row, _) in r["skipped"] if g == rg}
        texts = [t for row, t in enumerate(texts) if row not in drop][:3]
        got = docs_at(mm, lay["token_start"], lay["token_end"], len(texts))
        for t, ids in zip(texts, got):
            checks.append({"where": f"{into.name} p{r['position']:03d} rg {rg}",
                           "equal": ids[0] == BOS and tok.decode(ids[1:]) == t})
    for p in (val["pieces"][0], val["pieces"][-1]):
        pf, fh = open_remote_parquet(hf_url(p["file"]), block_size=4 << 20)
        texts = pf.read_row_group(p["row_group"], columns=["text"]).column("text").to_pylist()[:3]
        fh.close()
        got = docs_at(vm, p["token_start"], p["token_start"] + p["tokens"], len(texts))
        for t, ids in zip(texts, got):
            checks.append({"where": f"val {p['file']} rg {p['row_group']}",
                           "equal": ids[0] == BOS and tok.decode(ids[1:]) == t})
    rt_c = sum(r["roundtrip_checked"] for r in recs) + val["roundtrip_checked"]
    rt_b = [b for r in recs for b in r["roundtrip_bad"]] + val["roundtrip_bad"]
    explained = sum(b["text_has_U2581"] for b in rt_b)
    all_train = {r["file"] for s in streams for r in s["files"]} | {r["file"] for r in recs}
    check = {"roundtrip_reread": {"checked": len(checks), "equal": sum(c["equal"] for c in checks),
                                  "unequal": [c["where"] for c in checks if not c["equal"]]},
             "roundtrip_while_tokenising": {"checked": rt_c, "unequal": len(rt_b), "unequal_with_U2581_in_text": explained},
             "overlap": {"val_files": len(vfiles), "train_files": len(all_train), "shared_files": len(vfiles & all_train),
                         "train_docs_dropped_same_id_as_val": sum(r["skipped_counts"]["val_id"] for r in recs),
                         "train_docs_dropped_same_text_as_val": sum(r["skipped_counts"]["val_text"] for r in recs)},
             "val": {"tokens": val["tokens"], "documents": val["documents"], "sha256_rechecked": True},
             "stream_rechecked": {"file": into.name, "tokens": off, "sha256": stream_sha}}
    assert not vfiles & all_train
    assert check["roundtrip_reread"]["equal"] == len(checks), check["roundtrip_reread"]
    assert len(rt_b) - explained <= 0.01 * rt_c, f"{len(rt_b) - explained} unexplained round-trip mismatches of {rt_c}"
    check["passed"] = True
    check["time"] = now_kst()
    os.replace(part, into)
    fsync_dir(out)
    state_path.unlink()
    sha, spath = script_sha256()
    streams = streams + [{"file": into.name, "pos_start": from_pos, "pos_end": pos, "tokens": off,
                          "documents": sum(r["docs"] for r in recs), "bytes": 2 * off, "sha256": stream_sha,
                          "files": layout, "self_check": check, "finished": now_kst()}]
    meta = {
        "dataset": DATASET, "config": CONFIG, "data_dir": SUBDIR, "revision": REVISION, "n_files_in_config": len(files),
        "selection": {"order": "files sorted by name, i = 0..139",
                      "train_positions": "0..46: files i % 3 == 0 in default_rng(seed) order; 47..92: files i % 3 == 2 "
                                         "in the next permutation of the same generator",
                      "validation": f"files i % 3 == 1; first {VAL_ROWS_PER_RG} rows of the {VAL_RG_PER_FILE} row groups at "
                                    f"floor((j + 0.5) * n_row_groups / {VAL_RG_PER_FILE}), j = 0..{VAL_RG_PER_FILE - 1}",
                      "row_group_order": "inside a training file: numpy default_rng([seed, i]).permutation(n_row_groups)",
                      "dedup_against_validation": "training documents with a validation id or the same sha1 of the "
                                                  "UTF-8 text are dropped (counted per file)",
                      "seed": SEED, "why": "each row group holds one crawl and neighbouring files the same crawls, so "
                                           "a contiguous run of files would cover only a few crawl years"},
        "tokenizer": tok_info,
        "separator": {"id": BOS, "token": "<s>", "where": "before every document", "eos_in_stream": False,
                      "why": "the Llama-2 tokenizer template adds BOS and no EOS (add_bos_token true, add_eos_token "
                             "false), as in fla/flame (Gated DeltaNet), whose varlen collator splits documents at "
                             "bos_token_id; literal special strings in texts are encoded as text, so id 1 marks "
                             "document starts only"},
        "dtype": "uint16", "byteorder": "little",
        "training_stream": "concatenation of streams[*].file in this order",
        "train_tokens_total": sum(s["tokens"] for s in streams),
        "streams": streams,
        "val": dict(val, file="val.bin"),
        "script": {"path": spath, "sha256": sha},
        "versions": versions(), "finalize_host": socket.gethostname(),
        "finalized": now_kst(), "finalize_seconds": round(time.time() - t_start, 1),
    }
    atomic_write_json(meta_path, meta)
    log(f"FINALIZE DONE: {into.name} = positions {from_pos}..{pos - 1}, {off} tokens; all streams "
        f"{meta['train_tokens_total']} tokens; val {val['tokens']} tokens; meta {meta_path}")


README_TEMPLATE = """# FineWeb-Edu sample-100BT, Llama-2 tokens (uint16 shards)

Built {finished} on {host} by `{script_path}` (sha256 `{script_sha}`).

## Contents

| | |
|---|---|
| source | `{dataset}`, config `{config}` (`{data_dir}/*.parquet`, 140 files), revision `{revision}` |
| tokenizer | `{tok_name}` (public copy of the Llama-2 tokenizer, 32,000 ids), revision `{tok_rev}`, `tokenizer.json` sha256 `{tok_sha}` |
| training | {n_shards} shards = training positions 0..{last_pos}, {train_tokens:,} tokens, {train_docs:,} documents, {train_gb:.1f} GB |
| validation | `val.bin`: {val_tokens:,} tokens, {val_docs:,} whole documents from 47 files never used for training |

## Format

Every `.bin` file is a flat little-endian **uint16** array of token ids (no header). Each document is
`1 t1 t2 ... tn`: BOS `<s>` (id 1) in front, as the Llama-2 tokenizer template and fla/flame (Gated DeltaNet) do,
and no EOS. Id 1 appears only at document starts (literal "<s>" strings inside texts were encoded as text), id 2
never appears. The training stream is the concatenation of the shards in the order of `meta.json["shards"]`
(position 0, 1, 2, ...; `token_start` gives each shard's offset in that stream).

```python
import json, numpy as np
meta = json.load(open("meta.json"))
shards = [np.memmap(s["path"], dtype=np.uint16, mode="r") for s in meta["shards"]]   # in stream order
val = np.memmap("val.bin", dtype=np.uint16, mode="r")
starts = np.flatnonzero(val == 1)              # document starts (BOS positions)
# e.g. random 4096-token windows: pick a shard with probability len/total, then an offset inside it
```

## Selection

The 140 parquet files are sorted by name and numbered i = 0..139. Each 1,000-row row group holds a single
CommonCrawl dump and neighbouring files hold the same dumps, so files are taken by stride instead of a
contiguous run: training uses files with i % 3 == 0 in a seeded order (seed {seed}), all rows, with the row
groups of each file in the seeded order `default_rng([seed, i]).permutation(n_row_groups)`; validation takes,
from each file with i % 3 == 1, the first 250 rows of the 4 row groups at floor((j + 0.5) * n_row_groups / 4),
j = 0..3 (exact files and row ranges: `meta.json["val"]["pieces"]`). Training documents whose id or exact text
(sha1) equals a validation document were dropped ({dropped:,} documents; per shard in `meta.json`).

## Check

`sha256sum -c SHA256SUMS` checks every file. `meta.json["self_check"]` holds the checks run at packaging
time: sha256, BOS count (= documents), EOS count (= 0) and id range of every shard; decode round trips against
the source text re-read from the pinned dataset revision; validation and training files disjoint.

## Provenance

{provenance}

## Rebuild

```
python {script_name} --stage val
python {script_name} --stage train --positions 0:{n_shards}
python {script_name} --stage package --positions 0:{n_shards}
```
"""


# Top-level units (functions, classes, constants, statements) that decide which tokens are written.
TOKENIZATION_UNITS = ["DATASET", "CONFIG", "SUBDIR", "REVISION", "N_FILES", "TOKENIZER", "TOKENIZER_REVISION", "SEED",
                      "STRIDE", "VAL_RG_PER_FILE", "VAL_ROWS_PER_RG", "RT_EVERY", "BOS,EOS,VOCAB",
                      "LITERAL_SPECIALS", "hf_url", "open_remote_parquet", "rg_order", "val_row_groups", "lfs_sha256",
                      "shard_stem", "_init_worker", "_parquet", "_load_keys", "_tokenize_task", "_tokenize_inner",
                      "get_tokenizer", "list_files", "select", "parse_positions", "run_tasks", "Prefetch", "stage_val",
                      "stage_train"]


def code_units(text):
    """{name: source} for every top-level statement; unnamed statements are keyed by a hash of their source."""
    import ast
    units = {}
    for node in ast.parse(text).body:
        src = ast.get_source_segment(text, node)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) \
                and all(isinstance(e, ast.Name) for e in node.targets[0].elts):
            name = ",".join(e.id for e in node.targets[0].elts)       # e.g. "BOS,EOS,VOCAB"
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            name = "__doc__"
        else:
            name = "stmt:" + hashlib.sha1(src.encode()).hexdigest()[:12]
        units[name] = src
    return units


def compare_scripts(old_text, new_text):
    old, new = code_units(old_text), code_units(new_text)
    changed = sorted(n for n in old.keys() & new.keys() if old[n] != new[n])
    added, removed = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
    stmts_old = sorted(n for n in old if n.startswith("stmt:"))
    return {"units_old": len(old), "units_new": len(new), "added": added, "removed": removed, "changed": changed,
            "tokenization_units": TOKENIZATION_UNITS,
            "tokenization_units_identical": all(n in old and n in new and old[n] == new[n] for n in TOKENIZATION_UNITS),
            "unnamed_statements_of_old_all_unchanged": all(n in new for n in stmts_old)}


def provenance_text(runs, comparison, rec_shas):
    lines = [f"- `{r['file']}` (sha256 `{r['sha256']}`): {', '.join(r['stages'])}" for r in runs]
    if len(rec_shas) > 1:
        lines += ["", "The `script_sha256` field of the shard records shows the script file on disk when each record "
                      "was written: " + "; ".join(f"`{s[:8]}` for positions {min(p)}..{max(p)} ({len(p)} shards)"
                                                  for s, p in rec_shas.items()) +
                      ". The file was replaced by repository syncs while the train process ran; the process kept "
                      "running the code it loaded at start (first version above)."]
    if comparison:
        lines += ["", f"The tokenization code is identical in both versions: all {len(comparison['tokenization_units'])} "
                      f"units that decide the tokens ({', '.join(comparison['tokenization_units'])}) and every unnamed "
                      f"top-level statement are unchanged (checked with ast at packaging time). Diff summary, "
                      f"{comparison['old_sha256'][:8]} -> {comparison['new_sha256'][:8]}: "
                      f"added {', '.join(comparison['added']) or 'none'}; changed {', '.join(comparison['changed']) or 'none'}; "
                      f"removed {', '.join(comparison['removed']) or 'none'}."]
    return "\n".join(lines)


def stage_package(train_seq, val_files, out, tok, tok_info, files, args):
    """Verify val and the shards of --positions (must be 0..N-1) in place; write meta.json, README.md, SHA256SUMS."""
    t_start = time.time()
    shards = out / "shards"
    poss = parse_positions(args.positions, len(train_seq))
    assert poss == list(range(len(poss))), "--positions must be 0..N-1 for a package"
    # ---- validation
    val = json.load(open(out / "val.json"))
    vm = np.memmap(out / "val.bin", dtype=np.uint16, mode="r")
    val_sha = sha256_file(out / "val.bin")
    assert len(vm) == val["tokens"] and val_sha == val["sha256"], "val.bin differs from val.json"
    assert int(np.count_nonzero(vm == BOS)) == val["documents"] and int(np.count_nonzero(vm == EOS)) == 0
    assert int(vm.max()) < VOCAB and int(vm[0]) == BOS
    assert sha256_file(out / "val_doc_keys.tsv") == val["keys_sha256"]
    vfiles = {p["file"] for p in val["pieces"]}
    assert vfiles == {f["path"] for f in val_files}, "validation pieces are not the selected validation files"
    # ---- shards, in position order
    recs, off, t0 = [], 0, time.time()
    for pos in poss:
        f = train_seq[pos]
        stem = shard_stem(pos, f)
        rec = json.load(open(shards / f"{stem}.json"))
        assert rec["position"] == pos and rec["file"] == f["path"] and rec["parquet_sha256"] == f["sha256"]
        assert rec["val_keys_sha256"] == val["keys_sha256"], f"p{pos:03d} was deduplicated with other validation keys"
        assert rec["file"] not in vfiles and rec["rg_order"] == rg_order(f["index"], rec["row_groups"])
        check_array(np.memmap(shards / f"{stem}.bin", dtype=np.uint16, mode="r"), rec, f"{stem}.bin")
        recs.append(dict(rec, path=f"shards/{stem}.bin", record=f"shards/{stem}.json", token_start=off,
                         token_end=off + rec["tokens"]))
        off += rec["tokens"]
    log(f"package: {len(recs)} shards verified ({off} tokens) in {time.time() - t0:.0f} s")
    # ---- decode round trips against the pinned dataset (re-read over HTTP)
    checks = []
    pick = sorted({0, len(recs) - 1} | {int(x) for x in np.random.default_rng(SEED + 7).choice(
        len(recs), min(3, len(recs)), replace=False)})
    for idx in pick:
        r = recs[idx]
        rg = r["rg_order"][0]
        pf, fh = open_remote_parquet(hf_url(r["file"]), block_size=4 << 20)
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        fh.close()
        drop = {row for (g, row, _) in r["skipped"] if g == rg}
        texts = [t for row, t in enumerate(texts) if row not in drop][:3]
        sm = np.memmap(out / r["path"], dtype=np.uint16, mode="r")
        for t, ids in zip(texts, docs_at(sm, 0, len(sm), len(texts))):
            checks.append({"where": f"{r['path']} rg {rg}", "equal": ids[0] == BOS and tok.decode(ids[1:]) == t})
    for p in (val["pieces"][0], val["pieces"][-1]):
        pf, fh = open_remote_parquet(hf_url(p["file"]), block_size=4 << 20)
        texts = pf.read_row_group(p["row_group"], columns=["text"]).column("text").to_pylist()[:3]
        fh.close()
        got = docs_at(vm, p["token_start"], p["token_start"] + p["tokens"], len(texts))
        for t, ids in zip(texts, got):
            checks.append({"where": f"val {p['file']} rg {p['row_group']}",
                           "equal": ids[0] == BOS and tok.decode(ids[1:]) == t})
    rt_c = sum(r["roundtrip_checked"] for r in recs) + val["roundtrip_checked"]
    rt_b = [b for r in recs for b in r["roundtrip_bad"]] + val["roundtrip_bad"]
    explained = sum(b["text_has_U2581"] for b in rt_b)
    tfiles = {r["file"] for r in recs}
    dropped = sum(r["skipped_counts"]["val_id"] + r["skipped_counts"]["val_text"] for r in recs)
    check = {"shards_rechecked": {"n": len(recs), "tokens": off, "what": "sha256, token count, BOS count = documents, "
                                  "EOS count = 0, max id < 32000, record matches the position order"},
             "roundtrip_reread": {"checked": len(checks), "equal": sum(c["equal"] for c in checks),
                                  "unequal": [c["where"] for c in checks if not c["equal"]]},
             "roundtrip_while_tokenising": {"checked": rt_c, "unequal": len(rt_b), "unequal_with_U2581_in_text": explained},
             "overlap": {"val_files": len(vfiles), "train_files": len(tfiles), "shared_files": len(vfiles & tfiles),
                         "train_docs_dropped_same_id_as_val": sum(r["skipped_counts"]["val_id"] for r in recs),
                         "train_docs_dropped_same_text_as_val": sum(r["skipped_counts"]["val_text"] for r in recs)},
             "val": {"tokens": val["tokens"], "documents": val["documents"], "sha256_rechecked": True}}
    assert not vfiles & tfiles
    assert check["roundtrip_reread"]["equal"] == len(checks), check["roundtrip_reread"]
    assert len(rt_b) - explained <= 0.01 * rt_c, f"{len(rt_b) - explained} unexplained round-trip mismatches of {rt_c}"
    check["passed"] = True
    check["time"] = now_kst()
    sha, spath = script_sha256()
    assert sha is not None, "run the package stage from the script file, not from a notebook cell"
    # ---- provenance: which script version ran which stage, and the tokenization code is the same
    prov = out / "provenance"
    prov.mkdir(exist_ok=True)
    # A record stores the sha256 that script_sha256() returned when it was written. Versions up to 7a1c035c re-read
    # the file at every record, so a record shows the file on disk at that moment, not necessarily the code that ran.
    rec_shas = {}
    for r in recs:
        rec_shas.setdefault(r["script_sha256"], []).append(r["position"])
    comparison = None
    copies = {sha: f"provenance/{Path(spath).stem}.{sha[:8]}.py"}
    if args.tokenized_by:              # the file the val and train processes were started from (their "start:" lines)
        old_path = Path(args.tokenized_by)
        old_sha = sha256_file(old_path)
        assert old_sha != sha and val.get("script_sha256") == old_sha and recs[0]["script_sha256"] == old_sha, \
            f"{old_path} (sha256 {old_sha}) is not the file the val and train stages started from"
        comparison = compare_scripts(old_path.read_text(encoding="utf-8"), Path(spath).read_text(encoding="utf-8"))
        assert comparison["tokenization_units_identical"] and comparison["unnamed_statements_of_old_all_unchanged"] \
            and not comparison["removed"], f"tokenization code differs: {comparison}"
        comparison["old_sha256"], comparison["new_sha256"] = old_sha, sha
        copies[old_sha] = f"provenance/{Path(spath).stem}.{old_sha[:8]}.py"
        shutil.copyfile(old_path, out / copies[old_sha])
        runs = [{"sha256": old_sha, "file": copies[old_sha],
                 "stages": ["val", f"train (all {len(recs)} shards; the processes loaded this file at start)"]},
                {"sha256": sha, "file": copies[sha], "stages": ["package"]}]
    else:
        assert set(rec_shas) == {sha} and val.get("script_sha256") == sha, \
            "shards were written by another script version; pass --tokenized-by"
        runs = [{"sha256": sha, "file": copies[sha], "stages": ["val", f"train (all {len(recs)} shards)", "package"]}]
    shutil.copyfile(spath, out / copies[sha])
    record_note = {"record_sha256_to_positions": rec_shas,
                   "explanation": "the script_sha256 field of a shard record is the sha256 of the script file on disk "
                                  "when the record was written (up to version 7a1c035c it was re-read at every "
                                  "record); repository syncs replaced the file while the train process was running, "
                                  "which kept running the code it had loaded at start"}
    meta = {
        "dataset": DATASET, "config": CONFIG, "data_dir": SUBDIR, "revision": REVISION, "n_files_in_config": len(files),
        "selection": {"order": "files sorted by name, i = 0..139",
                      "train_positions": "0..46: files i % 3 == 0 in numpy default_rng(seed).permutation order; "
                                         "this package holds positions 0..N-1",
                      "validation": f"files i % 3 == 1; first {VAL_ROWS_PER_RG} rows of the {VAL_RG_PER_FILE} row groups "
                                    f"at floor((j + 0.5) * n_row_groups / {VAL_RG_PER_FILE}), j = 0..{VAL_RG_PER_FILE - 1}",
                      "row_group_order": "inside a training file: numpy default_rng([seed, i]).permutation(n_row_groups)",
                      "dedup_against_validation": "training documents with a validation id or the same sha1 of the "
                                                  "UTF-8 text are dropped (counted per shard)",
                      "seed": SEED, "why": "each row group holds one crawl and neighbouring files the same crawls, so "
                                           "a contiguous run of files would cover only a few crawl years"},
        "tokenizer": tok_info,
        "separator": {"id": BOS, "token": "<s>", "where": "before every document", "eos_in_stream": False,
                      "why": "the Llama-2 tokenizer template adds BOS and no EOS (add_bos_token true, add_eos_token "
                             "false), as in fla/flame (Gated DeltaNet), whose varlen collator splits documents at "
                             "bos_token_id; literal special strings in texts are encoded as text, so id 1 marks "
                             "document starts only"},
        "dtype": "uint16", "byteorder": "little", "header": None,
        "training_stream": "concatenation of shards[*].path in this order",
        "train_tokens": off, "train_documents": sum(r["docs"] for r in recs), "n_shards": len(recs),
        "shards": recs,
        "val": dict(val, path="val.bin", keys_path="val_doc_keys.tsv"),
        "script": {"path": spath, "sha256": sha, "runs": runs, "comparison": comparison, "records": record_note,
                   "note": "shard and val records carry the sha256 of the script file that wrote them; "
                           "comparison lists every top-level unit added, removed or changed between the versions "
                           "and asserts that all tokenization units are identical"},
        "versions": versions(), "package_host": socket.gethostname(),
        "packaged": now_kst(), "package_seconds": round(time.time() - t_start, 1), "self_check": check,
    }
    atomic_write_json(out / "meta.json", meta)
    readme = README_TEMPLATE.format(
        finished=now_kst(), host=socket.gethostname(), script_path=spath, script_sha=sha, dataset=DATASET,
        config=CONFIG, data_dir=SUBDIR, revision=REVISION, tok_name=TOKENIZER, tok_rev=TOKENIZER_REVISION,
        tok_sha=tok_info["tokenizer_json_sha256"], n_shards=len(recs), last_pos=len(recs) - 1, train_tokens=off,
        train_docs=meta["train_documents"], train_gb=2 * off / 1e9, val_tokens=val["tokens"],
        val_docs=val["documents"], seed=SEED, dropped=dropped, script_name=Path(spath).name,
        provenance=provenance_text(runs, comparison, rec_shas))
    atomic_write_bytes(out / "README.md", readme.encode("utf-8"))
    sums = [(val_sha, "val.bin"), (val["keys_sha256"], "val_doc_keys.tsv"), (sha256_file(out / "val.json"), "val.json")]
    for r in recs:
        sums += [(r["sha256"], r["path"]), (sha256_file(out / r["record"]), r["record"])]
    sums += [(sha256_file(out / c), c) for c in sorted(set(copies.values()))]
    sums += [(sha256_file(out / "meta.json"), "meta.json"), (sha256_file(out / "README.md"), "README.md")]
    atomic_write_bytes(out / "SHA256SUMS", "".join(f"{h}  {p}\n" for h, p in sums).encode())
    log(f"PACKAGE DONE: {len(recs)} shards, {off} training tokens, {val['tokens']} validation tokens; "
        f"{out / 'meta.json'}, {out / 'SHA256SUMS'} ({len(sums)} files), {out / 'README.md'}; "
        f"{time.time() - t_start:.0f} s")


def versions():
    import huggingface_hub
    import pyarrow
    import tokenizers
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pyarrow.__version__,
            "tokenizers": tokenizers.__version__, "huggingface_hub": huggingface_hub.__version__}


_SCRIPT_SHA = []


def script_sha256():
    """(sha256, path) of this script as loaded: computed once at the first call (the start of main), so a later
    change of the file on disk does not change what the records say."""
    if not _SCRIPT_SHA:
        try:
            _SCRIPT_SHA.append((sha256_file(Path(__file__).resolve()), str(Path(__file__).resolve())))
        except NameError:    # pasted into a notebook cell
            _SCRIPT_SHA.append((None, "notebook cell"))
    return _SCRIPT_SHA[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["smoke", "val", "train", "finalize", "package"], required=True)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=16, help="tokeniser processes (one thread each)")
    ap.add_argument("--positions", default=None, help="train: training positions, e.g. 0:20 or 20:27,40")
    ap.add_argument("--min-tokens", type=float, default=21e9, help="finalize: minimum tokens in the new stream file")
    ap.add_argument("--into", default="train.bin", help="finalize: name of the new stream file")
    ap.add_argument("--from-pos", type=int, default=None, help="finalize: expected first position (a check)")
    ap.add_argument("--min-free-frac", type=float, default=0.15, help="keep this fraction of the filesystem free")
    ap.add_argument("--max-temp", type=float, default=None, help="pause while the hottest thermal zone is >= this (C)")
    ap.add_argument("--smoke", type=int, default=64, help="smoke: row groups to tokenise")
    ap.add_argument("--tokenized-by", default=None, help="package: the script file that ran the val/train stages")
    args = ap.parse_args(argv)
    sha, spath = script_sha256()
    log(f"start: {spath} sha256 {sha}, host {socket.gethostname()}, pid {os.getpid()}, args {vars(args)}")
    out = Path(args.out_dir)
    if args.stage != "smoke":
        out.mkdir(parents=True, exist_ok=True)
        lock_fh = open(out / f".lock_{args.stage}", "w")
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another {args.stage} stage holds {out}")
    tok, tok_path, tok_info = get_tokenizer()
    files = list_files()
    train_seq, val_files = select(files)
    log(f"{len(files)} files at revision {REVISION[:12]}; {len(train_seq)} training positions "
        f"(0..46 group A), {len(val_files)} validation files")
    if args.stage == "finalize":
        stage_finalize(train_seq, val_files, out, tok, tok_info, files, args)
        return out
    if args.stage == "package":
        assert args.positions, "--positions 0:N is required for the package stage"
        stage_package(train_seq, val_files, out, tok, tok_info, files, args)
        return out
    ctx = mp.get_context("fork")
    pool = ctx.Pool(args.workers, initializer=_init_worker, initargs=(tok_path,))
    try:
        if args.stage == "smoke":
            stage_smoke(pool, train_seq, args)
        elif args.stage == "val":
            stage_val(pool, val_files, out, args)
        else:
            assert args.positions, "--positions is required for the train stage"
            stage_train(pool, train_seq, out, args)
    finally:
        pool.terminate()
        pool.join()
    return out


if __name__ == "__main__":
    main(None if "ipykernel" not in sys.modules else [])
