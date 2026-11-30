"""Queue the pinned Qwen SFT comparisons after their on-device measurement."""

import fcntl
import json
import math
import os
import sys
import time
from pathlib import Path


PROJECT = Path("/data/daehan/Square_Attention")
SCHEDULER = Path("/data/daehan/tmp/l09")
COMPARISONS = {
    "0.11_C": (
        "feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39",
        "qwen_sft", ("zero_shot", "all_lora", "square", "plain", "query_control", "base_lora", "full_sft"),
    ),
    "0.11_D": (
        "794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3",
        "qwen_all_sft", ("square", "plain"),
    ),
}
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
TRAIN_DATA = "7260fea2aadfcaafec0b238e3ffc8f2eb6919fd1bd21ebe736db2c8fd1213416"
DEV_DATA = "24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552"


def measured_caps(version):
    sha, _, rows = COMPARISONS[version]
    caps = {}
    for path in (PROJECT / "results" / f"sft_{version}").glob("probe_*.json"):
        result = json.loads(path.read_text())
        row = result.get("row")
        expected = [sha, REVISION, os.uname().nodename, GPU, TRAIN_DATA, DEV_DATA, row, 0]
        if result.get("mode") != "probe" or row not in rows or result.get("identity") != expected:
            continue
        reserved = result["reserved_gib"]
        if not 0 < reserved <= result["cap_gib"] or (row != "zero_shot" and result["steps"] != 2):
            raise ValueError(f"Invalid measurement in {path}")
        caps[row] = math.ceil(1.1 * reserved * 10) / 10
    return caps


def queue_ready(version):
    sha, prefix, rows = COMPARISONS[version]
    queue = SCHEDULER / "queue.txt"
    caps = measured_caps(version)
    with queue.open("a+") as stream:
        stream.seek(0)
        ids = set()
        for line in stream:
            fields = line.split()
            if len(fields) >= 8 and fields[1] == "CMD":
                ids.add(fields[4])
        for seed in (0, 1):
            for row in rows:
                if row not in caps or (row == "zero_shot" and seed):
                    continue
                job = f"{prefix}_{row}_train_s{seed}_{sha[:8]}"
                if job in ids:
                    continue
                cap = caps[row]
                if cap + 2 > 93:
                    raise ValueError(f"{job} exceeds the card ledger")
                env = (f"NB_MODE=train,NB_ROW={row},NB_SEED={seed},NB_MEM_CAP_GB={cap:.1f},"
                       "NB_QA_ROOT=/data/daehan/qa_data,HF_HUB_CACHE=/data/daehan/hf_home/hub")
                stream.write(f"0 CMD {sha} {version} {job} {cap+2:.1f} 93 {env}\n")
                stream.flush()
                print(f"{job} queued, allocator {cap:.1f} GiB, booked {cap+2:.1f} GiB", flush=True)
    return len(caps) == len(rows)


if __name__ == "__main__":
    version = sys.argv[1]
    if version not in COMPARISONS:
        raise SystemExit("Choose 0.11_C or 0.11_D")
    with (SCHEDULER / f"{version}_sft_after_probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not queue_ready(version):
            time.sleep(20)
