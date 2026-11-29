"""Let at most two full 10,042-question HellaSwag workers compete for the shared scheduler."""
import fcntl
import os
import time
from pathlib import Path

D=Path("/data/daehan/tmp/l09")
OUT=Path("/data/daehan/Square_Attention/results/qwen_mc_0.11_D/aiclass/full")
ORDER=[(row,seed) for seed in (0,1) for row in ("all_lora","square")]+[("plain",0),("plain",1)]
JOBS={f"qwen_choices_{r}_s{s}_full_hellaswag_1edc47bc":OUT/f"{r}_s{s}__hellaswag.json" for r,s in ORDER}
assert os.uname().nodename=="aiclass"
with (D/"qwen_hellaswag_two_slots.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        with (D/"queue.txt").open("r+b") as queue:
            fcntl.flock(queue,fcntl.LOCK_EX)
            history={l.split()[0][4:]:l.split()[1] for l in (D/"sched_state.txt").read_text().splitlines() if l.startswith("CMD_")}
            live={j for j,p in JOBS.items() if not p.exists() and history.get(j)=="started"}
            pending=[j for j,p in JOBS.items() if not p.exists() and j not in history]
            eligible=set(pending[:max(0,2-len(live))])
            offset=0
            for line in queue.readlines():
                fields=line.split()
                if len(fields)==8 and fields[1]==b"CMD" and fields[4].decode() in pending:
                    job=fields[4].decode();priority=b"2" if job in eligible else b"#"
                    # '#' is the scheduler's documented disabled-line marker. The job ID remains
                    # visible to duplicate checks; the exact-line guard also rejects a stale copy.
                    assert fields[0] in (b"2",b"#")
                    if fields[0]!=priority:
                        os.pwrite(queue.fileno(),priority,offset)
                        print("released" if priority==b"2" else "waiting for long-task slot",job,flush=True)
                offset+=len(line)
            os.fsync(queue.fileno())
        if not pending:break
        time.sleep(15)
