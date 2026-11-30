"""Order first measurements and allow natural completions on designated cards to accumulate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

SFT_CARD="GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419"
PROBE_CARD="GPU-446f0d79-347a-62cb-f394-be4a9f8b410e"
ALLOWED={SFT_CARD,PROBE_CARD,"GPU-50776127-27b1-9aa1-3419-85b292da4f04","GPU-37da427c-e23c-7d0f-9283-075083ce9ac9",
         "GPU-a7b392fa-70f7-934d-38c5-898360e57d31","GPU-6c3df329-6760-6320-4613-e6a25973be69","GPU-cff86157-308b-5bfb-7f38-3a9801628cf9"}
DEFAULT_DIR=Path("/data/daehan/tmp/l09")
SFT_ID="qwen_sft_full_sft_probe_feb734fa"
# A newly introduced family takes its first matched measurement before mature extra ablations.
# New requests are read from a separate file at each scheduler pass; no worker is restarted.
def snapshot(directory):
    state={w[0][4:] for l in (directory/"sched_state.txt").read_text().splitlines() if len(w:=l.split())>=2 and w[0].startswith("CMD_") and w[1] in ("started","failed","done")}
    lines=(directory/"queue.txt").read_text().splitlines()
    queue=[(l.split(),i,l) for i,l in enumerate(lines) if l.strip() and not l.lstrip().startswith("#")]
    requests=(directory/"science_first_ids.txt").read_text().splitlines()
    ids=[name.strip() for name in requests if name.strip() and not name.lstrip().startswith("#")]
    waiting={w[4] for w,_,_ in queue if len(w)==8 and w[1]=="CMD" and w[4] not in state}
    first=[name for name in ids if name in waiting]
    priority={SFT_ID:-1000000} if SFT_ID in waiting else {}
    priority.update({name:-900000+i for i,name in enumerate(first)})
    def key(entry):
        w,i,_=entry
        ordinary=float(w[0]);rank=priority.get(w[4],ordinary) if len(w)==8 and w[1]=="CMD" else ordinary
        return rank,i
    bookings={w[4]:float(w[5]) for w,_,_ in queue if len(w)==8 and w[1]=="CMD"}
    large=SFT_ID if SFT_ID in waiting else next((name for name in first if bookings[name]>12.5),None)
    # The fifth card has only 12.45 GiB available when its short tasks naturally finish.
    # Preserve that card for first measurements it can accommodate. The sixth card can admit larger workers.
    small=[name for name in first if bookings[name]<=12.5]
    return [e[2] for e in sorted(queue,key=key)],dict(large=large,first=small)
def choose(rooms,booking,job,plan):
    blocked=set()
    large=plan.get("large",plan.get("sft"))
    if large and job!=large:blocked.add(SFT_CARD)
    if plan["first"] and job not in plan["first"] and job!=large:blocked.add(PROBE_CARD)
    eligible = [uid for uid,room in rooms.items()
                if uid in ALLOWED and uid not in blocked and room >= booking + .5]
    usage = plan.get("physical_mib", {})
    return min(eligible, key=lambda uid: (usage.get(uid, float("inf")), -rooms[uid], uid), default="")


def physical_usage():
    # A single scoped sample for this admission pass. The ledger remains the hard fit constraint.
    result = subprocess.run(
        ["/usr/bin/nvidia-smi", "--id=" + ",".join(sorted(ALLOWED)),
         "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10)
    readings = {}
    for line in result.stdout.splitlines():
        uid, mib = (field.strip() for field in line.split(","))
        readings[uid] = int(mib)
    if set(readings) != ALLOWED or min(readings.values()) < 0:
        raise ValueError("Incomplete memory readings for the seven assigned GPUs")
    return readings


if __name__=="__main__":
    c=argparse.ArgumentParser();c.add_argument("mode",choices=("snapshot","choose"));c.add_argument("args",nargs="*");c.add_argument("--dir",type=Path,default=DEFAULT_DIR);a=c.parse_args()
    if a.mode=="snapshot":
        lines,plan=snapshot(a.dir)
        plan["physical_mib"] = physical_usage()
        p=a.dir/"science_admission.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(plan));tmp.replace(p)
        print("\n".join(lines))
    else:
        job,booking=a.args
        plan=json.loads((a.dir/"science_admission.json").read_bytes())
        print(choose(json.load(sys.stdin),float(booking),job,plan))
