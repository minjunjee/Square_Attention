# Every 3 minutes: print the watched files (agents' visible work) that changed since the last look.
import glob, os, time
os.chdir("/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Square_Attention")
pats = ["dashboard/collect.sh", "dashboard/index.html", "code/0.9/*.ipynb", "notes/0.9/*.md", "dashboard/verify/*.json",
        "../CREDENTIAL/CANREAD/MLML.md", "scripts/mlml.sh", "notes/1.7B 학습 제안서.md", "notes/한계 현황.md"]
last = {}
while True:
    changed = []
    for p in pats:
        for f in glob.glob(p):
            m = os.path.getmtime(f)
            if f in last and last[f] != m:
                changed.append(os.path.basename(f))
            elif f not in last and last:
                changed.append("NEW " + os.path.basename(f))
            last[f] = m
    if changed:
        print(time.strftime("%H:%M:%S"), "changed:", ", ".join(changed[:12]), flush=True)
    time.sleep(180)
