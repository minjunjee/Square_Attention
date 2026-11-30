"""Roll the research period hourly from the agreed KST start. Prepared candidates keep their own IDs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
ANCHOR = 1795973510  # user reset 2026-11-30: 0.18 starts 2026-11-30 10:31 KST (0.19-0.21 removed); target = 10 + hours since ANCHOR

def publish(path, content):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)

def ensure(path, data):
    if not path.exists():
        publish(path, data)

def publish_candidates(version):
    notes = ROOT / "notes" / version
    code = ROOT / "code" / version
    notes.mkdir(exist_ok=True)
    code.mkdir(exist_ok=True)
    for study in sorted((ROOT / "drafts").glob(version + "_*.md")):
        notebook = study.with_suffix(".ipynb")
        if not notebook.exists():
            continue
        dest = code / notebook.name
        payload = notebook.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        draft_note = study.read_text()
        candidate = study.name.split()[0]
        record = ROOT / "dashboard" / "verify" / (candidate + ".json")
        checked = json.loads(record.read_text()) if record.exists() else {}
        accepted = checked.get("verdict") == "PASS" and checked.get("notebook_sha256") == digest
        pinned = re.search(r"(?m)^notebook_sha256: [\"']?([a-f0-9]{64})[\"']?\s*$", draft_note)
        if not dest.exists() or (accepted or (pinned and pinned.group(1) == digest)) and dest.read_bytes() != payload:
            document = json.loads(payload)
            if document.get("nbformat") != 4 or not document.get("cells"):
                raise ValueError(f"Invalid notebook: {notebook.name}")
            publish(dest, payload)
        canonical = str(dest.relative_to(ROOT))
        note = draft_note.replace(f'notebook: "drafts/{notebook.name}"', f'notebook: "{canonical}"')
        ensure(notes / study.name, note.encode())

def advance():
    epoch = int(subprocess.check_output(["date", "+%s"], text=True))
    target = 10 + (epoch - ANCHOR) // 3600
    home = ROOT/"notes/HOME.md"
    text = home.read_text()
    match = re.search(r"(?m)^\*\*지금 버전\.\*\* \[\[(0\.(\d+) [^\]]+)\]\]", text)
    if not match:
        raise RuntimeError("HOME lacks the current period")
    previous = match.group(1)
    for minor in range(int(match.group(2)) + 1, target + 1):
        ver = f"0.{minor}"
        notes, code = ROOT/"notes"/ver, ROOT/"code"/ver
        notes.mkdir(exist_ok=True); code.mkdir(exist_ok=True)
        drafts = ROOT/"drafts"
        indices = list(drafts.glob(ver+" *.md"))
        if len(indices)>1: raise RuntimeError(f"Ambiguous period {ver}")
        if indices:
            title = indices[0].stem
            ensure(notes/indices[0].name, indices[0].read_bytes())
        else:
            title = ver+" 연구 진행"
            day=subprocess.check_output(["date","+%F"],text=True).strip()
            body=f'---\ntype: period\nversion: "{ver}"\nstatus: running\nstart: {day}\nparent: "[[{previous}]]"\n---\n# {title}\n\n진행 중인 실험과 기준은 [[후보 상위 비교]]에서 확인한다. 이전 기간의 실행과 판정은 [[{previous}]]에 연결한다.\n'
            ensure(notes/(title+".md"), body.encode())
        publish_candidates(ver)
        text=text.replace("**지금 버전.** [["+previous+"]]","**지금 버전.** [["+title+"]]",1)
        publish(home,text.encode()); previous=title
        print(subprocess.check_output(["date","+%F %T %Z"],text=True).strip(),ver,title,flush=True)

    if target >= int(match.group(2)):
        publish_candidates(f"0.{target}")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    lockdir=ROOT/"logs";lockdir.mkdir(exist_ok=True)
    with (lockdir/"period_rollover.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            advance()
            if not args.watch:break
            time.sleep(30)
