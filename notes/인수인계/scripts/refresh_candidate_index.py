"""Refresh the archival verdict table from candidate notes and the live dashboard."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
INDEX = ROOT / 'notes/인수인계/0.14_언어_우선_전수판정.md'
HEADING = '## 전체 후보와 판정'
ID = re.compile(r'^(\d+)[.](\d+)_([A-Z])([A-Za-z0-9]*)$')
LABELS = {'rejected':'기각','adopted':'채택','keep':'채택','partial':'일부 해결','best-so-far':'당시 최고','replaced':'대체','planned':'계획'}


def refresh():
    note_text = INDEX.read_text()
    intro, previous = note_text.split(HEADING,1)
    status = json.loads((ROOT/'dashboard/status.json').read_bytes())
    live = {n['version']:n for n in status['notes'] if n['type']=='candidate'}
    rows = {}
    for path in (ROOT/'notes').glob('0.*/*_*.md'):
        raw = path.read_text()
        if not raw.startswith('---\n'):
            continue
        fields = {k:v.strip().strip('"\'') for k,v in re.findall(r'^([a-z_]+):[ \t]*(.*)$',raw.split('---',2)[1],re.M)}
        tag = fields.get('version','')
        match = ID.fullmatch(tag)
        if not match or fields.get('type') != 'candidate':
            continue
        if tag in rows:
            raise ValueError(f'Duplicate candidate note for {tag}')
        current = live.get(tag,{})
        verdict = fields.get('verdict') or LABELS.get(fields.get('status')) or current.get('stage') or '실행 대기'
        rows[tag] = ((int(match[1]),int(match[2]),match[3],match[4]), f'| {tag} | {verdict.replace("|","/")} | [원 기록](<{os.path.relpath(path,INDEX.parent)}>) |')
    table = '\n\n| 후보 | 공식 판정 또는 진행 단계 | 원 기록 |\n|---|---|---|\n'+'\n'.join(row for _,row in sorted(rows.values()))+'\n'
    if table==previous:
        return
    now=subprocess.check_output(['date','+%F %T %Z'],text=True).strip()
    intro=re.sub(r'(?m)^20.*? 기준 개별 후보 \d+개를 원 노트와 연결했다[.]',f'{now} 기준 개별 후보 {len(rows)}개를 원 노트와 연결했다.',intro,count=1)
    with tempfile.NamedTemporaryFile('w',dir=INDEX.parent,prefix='.candidate-index-',delete=False) as out:
        out.write(intro+HEADING+table)
        os.chmod(out.name,INDEX.stat().st_mode & 0o777)
    os.replace(out.name,INDEX)


if __name__=='__main__':
    refresh()
