"""Use the candidate's own Markdown when the optional frontmatter summaries are absent."""
import json
import re
from pathlib import Path


SECTION = re.compile(r'^(?:#{1,5}[ \t]+(?P<header>[^\n]+)|\*\*(?P<label>[^*\n]{1,140}?)\*\*[ \t]*(?P<rest>[^\n]*))$', re.M)
LABELS = {
    'idea': r'아이디어|바꾼 것|무엇이 바뀌었나|연구 질문|질문|관측|가설|배경|문제|구조',
    'exp': r'실험|사전 판정|결과 전 판정|판정 기준|자료|실행 조건|사전 기준|비교|선정|재는 것|세부 설정|설계|방법|측정 방법',
    'result': r'결과(?! 전)|최종 판정|최종 결과|두 시드 공식 생성 판정|기각|중간 결과',
    'analysis': r'분석|해석|한계|알려진 한계',
    'next': r'개선점|다음|후속 연구',
}


def paragraphs(text):
    for block in re.split(r'\n\s*\n', text.strip()):
        cleaned = '\n'.join(line for line in block.splitlines()
                            if not re.match(r'^\s*(?:!\[|#|\||---|\x60\x60\x60)', line)).strip()
        if cleaned:
            yield cleaned


VERDICT_PAR = re.compile(r'^(?:\*\*)?(?:결과 전|대표 판정|판정|최종 판정|결과)[.:：\s*]')


def description(body):
    """Paragraphs between the '# title' line and the first '## ' section, without verdict or result paragraphs."""
    m = re.search(r'^# [^\n]*\n(.*?)(?=^## |\Z)', body, re.S | re.M)
    if not m:
        return ''
    keep = [b.strip() for b in re.split(r'\n\s*\n', m.group(1).strip()) if b.strip() and not VERDICT_PAR.match(b.strip())]
    return '\n\n'.join(keep)


def summary(text):
    paragraph = next(paragraphs(text), '')
    paragraph = re.sub(r'\[([^\]]+)\]\((?:<[^>]+>|[^)]+)\)', r'\1', paragraph)
    paragraph = re.sub(r'\[\[([^\]]+)\]\]', r'\1', paragraph).replace('**', '').replace('`', '')
    paragraph = ' '.join(paragraph.split())
    sentence = re.split(r'(?<=다\.)\s+', paragraph, maxsplit=1)[0]
    return sentence if len(sentence) <= 185 else sentence[:181].rsplit(' ', 1)[0] + '…'


def enrich_notes(notes, root):
    for note in notes:
        if note['type'] != 'candidate':
            continue
        source = note.get('file') or (note.get('notebook') if note.get('notebook_only') else None)
        if not source:
            continue
        filename = Path(source)
        if filename.is_absolute() or '..' in filename.parts or filename.parts[0] not in ('notes', 'drafts', 'code'):
            continue
        try:
            content = (root / filename).read_text()
            if filename.suffix == '.ipynb':
                cells = json.loads(content)['cells']
                content = '\n\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'markdown')
        except (OSError, ValueError, KeyError):
            continue
        body = re.sub(r'\A---[^\S\n]*\n.*?^---[^\S\n]*\n', '', content, count=1, flags=re.S | re.M).strip()
        if not body:
            continue
        note['note_markdown'] = body
        sections = {k: [] for k in LABELS}
        intro = []
        headings = list(SECTION.finditer(body))
        for i, match in enumerate(headings):
            title = (match['header'] or match['label']).strip().strip('.:：')
            end = headings[i+1].start() if i+1 < len(headings) else len(body)
            contents = ((match['rest'] or '') + '\n' + body[match.end():end]).strip()
            if match[0].startswith('# '):
                intro.extend(paragraphs(contents))
                continue
            title = re.sub(r'^\d+[.)]\s*', '', title)
            for key, pattern in LABELS.items():
                if re.match(r'(?:' + pattern + r')(?:$|[\s·(:：]|에서|와)', title) and contents:
                    sections[key].append(contents)
                    break
        for key, short in (('idea','idea_s'), ('exp','exp_s'), ('result','gain_s'),
                           ('analysis','analysis_s'), ('next','next_s')):
            primary = next(iter(sections[key]), '')
            if key == 'idea':
                # the note's own description (under the title, before the first '## ' section): which layer loses what, the one change,
                # the control and the kill rule; never the verdict or result text, never the headline (user 2026-11-30 10:50)
                primary = primary or description(body) or (intro[0] if intro else '')
            elif key == 'exp':
                primary = primary or (intro[1] if len(intro) > 1 else '')
                if not primary and note.get('notebook_only') and intro:
                    # Notebook introductions sometimes give the design and matched budget in a single paragraph.
                    lines = re.split(r'(?<=다\.)\s+', intro[0])
                    primary = next((line for line in lines[1:] if re.search('시드|문항|토큰|대조|비교', line)), '')
            current = note.get(key) or ''
            if not current and primary:
                note[key] = primary
            if not note.get(short):
                note[short] = summary(primary or current)
