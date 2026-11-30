"""Record observed resource samples and flag overdue human/agent research decisions."""
import fcntl
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KST = timezone(timedelta(hours=9))


def clock_text(seconds):
    return datetime.fromtimestamp(seconds, KST).strftime('%Y-%m-%d %H:%M:%S KST')


def due(last, interval, now):
    if last is None:
        return {'last': None, 'next': None, 'overdue': True, 'late_seconds': None}
    return {'last': clock_text(last), 'next': clock_text(last + interval),
            'overdue': now >= last + interval, 'late_seconds': max(0, now - last - interval)}


def tick(root=ROOT, now=None):
    now = int(time.time()) if now is None else now
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    status_file = logs / 'research_clock.json'
    with (logs / 'research_clock.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(status_file.read_bytes()) if status_file.exists() else {}
        paused_file = logs / 'research_clock.paused'
        paused = paused_file.read_text().strip() if paused_file.is_file() else None
        if previous.get('five_minute_slot') == now // 300 and previous.get('paused') == paused and (root / 'dashboard/research_clock.json').is_file():
            return
        page = json.loads((root / 'dashboard/status.json').read_bytes())
        report_dir = root / 'notes/인수인계/agent_reports'
        reports = [p for pattern in ('research15_*.md', 'direction_audit_*.md') for p in report_dir.glob(pattern)]
        last_report = max(reports, key=lambda f: f.stat().st_mtime, default=None)
        last_review = int(last_report.stat().st_mtime) if last_report else None
        shift_file = logs / 'research_shift.json'
        shift = json.loads(shift_file.read_bytes()) if shift_file.exists() else {}
        shift_due = shift.get('due')
        gpus = {int(i): int(mib) for i, mib in re.findall(r'(?:^|;)\s*([1-7]), GPU-[\w-]+, (\d+) MiB,', page['gpus'])}
        mlml_stamp = root / 'dashboard/.mlml_squeue_at'
        stamp = mlml_stamp.read_text().split() if mlml_stamp.exists() else []
        mlml_seen = int(stamp[0]) if stamp and stamp[0].isdigit() else None
        refreshed = (root / 'dashboard/status.json').stat().st_mtime
        auto_audit = previous.get('auto_audit', {})
        new_audit = auto_audit.get('slot') != now // 900
        if new_audit and not paused:
            ranks = page.get('top_comparison') or {}
            auto_audit = {
                'slot': now // 900, 'observed': clock_text(now), 'source_asof': ranks.get('asof'),
                'ranked': [r[0] for r in ranks.get('rows', [])],
                'next': clock_text((now // 900 + 1) * 900),
            }
        state = {
            'observed': clock_text(now), 'paused': paused, 'five_minute_slot': now // 300, 'next_sample': clock_text((now // 300 + 1) * 300),
            'dashboard_sample': page.get('updated'), 'dashboard_age_s': int(now - refreshed),
            'hosts': page['hosts'], 'cs103_mib': gpus,
            'cs103_below_80_gib': [i for i, mib in gpus.items() if mib < 80 * 1024],
            'penguin': page.get('penguin_hw'), 'penguin_memory': page.get('gpus_penguin'),
            'mlml_gpu_count': page.get('mlml', {}).get('total'),
            'mlml_official_sample': clock_text(mlml_seen) if mlml_seen else None,
            'auto_audit': auto_audit,
            'peer_review': {**due(last_review, 900, now), 'report': str(last_report.relative_to(root)) if last_report else None},
            'shift': {'generation': shift.get('generation'), 'agents': shift.get('agents', []),
                      'due': clock_text(shift_due) if shift_due else None,
                      'overdue': not shift_due or now >= shift_due},
        }
        if paused:
            state['auto_audit'] = {**auto_audit, 'next': None}
            state['peer_review'].update(next=None, overdue=False, late_seconds=0)
            state['shift'].update(due=None, overdue=False)
        tmp = status_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(status_file)
        public = {k: state[k] for k in ('observed','paused','next_sample','auto_audit','peer_review','shift')}
        public['shift'] = {k: state['shift'][k] for k in ('due','overdue')}
        public['peer_review'] = {k: state['peer_review'][k] for k in ('last','next','overdue')}
        public_file = root / 'dashboard/research_clock.json'
        temp_public = public_file.with_suffix('.tmp')
        temp_public.write_text(json.dumps(public, ensure_ascii=False) + '\n')
        temp_public.replace(public_file)
        with (logs / 'research_clock.jsonl').open('a') as history:
            history.write(json.dumps(state, ensure_ascii=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    tick()
