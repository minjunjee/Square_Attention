"""Track 30-minute research shifts for the active Codex goal. No GPU process is managed here."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
STATE=ROOT/'logs/research_shift.json'
INTERVAL=30*60

def clock():
    return int(subprocess.check_output(['date','+%s'],text=True))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['status','record'])
    parser.add_argument('agents',nargs='*')
    parser.add_argument('--previous',type=int)
    args=parser.parse_args()
    STATE.parent.mkdir(exist_ok=True)
    with (STATE.parent/'research_shift.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(STATE.read_bytes()) if STATE.exists() else {}
        now=clock()
        if args.action=='record':
            if state and state['generation']!=args.previous:raise SystemExit('Check current generation before replacing.')
            if not args.agents or len(set(args.agents))!=len(args.agents):raise SystemExit('Fresh agent IDs are required.')
            if set(args.agents)&set(state.get('retired',[])+state.get('agents',[])):raise SystemExit('Retired agent IDs cannot be reused.')
            state={'generation':state.get('generation',0)+1,'started':now,'due':now+INTERVAL,
                   'retired':state.get('retired',[])+state.get('agents',[]),'agents':args.agents}
            tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False)+'\n');os.replace(tmp,STATE)
        if not state:raise SystemExit('No active shift recorded.')
        print(json.dumps({**state,'remaining_seconds':max(0,state['due']-now),'rotate_now':now>=state['due']},ensure_ascii=False))

if __name__=='__main__':main()
