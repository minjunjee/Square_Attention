"""Prioritize pending transfer work without modifying active jobs or model budgets."""
from pathlib import Path
import fcntl,os,time
ROOT=Path('results');SPOOL=Path('/data/daehan/tmp/l09')
E='5e4ca832c1e75113533c6c511d120d2d816ff0bb67e43a43e69c5275e465851f'
K='c5e789dc55335eb1289ee06a59b5361a2663de9df803c5118ec537f25cd54a52'
def tick():
    with (SPOOL/'queue.txt').open('r+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);state=(SPOOL/'sched_state.txt').read_text();orig=f.readlines();updated=[];changes=[]
        for line in orig:
            a=line.split()
            if len(a)==8 and a[1]=='CMD' and a[0].lstrip('-').isdigit() and int(a[0])>=0 and ('CMD_'+a[4]+' ') not in state:
                gate=a[2]==K and a[4].startswith('tokengate_twowiki_')
                language=a[2]==E and a[4].startswith('capacitygeneral_')
                if gate or language:
                    env=dict(x.split('=',1) for x in a[7].split(','))
                    # Begin both transfer tasks with square and the standard baseline; the matched one-read arm follows.
                    if gate or env['NB_ROW'] in ('all_lora','square') or any((ROOT/'general_0.13_E').glob(env['NB_E_TASK']+'_square_s?_e00f3ace_5e4ca832.json')):
                        line='-1 '+' '.join(a[1:])+'\n';changes.append(a[4])
            updated.append(line)
        assert len(updated)==len(orig) and [v.split()[1:] for v in orig]==[v.split()[1:] for v in updated]
        if changes:f.seek(0);f.writelines(updated);f.flush();f.truncate();print('priority',changes,flush=True)
    return (ROOT/'sft_0.12_K/paired_twowiki_c5e789dc.json').is_file() and all((ROOT/'general_0.13_E'/f'paired_{task}_5e4ca832.json').is_file() for task in ('twowiki','wikitext'))
if __name__=='__main__':
    assert os.uname().nodename=='aiclass' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    with (SPOOL/'capacity_gate_language_priority.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick():time.sleep(15)
