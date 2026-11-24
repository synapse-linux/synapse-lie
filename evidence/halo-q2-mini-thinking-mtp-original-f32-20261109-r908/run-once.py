# SPDX-License-Identifier: MIT
"""One frozen Mini launch, bounded read-only observation and terminal collection."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[1]
STOP = False
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def emit(event, **fields):
    row = dict(event=event, at_ns=time.time_ns(), **fields, future_grant=False)
    with (H/'automatic-events.jsonl').open('a') as out:
        out.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def stop(_signum, _frame):
    global STOP
    STOP = True


def main():
    assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    assert not (H/'automatic-start.json').exists(), 'No second launch or retry'
    p = read(H/'window-plan.json')
    want = sha(H/'window-plan.json')
    assert want == (H/'window-plan.sha256').read_text().strip()
    checks = read(H/'host-controls.json')
    assert checks['passed'] and not checks['GPU_used']
    pins = dict(checks['source_sha256'])
    def verify():
        assert sha(H/'window-plan.json') == want
        assert all(sha(H/n)==v for n,v in pins.items())
    def command(name, script, seconds):
        verify()
        assert not STOP
        argv = [sys.executable,'-B',str(R/'tools/thermal-run.py'),'--output',
            str(H/('automatic-'+name+'-thermal')),'--timeout',str(seconds),'--limit-c','98',
            '--',sys.executable,'-B',str(H/script)]
        with (H/('automatic-'+name+'.stdout')).open('xb')as out,(H/('automatic-'+name+'.stderr')).open('xb')as err:
            result = subprocess.run(argv,cwd=R,stdout=out,stderr=err,timeout=seconds+30)
        (H/('automatic-'+name+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=result.returncode))+'\n')
        emit('command_finished',command=name,actual_exit_code=result.returncode)
        assert result.returncode == 0, name+' failed; no retry'
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    start = dict(pid=os.getpid(),start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]),
        label=p['label'],plan_sha256=want,requested_once=True,automatic_retry=False,future_grant=False)
    (H/'automatic-start.json').write_text(json.dumps(start,indent=2)+'\n')
    command('launch','launch-window.py',180)
    deadline = time.monotonic()+p['whole_seconds']+1800
    index = 0
    retired = False
    while time.monotonic()<deadline:
        assert not STOP, 'Observer stopped; remote keeper retains bounded closure'
        verify();index+=1
        with (H/f'automatic-observe-{index}.stdout').open('xb')as out,(H/f'automatic-observe-{index}.stderr').open('xb')as err:
            result = subprocess.run([sys.executable,'-B',str(H/'read-status.py')],cwd=R,
                stdout=out,stderr=err,timeout=55)
        if result.returncode:
            emit('read_only_observation_failed',actual_exit_code=result.returncode,restart=False)
        else:
            state = read(H/f'automatic-observe-{index}.stdout')
            tasks = state.get('tasks',[])
            emit('original_Mini_status',state=state['state'],completed=len(tasks),
                passed=sum(bool(x['passed'])for x in tasks),
                exceptions=sum(x.get('exception')is not None for x in tasks),
                active_commands=[x['name']for x in state.get('active_commands',[])],
                keeper_live=bool(state.get('keeper_live')),server_live=bool(state.get('server_live')))
            if state['state']=='RELEASED' and not state.get('keeper_live'):
                retired = True
                break
            assert state.get('keeper_live') or index<3, 'Keeper not live and no terminal receipt; do not restart'
        time.sleep(60)
    assert retired, 'Original Mini terminal evidence not observed within frozen bound'
    command('collect','collect.py',1200)
    command('summary','make-summary.py',120)
    summary = read(H/'task-summary.json')
    emit('original_Mini_complete',completed=summary['completed'],passed=summary['reward_one'],
        exceptions=summary['exceptions'],complete=summary['complete'])


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        (H/'automatic-failure.json').write_text(json.dumps(dict(error=repr(error),
            no_task_or_GPU_restart=True,remote_keeper_retains_automatic_closure=True,future_grant=False),indent=2)+'\n')
        raise
