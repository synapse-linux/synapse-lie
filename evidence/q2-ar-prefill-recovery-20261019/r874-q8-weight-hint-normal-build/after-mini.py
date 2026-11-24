# SPDX-License-Identifier: MIT
"""One local follow-up: wait for original Mini collection, then one fresh build."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

H=Path(__file__).resolve().parent;R=H.parents[2]
MINI=R/'evidence/halo-q2-mini-nothink-mtp-20261107-r871'
MINI_SHA='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
stop=False


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def exact_identity(row):
    try:fields=Path('/proc',str(row['pid']),'stat').read_text().rsplit(') ',1)[1].split()
    except (FileNotFoundError,ProcessLookupError):return None
    if fields[0]in('Z','X')or int(fields[19])!=row['start_ticks']:return None
    return dict(pid=row['pid'],start_ticks=int(fields[19]),group=int(fields[2]),state=fields[0])


def ready(directory,collector,identity=exact_identity):
    """Local evidence is a prerequisite; the freezer must still check .157 live."""
    if identity(collector)is not None:return False,'ORIGINAL_MINI_COLLECTOR_LIVE'
    required=('collection-verification.json','task-summary.json','completion-driver-events.jsonl')
    if not all((directory/n).is_file()for n in required):
        return False,'ORIGINAL_MINI_COLLECTION_INCOMPLETE_NO_REMOTE_DEATH_INFERRED'
    verified=json.loads((directory/'collection-verification.json').read_bytes())
    summary=json.loads((directory/'task-summary.json').read_bytes())
    assert verified['passed']is True and verified['inventory_verified']is True and verified['external_passed']is True
    assert verified['plan_sha256']==summary['plan_sha256']==MINI_SHA
    events=[json.loads(line)for line in(directory/'completion-driver-events.jsonl').read_text().splitlines()]
    commands=[x for x in events if x['event']=='collection_command_complete']
    assert len(commands)==2 and all(type(x['actual_exit_code'])is int for x in commands)
    completed={x['name']:x['actual_exit_code']for x in commands}
    assert completed=={'collect':0,'summary':0}
    assert events[-1]['event']=='terminal_evidence_collected'
    return True,'ORIGINAL_MINI_COLLECTED_NOT_YET_FRESHLY_ADMITTED'


def emit(event,**fields):
    row=dict(event=event,at_ns=time.time_ns(),future_grant=False,**fields)
    with(H/'after-mini-events.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def pins(expected,package=False):
    for name,want in expected['source_sha256'].items():assert sha(R/name)==want,name
    if package:
        for name,want in expected['package_sha256'].items():assert sha(R/name)==want,name


def command(name,script,seconds,expected):
    pins(expected,package=True)
    argv=[sys.executable,'-B',str(R/'tools/thermal-run.py'),'--output',str(H/('after-mini-'+name+'-thermal')),
        '--timeout',str(seconds),'--limit-c','98','--',sys.executable,'-B',str(H/script)]
    with(H/('after-mini-'+name+'.log')).open('x')as output:
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        fields=Path('/proc',str(child.pid),'stat').read_text().rsplit(') ',1)[1].split()
        owned=dict(pid=child.pid,start_ticks=int(fields[19]),group=int(fields[2]))
        emit('owned_local_command_started',name=name,identity=owned,script=script)
        try:
            deadline=time.monotonic()+seconds+60
            while child.poll()is None:
                if stop or time.monotonic()>=deadline:raise RuntimeError('Local follow-up interrupted or deadline')
                time.sleep(1)
        finally:
            if child.poll()is None:
                assert exact_identity(owned)is not None
                child.send_signal(signal.SIGINT)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    assert exact_identity(owned)is not None
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        assert exact_identity(owned)is not None
                        os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
        emit('owned_local_command_finished',name=name,actual_exit_code=child.returncode,
            remote_termination_inferred=False)
        return child.returncode


def interrupted(_number,_frame):
    global stop
    stop=True


def main():
    assert all(os.environ.get(k)=='-1'for k in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    expected=json.loads((H/'after-mini-inputs.json').read_bytes());pins(expected,package=True)
    collector=json.loads((MINI/'completion-driver-launch.json').read_bytes())
    assert collector['pid']==314306 and collector['start_ticks']==29841016
    assert collector['plan_sha256']==MINI_SHA and sha(MINI/'completion-monitor.py')==collector['source_sha256']
    assert (exact_identity(collector)is not None or(MINI/'collection-verification.json').is_file()), \
        'Authoritative collector visibility required; never restart it'
    assert not(H/'after-mini-start.json').exists(),'Follow-up already started; do not duplicate'
    fields=Path('/proc',str(os.getpid()),'stat').read_text().rsplit(') ',1)[1].split()
    with(H/'after-mini-start.json').open('x')as f:
        json.dump(dict(pid=os.getpid(),start_ticks=int(fields[19]),source_sha256=sha(Path(__file__)),
            Mini_collector=collector,observation_seconds=219600,remote_waiter=False,
            reservation=False,restart=False,future_grant=False),f,indent=2);f.write('\n')
    for sig in(signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
    until=time.monotonic()+219600;last=None;heartbeat=0
    while not stop and time.monotonic()<until:
        pins(expected)
        try:allowed,state=ready(MINI,collector)
        except (OSError,json.JSONDecodeError)as error:
            allowed=False;state='OBSERVATION_UNCERTAIN_NO_RESTART:'+type(error).__name__
        if state!=last or time.monotonic()>=heartbeat:
            emit('Mini_wait_observation',state=state,new_GPU_work=False,remote_operation=False)
            last=state;heartbeat=time.monotonic()+300
        if allowed:break
        time.sleep(30)
    else:
        emit('local_followup_wait_ended',interrupted=stop,remote_termination_inferred=False)
        return 130 if stop else 2
    freeze=command('freeze','freeze-build.py',120,expected)
    if freeze:
        emit('fresh_freeze_failed',actual_exit_code=freeze,scope_restarted=False)
        return freeze
    build=command('build','drive-build.py',4500,expected)
    # A failed remote build still needs its original failure artifacts. The
    # collector itself refuses a live keeper, missing release or failed scans.
    collected=command('collect','collect-build.py',1500,expected)
    emit('one_normal_build_followup_finished',actual_build_driver_exit_code=build,
        actual_collection_exit_code=collected,model_request_started=False,
        normal_artifact_promoted=False,scope_restarted=False)
    return build or collected


if __name__=='__main__':
    try:result=main()
    except BaseException as error:
        emit('local_followup_failure',error=repr(error),scope_restarted=False,remote_termination_inferred=False)
        result=1
    raise SystemExit(result)
