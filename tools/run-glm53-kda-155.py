#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One exact synthetic KDA window on .155. Does not accept arbitrary commands."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'config/glm53-kda-155-plan.json'
P=json.loads(PLAN.read_text())
OUT=ROOT/'evidence'/P['run_id']
EPOCH=Path(P['epoch'])

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    path=OUT/name
    with path.open('x') as f:
        json.dump(obj,f,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
def proc(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start=int(fields[19]),group=int(fields[2]),state=fields[0])
    except FileNotFoundError: return None

def probe():
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    clients=sorted(int(x) for x in os.listdir('/sys/class/kfd/kfd/proc'))
    cpu=[]
    for d in Path('/sys/class/hwmon').glob('hwmon*'):
        if (d/'name').read_text().strip()=='k10temp':
            cpu.extend(int(p.read_text())/1000 for p in d.glob('temp*_input'))
    assert boot==P['boot'],('boot changed',boot)
    assert cpu and max(cpu)<P['cpu_limit_celsius'],('CPU thermal guard',cpu)
    return dict(at=now(),boot=boot,kfd_clients=clients,cpu_celsius=cpu)

def main():
    assert not OUT.exists(),'Run directory already exists; preserve it, use a new reviewed plan'
    OUT.mkdir(parents=True)
    pre=probe(); write('preflight.json',pre); assert not pre['kfd_clients'],pre
    for path,expected in P['source'].items(): assert digest(ROOT/path)==expected,path
    executable=ROOT/P['executable']; assert digest(executable)==P['executable_sha256']
    host=json.loads((ROOT/'evidence/glm53-functional-r1/native-sanitized-command.json').read_text())
    assert host['exit_code']==0
    EPOCH.mkdir(parents=True,exist_ok=True)
    lock=EPOCH/'gpu.lock'; registry=EPOCH/'runs.jsonl'
    # Initial .155 bootstrap only, acknowledged by both peers. Never replace an
    # existing inode or truncate either file. Capture the actual lease identity.
    bootstrap=not lock.exists()
    if bootstrap:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600); os.close(fd)
    fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stat=os.fstat(fd); identity=dict(device=stat.st_dev,inode=stat.st_ino)
        actual=lock.stat(); assert (actual.st_dev,actual.st_ino)==(stat.st_dev,stat.st_ino)
        current=probe(); assert not current['kfd_clients'],current
        previous=[]
        if registry.exists(): previous=[json.loads(line) for line in registry.read_text().splitlines()]
        assert not previous or previous[-1]['event']=='release','Previous window not released'
        def append(obj):
            with registry.open('a') as f:
                f.write(json.dumps(obj,separators=(',',':'))+'\n'); f.flush(); os.fsync(f.fileno())
        admitted=dict(event='admit',run_id=P['run_id'],at=now(),boot=P['boot'],lease=identity,
                      supervisor=proc(os.getpid()),plan_sha256=digest(PLAN),bootstrap=bootstrap,preflight=current)
        write('admission.json',admitted); append(admitted)
        status=None; reason=None; child=None; cpu=[]
        with (OUT/'gpu.stdout').open('xb') as stdout,(OUT/'gpu.stderr').open('xb') as stderr:
            child=subprocess.Popen([str(executable)],cwd=ROOT,stdout=stdout,stderr=stderr,start_new_session=True)
            child_id=proc(child.pid); write('child.json',child_id)
            start=time.monotonic()
            try:
                while child.poll() is None:
                    observation=probe(); cpu+=observation['cpu_celsius']
                    if any(pid!=child.pid for pid in observation['kfd_clients']): raise RuntimeError('Foreign KFD client observed')
                    if time.monotonic()-start>P['timeout_seconds']: raise TimeoutError('KDA component timeout')
                    time.sleep(0.1)
            except BaseException as exc:
                reason=repr(exc)
                if child.poll() is None:
                    # Only this exact owned process/session; never foreign clients.
                    assert proc(child.pid)==child_id or proc(child.pid)['start']==child_id['start']
                    os.killpg(child.pid,signal.SIGTERM)
                    try: child.wait(timeout=3)
                    except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL)
            status=child.wait()
        write('command.json',dict(command=[str(executable)],exit_code=status,guard_reason=reason,finished=now(),cpu_peak=max(cpu) if cpu else None))
        assert proc(child.pid) is None,'Owned child not retired'
        # A standalone C fixture has no subprocesses. Still scan its whole group.
        groups=[info for d in Path('/proc').iterdir() if d.name.isdecimal()
                if (info:=proc(int(d.name))) and info['group']==child.pid]
        assert not groups,groups
        after=probe(); write('postflight.json',after); assert not after['kfd_clients'],after
        artifacts={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}
        write('collection.json',dict(at=now(),artifacts=artifacts,verified=all(digest(OUT/p)==h for p,h in artifacts.items())))
        release=dict(event='release',run_id=P['run_id'],at=now(),boot=P['boot'],lease=identity,child_retired=True,group_retired=True,
                     global_kfd_clients=after['kfd_clients'],actual_exit_code=status,collection_sha256=digest(OUT/'collection.json'))
        write('release.json',release); append(release)
        fcntl.flock(fd,fcntl.LOCK_UN)
        print(json.dumps(release)); return status if status and status>0 else (1 if status or reason else 0)
    finally: os.close(fd)

if __name__=='__main__': raise SystemExit(main())
