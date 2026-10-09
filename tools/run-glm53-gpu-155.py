#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One bounded .155 GLM GPU command from a frozen plan; preserve every result."""
import argparse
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

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(pid):
    try:
        s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start=int(s[19]),group=int(s[2]),state=s[0])
    except FileNotFoundError:return None

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);a=parser.parse_args()
    plan_path=Path(a.plan).resolve();p=json.loads(plan_path.read_text())
    assert p['schema']=='synapse-lie.glm53-gpu155-window.v1'
    assert p['host']=='192.168.5.155' and p['timeout_seconds']<=1200
    out=ROOT/'evidence'/p['run_id'];assert not out.exists(),'Evidence already exists'
    out.mkdir(parents=True)
    def save(name,obj):
        with (out/name).open('x') as f:
            json.dump(obj,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    def probe():
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        assert boot==p['boot'],'Wrong .155 boot'
        owners=sorted(int(x) for x in os.listdir('/sys/class/kfd/kfd/proc'))
        temps=[]
        for d in Path('/sys/class/hwmon').glob('hwmon*'):
            if (d/'name').read_text().strip()=='k10temp':temps += [int(t.read_text())/1000 for t in d.glob('temp*_input')]
        assert temps and max(temps)<=p['cpu_limit_celsius'],('Thermal guard',temps)
        return dict(at=now(),boot=boot,kfd_clients=owners,cpu_celsius=temps)
    pre=probe();save('preflight.json',pre);assert not pre['kfd_clients']
    for name,h in p['source'].items():assert digest(ROOT/name)==h,name
    command=p['command'];exe=(ROOT/command[0]).resolve()
    assert exe.is_relative_to(ROOT/'.deps') and exe.name in ('test_glm53_numeric_gpu','test_glm53_kda_gpu','synapse-lie-glm53','test_glm53_dsa_gpu','test_glm53_index_wmma_gpu','synapse-lie-bench')
    assert digest(exe)==p['executable_sha256'];command=[str(exe),*command[1:]]
    for item in p.get('host_checks',[]):assert json.loads((ROOT/item).read_text())['exit_code']==0,item
    models={}
    fields=['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns']
    for name,expected in p.get('models',{}).items():
        st=os.stat(name);actual={f:getattr(st,f) for f in fields};assert actual==expected;models[name]=actual
    epoch=Path(p['epoch']);lock=epoch/'gpu.lock';registry=epoch/'runs.jsonl'
    fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW) # Existing acknowledged inode only.
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=os.fstat(fd);lease=dict(device=st.st_dev,inode=st.st_ino);assert lease==p['lease']
        assert (lock.stat().st_dev,lock.stat().st_ino)==(st.st_dev,st.st_ino)
        previous=[json.loads(x) for x in registry.read_text().splitlines()]
        assert previous[-1]['event']=='release' and digest(registry)==p['previous_registry_sha256'],'Registry advanced'
        current=probe();assert not current['kfd_clients']
        def event(obj):
            with registry.open('a') as f:f.write(json.dumps(obj,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
        admit=dict(event='admit',run_id=p['run_id'],at=now(),boot=p['boot'],lease=lease,supervisor=identity(os.getpid()),plan_sha256=digest(plan_path),preflight=current)
        save('admission.json',admit);event(admit)
        reason=None;cpu=[]
        with (out/'command.stdout').open('xb') as stdout,(out/'command.stderr').open('xb') as stderr:
            child=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,start_new_session=True,env=os.environ|p.get('environment',{}))
            ident=identity(child.pid);save('child.json',ident);start=time.monotonic()
            try:
                while child.poll() is None:
                    obs=probe();cpu+=obs['cpu_celsius']
                    assert all(pid==child.pid for pid in obs['kfd_clients']),'Foreign KFD owner observed'
                    if time.monotonic()-start>p['timeout_seconds']:raise TimeoutError('GLM GPU window timeout')
                    time.sleep(0.1)
            except BaseException as exc:
                reason=repr(exc)
                if child.poll() is None:
                    live=identity(child.pid);assert live and ident and live['start']==ident['start']
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
            rc=child.wait()
        save('command.json',dict(command=command,exit_code=rc,guard_reason=reason,cpu_peak=max(cpu) if cpu else None,finished=now()))
        assert identity(child.pid) is None
        groups=[x for d in Path('/proc').iterdir() if d.name.isdecimal() if (x:=identity(int(d.name))) and x['group']==child.pid];assert not groups
        after=probe();save('postflight.json',after)
        # KFD driver teardown may outlive the already-reaped process briefly.
        # Only observe that exact retired child; never treat foreign owners as free.
        if after['kfd_clients']==[child.pid]:
            until=time.monotonic()+3
            while after['kfd_clients']==[child.pid] and time.monotonic()<until:
                time.sleep(0.1);after=probe()
            save('postflight-recheck.json',after)
        assert not after['kfd_clients']
        for name,expected in models.items():
            st=os.stat(name);assert {f:getattr(st,f) for f in fields}==expected,('Changed model identity',name)
        artifacts={x.name:digest(x) for x in out.iterdir() if x.is_file()}
        assert all(digest(out/name)==h for name,h in artifacts.items())
        save('collection.json',dict(at=now(),artifacts=artifacts,verified=True,model_stats_unchanged=True))
        release=dict(event='release',run_id=p['run_id'],at=now(),boot=p['boot'],lease=lease,actual_exit_code=rc,child_retired=True,group_retired=True,kfd_clients=[],collection_sha256=digest(out/'collection.json'))
        save('release.json',release);event(release);fcntl.flock(fd,fcntl.LOCK_UN)
        print(json.dumps(release));return 0 if rc==0 and reason is None else 1
    finally:os.close(fd)
if __name__=='__main__':raise SystemExit(main())
