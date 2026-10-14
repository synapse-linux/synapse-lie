#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Own CPU-only .157 checks. Does not acquire a GPU lease or open a GPU device."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent
BOOT = '8b9cbb46-c7d4-47c3-b5cc-32e1fdad0653'
LEASE = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/root-terminal-bench-r16/client.lock')
MODEL = Path('/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identity(path):
    s = path.stat()
    return {k:getattr(s,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns')}


def save(name, value):
    (RUN/name).write_text(json.dumps(value,indent=2)+'\n')


def command(label, argv, env=None):
    record = dict(command=argv, started=now())
    with (RUN/(label+'.stdout')).open('w') as out, (RUN/(label+'.stderr')).open('w') as err:
        child = subprocess.Popen(argv,cwd=ROOT,stdout=out,stderr=err,env=env,start_new_session=True)
        record['pid'] = child.pid
        record['proc_start'] = Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        try:
            record['exit_code'] = child.wait(timeout=120)
        except subprocess.TimeoutExpired:
            record['timeout'] = True
            os.killpg(child.pid,signal.SIGKILL)
            record['exit_code'] = child.wait()
    record['finished'] = now()
    save(label+'.json',record)
    print(json.dumps(dict(step=label,exit_code=record['exit_code'])),flush=True)
    return record['exit_code'] == 0


def main():
    assert str(RUN).startswith('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/glm53-cpu-')
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT
    manifest = json.loads((ROOT/'source-manifest.json').read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    # Existing coordination inode: never truncate or recreate a lease.
    fd = os.open(LEASE,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        s = os.fstat(fd)
        assert (s.st_dev,s.st_ino) == (54,4486194)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before = identity(MODEL)
        assert before == json.loads((ROOT/'config/glm53-compatibility-audit.json').read_text())['model_identity']
        save('admission.json',dict(scope='CPU-only parser/state fixtures and bounded catalog read',
            boot=BOOT,pid=os.getpid(),lease=[s.st_dev,s.st_ino],at=now(),gpu_admission=False,model_before=before))
        ok = True
        for label, sanitized in [('debug',False),('asan',True)]:
            build = RUN/('build-'+label)
            env = os.environ.copy()
            if sanitized:
                env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
            steps = [('configure',['cmake','-S',str(ROOT/'cmake/glm53'),'-B',str(build),
                '-DCMAKE_BUILD_TYPE=Debug','-DLIE_SANITIZERS='+('ON' if sanitized else 'OFF')]),
                ('build',['cmake','--build',str(build),'-j2']),
                ('ctest',['ctest','--test-dir',str(build),'--output-on-failure'])]
            for step, argv in steps:
                if not command(label+'-'+step,argv,env):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            ok = command('original-catalog',[str(RUN/'build-debug/synapse-lie-glm53-inspect'),str(MODEL),'--context','131072'])
        after = identity(MODEL)
        ok = ok and before == after
        save('result.json',dict(ok=ok,finished=now(),model_after=after,model_unchanged=before==after,
            cpu_only=True,tensor_payload_read=False,gpu_access=False,full_model_hash=False))
        artifacts = [p for p in RUN.iterdir() if p.is_file() and p.suffix in ('.json','.stdout','.stderr')]
        for build in ('build-debug','build-asan'):
            for suffix in ('fixtures/results.json','Testing/Temporary/LastTest.log','CMakeCache.txt'):
                p = RUN/build/suffix
                if p.exists(): artifacts.append(p)
        hashes = {str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
        save('artifacts.json',hashes)
        with tarfile.open(RUN/'artifacts.tar.gz','w:gz') as archive:
            for p in artifacts+[RUN/'artifacts.json']: archive.add(p,arcname=str(p.relative_to(RUN)))
        print('AWAIT_COLLECTION',flush=True)
        deadline = time.monotonic()+240
        while not (RUN/'collection.json').exists() and time.monotonic()<deadline:
            time.sleep(0.25)
        collected = (RUN/'collection.json').exists()
        save('release.json',dict(at=now(),cpu_children_complete=True,collected=collected,
            gpu_admission=False,model_unchanged=before==after,success=ok))
        fcntl.flock(fd,fcntl.LOCK_UN)
        return 0 if ok and collected else 1
    finally:
        os.close(fd)


if __name__ == '__main__':
    sys.exit(main())
