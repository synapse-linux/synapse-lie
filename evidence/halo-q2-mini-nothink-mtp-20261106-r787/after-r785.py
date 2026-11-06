# SPDX-License-Identifier: MIT
"""Wait for the existing scope, then launch the one owner-requested Mini scope."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
PRIOR=H.parent/'q2-ar-prefill-recovery-20261019/r785-attention-uniform-keys-normal-model256k'


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def main():
    checks=json.loads((H/'host-controls.json').read_bytes())
    assert checks['passed']is True and checks['GPU_used']is False
    for name,digest in checks['source_sha256'].items():assert sha(H/name)==digest,name
    draft=json.loads((H/'plan-draft.json').read_bytes())
    pins={name:sha(H/name)for name in ('after-r785.py','freeze.py','launch-window.py','host-controls.json','plan-draft.json')}
    for name,path in draft['local_inputs'].items():assert sha(ROOT/path)==draft['staged_sha256'][name]
    identity=dict(pid=os.getpid(),start_ticks=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]))
    with (H/'after-r785-start.json').open('x')as output:
        json.dump(dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),identity=identity,
            source_sha256=pins,waiting_for=str(PRIOR/'finish-closed-result.json'),
            scope=draft['label'],GPU_admitted=False,future_grant=False),output,indent=2);output.write('\n')
    started=time.monotonic();next_note=started
    while not (PRIOR/'finish-closed-result.json').exists():
        assert not (PRIOR/'finish-closed-failure.json').exists(),'Previous postprocessing failed; no Mini admission attempted'
        assert time.monotonic()-started<19800,'Previous bounded scope has not closed; no restart or admission attempted'
        if time.monotonic()>=next_note:
            print(json.dumps(dict(event='waiting_for_R785_complete_closure',elapsed_s=round(time.monotonic()-started,1),GPU_used=False)),flush=True)
            next_note=time.monotonic()+30
        time.sleep(1)
    for name,digest in pins.items():assert sha(H/name)==digest,name
    for name,path in draft['local_inputs'].items():assert sha(ROOT/path)==draft['staged_sha256'][name],name
    commands=[]
    for name in ('freeze.py','launch-window.py'):
        argv=[sys.executable,'-B',str(H/name)]
        with (H/(name+'.stdout')).open('xb')as out,(H/(name+'.stderr')).open('xb')as err:
            result=subprocess.run(argv,cwd=ROOT,stdout=out,stderr=err,timeout=300)
        commands.append(dict(name=name,actual_exit_code=result.returncode))
        assert result.returncode==0,commands
    out=dict(passed=True,commands=commands,scope=draft['label'],
        state='DETACHED_LAUNCH_REQUESTED_CHECK_REMOTE_ADMISSION',
        plan_sha256=(H/'window-plan.sha256').read_text().strip(),future_grant=False)
    with (H/'after-r785-result.json').open('x')as output:json.dump(out,output,indent=2);output.write('\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        with (H/'after-r785-failure.json').open('x')as output:
            json.dump(dict(passed=False,error=repr(error),restart_attempted=False),output,indent=2);output.write('\n')
        raise
