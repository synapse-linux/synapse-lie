# SPDX-License-Identifier: MIT
"""One owned synthetic fixture; preserve actual exit/timeout and raw output."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
assert sys.argv[2:] == ['0']
plan = json.loads((root/'plan.json').read_text())
assert plan['cases'] == ['fixture'] and plan['case_seconds'] == {'fixture':900}
argv = ['./fixture','--qualify','arrays.bin.gz']
assert plan['fixture_argv'] == argv
env = {key:value for key,value in os.environ.items()if not key.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(root)
with (root/'fixture.stdout.jsonl').open('xb')as output,(root/'fixture.stderr.log').open('xb')as error:
    child = subprocess.Popen(argv,cwd=root,env=env,stdout=output,stderr=error)
    timed_out = False
    try:
        child.wait(timeout=890)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
with (root/'fixture-exit.json').open('x')as stream:
    stream.write(json.dumps(dict(actual_exit_code=child.returncode,timed_out=timed_out,argv=argv))+'\n')
raise SystemExit(124 if timed_out else child.returncode)
