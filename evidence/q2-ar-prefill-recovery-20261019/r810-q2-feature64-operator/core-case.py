# SPDX-License-Identifier: MIT
"""Run the saved Q2 client; preserve its full arrays, graphs and real exit."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(sys.argv[1]);index=int(sys.argv[2])
p=json.loads((root/'plan.json').read_bytes())
assert p['cases']==['numerical'] and index==0
case=root/'numerical';case.mkdir()
child=p['child_plans']['numerical']
raw=(json.dumps(child,sort_keys=True,indent=2)+'\n').encode()
assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
(case/'plan.json').write_bytes(raw)
for name in child['staged_sha256']:
    source=root/('fixture-numerical' if name=='fixture' else name)
    shutil.copyfile(source,case/name)
    (case/name).chmod(0o500 if name=='fixture' else 0o400)
argv=p['fixture_argv']['numerical']
assert argv==['./fixture','--qualify','arrays.bin.gz']
env={k:v for k,v in os.environ.items() if not k.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(case.resolve())
timed_out=False
with (case/'fixture.stdout.jsonl').open('xb')as out,(case/'fixture.stderr.log').open('xb')as err:
    process=subprocess.Popen(argv,cwd=case,env=env,stdout=out,stderr=err)
    try:process.wait(timeout=p['case_seconds']['numerical']-10)
    except subprocess.TimeoutExpired:
        timed_out=True;process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
(case/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=process.returncode,
    timed_out=timed_out,argv=argv))+'\n')
raise SystemExit(124 if timed_out else process.returncode)
