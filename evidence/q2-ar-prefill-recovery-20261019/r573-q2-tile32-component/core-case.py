# SPDX-License-Identifier: MIT
"""One full-output fixed-operand fixture; preserve its actual exit and timeout."""
import json,os,shutil,subprocess,sys
from pathlib import Path
r=Path(sys.argv[1]);assert sys.argv[2]=='0'
images=r/'loaded-images';images.mkdir()
for role in ('parent','candidate','carry'):
 shutil.copyfile(r/('expected-'+role+'.hsaco'),images/('expected-'+role+'.hsaco'))
env={k:v for k,v in os.environ.items()if not k.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(images)
timeout=False
with(r/'fixture.jsonl').open('xb')as out,(r/'fixture.stderr').open('xb')as err:
 child=subprocess.Popen([str(r/'fixture'),'--qualify',str(r/'arrays.bin.gz')],env=env,stdout=out,stderr=err)
 try:child.wait(timeout=860)
 except subprocess.TimeoutExpired:
  timeout=True;child.terminate()
  try:child.wait(timeout=5)
  except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
(r/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,timed_out=timeout))+'\n')
raise SystemExit(124 if timeout else child.returncode)
