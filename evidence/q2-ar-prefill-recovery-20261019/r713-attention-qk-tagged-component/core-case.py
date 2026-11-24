# SPDX-License-Identifier: MIT
"""Run the frozen fixture in the keeper's existing owned process group."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((root/'plan.json').read_bytes())
assert p['cases']==['numerical']and index==0
case=root/'numerical';case.mkdir()
raw=(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
(case/'plan.json').write_bytes(raw)
for role in ('parent','candidate'):
    shutil.copyfile(root/p['case_image_files'][role],case/('expected-'+role+'.hsaco'))
for name in p['child_plans']['numerical']['mask_sha256']:shutil.copyfile(root/name,case/name)
argv=p['fixture_argv']['numerical'];assert argv==['../fixture-numerical','--qualify','.']
env={k:v for k,v in os.environ.items()if not k.startswith('LIE_DIAG_')}
with(case/'fixture.stdout.jsonl').open('xb')as output,(case/'fixture.stderr.log').open('xb')as error:
    child=subprocess.Popen(argv,cwd=case,env=env,stdout=output,stderr=error)
    timeout=False
    try:child.wait(timeout=p['case_seconds']['numerical']-10)
    except subprocess.TimeoutExpired:
        timeout=True;child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
(case/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,timed_out=timeout,argv=argv))+'\n')
raise SystemExit(124 if timeout else child.returncode)
