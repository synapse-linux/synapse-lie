# SPDX-License-Identifier: MIT
"""Run one frozen synthetic client in the keeper's existing owned process group."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((root/'plan.json').read_bytes())
assert p['cases']==['raw','global32','buffer32'] and 0<=index<3
name=p['cases'][index];case=root/name;case.mkdir()
raw=(json.dumps(p['child_plans'][name],sort_keys=True,indent=2)+'\n').encode()
assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256'][name]
(case/'plan.json').write_bytes(raw)
images=case/'loaded-images';images.mkdir()
for role in ('parent','candidate'):
    source=root/p['case_image_files'][name]
    shutil.copyfile(source,case/('expected-'+role+'.hsaco'))
    shutil.copyfile(source,images/('expected-'+role+'.hsaco'))
argv=p['fixture_argv'][name]
assert argv==['../fixture-'+name,'--qualify','arrays.bin.gz']
env={k:v for k,v in os.environ.items() if not k.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(images)
with (case/'fixture.jsonl').open('xb') as output,(case/'fixture.stderr.log').open('xb') as error:
    child=subprocess.Popen(argv,cwd=case,env=env,stdout=output,stderr=error)
    timeout=False
    try:child.wait(timeout=p['case_seconds'][name]-10)
    except subprocess.TimeoutExpired:
        timeout=True;child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
(case/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,timed_out=timeout,argv=argv))+'\n')
raise SystemExit(124 if timeout else child.returncode)
