# SPDX-License-Identifier: MIT
"""One fixed sealed comparison; preserve child bytes, exit, timeout and raw arrays."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
r=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((r/'plan.json').read_text())
assert index in [0,1,2,3]and p['cases']==['guarded-a', 'aligned-a', 'aligned-b', 'guarded-b']
s=p['component_specs'][index];assert s['comparison_id']==index+1 and s['case']==p['cases'][index]
def sha(path):
 with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(r/s['plan_file'])==s['plan_sha256']
root=r/s['directory'];root.mkdir(exist_ok=False);(root/'loaded-images').mkdir()
shutil.copyfile(r/s['plan_file'],root/'plan.json')
child=json.loads((root/'plan.json').read_text())
for dest,source in s['copies'].items():
 assert Path(dest).name not in ['','..']and not Path(dest).is_absolute()and'..'not in Path(dest).parts
 src=r/source;target=root/dest;shutil.copyfile(src,target)
 target.chmod(0o500 if dest=='fixture'or dest.endswith('.py')else 0o400)
 assert sha(target)==child['staged_sha256'][dest]
env={k:v for k,v in os.environ.items()if not k.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(root/'loaded-images')
argv=['./fixture','--qualify','arrays.bin.gz']
with(root/'fixture.jsonl').open('xb')as out,(root/'fixture.stderr.log').open('xb')as err:
 child=subprocess.Popen(argv,cwd=root,env=env,stdout=out,stderr=err)
 timeout=False
 try:child.wait(timeout=890)
 except subprocess.TimeoutExpired:
  timeout=True;child.terminate()
  try:child.wait(timeout=5)
  except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
(root/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,timed_out=timeout,argv=argv))+'\n')
raise SystemExit(124 if timeout else child.returncode)
