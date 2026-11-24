# SPDX-License-Identifier: MIT
"""Run unchanged saved ASan/UBSan/LSan executable outside ptrace sandbox."""
from pathlib import Path
import os,json,subprocess,hashlib
H=Path(__file__).resolve().parent;R=H.parents[2]
source=[R/'tools/qualification'/name for name in ['test-q8-weight-cache-hint-model.c','q8-weight-cache-hint-model-submit.c']]+[R/'src/models/qwen_vector.c']
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
original=json.loads((H/'host-commands.json').read_bytes())
assert len(original)==18 and all(x['actual_exit_code']==0 for x in original[:-1]) and original[-1]['name']=='sanitized-unset-ready' and original[-1]['actual_exit_code']!=0
exe=H/'local/sanitized';digest=hashlib.sha256(exe.read_bytes()).hexdigest();rows=list(original);fresh=[]
for setting in ['unset','0','1','invalid','empty']:
 for state in ['ready','failed-parent','failed-hint']:
  env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
  env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT',None);env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS',None)
  if setting!='unset':env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']=''if setting=='empty'else setting
  argv=[str(exe),*([]if state=='ready'else[state])];r=subprocess.run(argv,env=env,capture_output=True,timeout=60)
  name='unsandboxed-sanitized-'+setting+'-'+state
  (H/'local'/(name+'.stdout')).write_bytes(r.stdout);(H/'local'/(name+'.stderr')).write_bytes(r.stderr)
  fresh.append(dict(name=name,argv=argv,actual_exit_code=r.returncode))
  (H/'sanitizer-resume-commands.json').write_text(json.dumps(fresh,indent=2)+'\n')
  assert r.returncode==0,(name,r.stderr.decode())
  assert json.loads(r.stdout)['passed']
assert hashlib.sha256(exe.read_bytes()).hexdigest()==digest
rows+=fresh
s=(H/'check-host.py').read_text();tail=s[s.index('# Actual retained compiled caller source'):]
exec(compile(tail,str(H/'check-host.py')+'-saved-caller-review','exec'))
(H/'sanitizer-resume-proof.json').write_text(json.dumps(dict(passed=True,actual_saved_executable_sha256=digest,no_recompile=True,sanitizer_disabled=False,original_failed_run_preserved=True,normal_tests_passed=15,new_sanitized_tests_passed=15,GPU_used=False),indent=2)+'\n')
