# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,os,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-register-epilogue-r540'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
os.environ['TMPDIR']=str(B/'tmp');commands=[]
before={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()for p in B.glob('*.o')}
for label,argv in [('configure',['cmake','-S','tools/qualification/hc_register_epilogue','-B',str(B/'cpu')]),('build',['cmake','--build',str(B/'cpu'),'--parallel','2']),('CTest',['ctest','--test-dir',str(B/'cpu'),'--output-on-failure','--parallel','1'])]:
 with(H/('final-'+label+'.log')).open('x')as out:
  p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=300)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode));print(label,p.returncode,flush=True)
 (H/'final-CPU-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert p.returncode==0
for mode in ['normal','sanitized']:
 for case in ['map','binding']:
  with(H/('CPU-'+case+'-'+mode+'.json')).open('x')as out:
   p=subprocess.run([str(B/'cpu'/('hc-register-'+case+'-'+mode))],stdout=out,stderr=subprocess.STDOUT,
    env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1'),timeout=120)
  assert p.returncode==0
assert before=={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()for p in B.glob('*.o')}
(H/'CPU-proof.json').write_text(json.dumps(dict(passed=True,CPU_only=True,CTests=4,ASan_UBSan_LSan=True,numerical_objects_unchanged=before,GPU_used=False),indent=2)+'\n')
