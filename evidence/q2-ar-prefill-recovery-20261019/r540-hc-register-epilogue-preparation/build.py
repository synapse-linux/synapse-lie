# SPDX-License-Identifier: MIT
"""Local GPU-masked control/candidate compilation and integer ownership tests."""
from pathlib import Path
import hashlib,json,os,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-hc-register-epilogue-r540'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv,expected=0):
 argv=list(map(str,argv))
 with (H/(label+'.log')).open('x')as out:
  p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode,expected_exit_code=expected))
 (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,p.returncode,flush=True)
 if p.returncode!=expected:raise SystemExit(p.returncode or 1)
base=next(x['argv']for x in json.loads((H.parent/'r509-hc-moe-normal-delivery-preparation/commands.json').read_text())if x['label']=='compile-normal-candidate')
for role,source in [('native','kernels/hip/qwen_flash/hc.hip'),('candidate','tools/qualification/hc-register-epilogue-probe.hip')]:
 argv=base.copy();argv[argv.index('-o')+1]=str(B/(role+'.o'));argv[argv.index('-c')+1]=str(R/source)
 run('compile-'+role,argv)
for value in ['1','2']:
 argv=base.copy();argv[argv.index('-o')+1]=str(B/('invalid-'+value+'.o'))
 argv+=['-DLIE_QUALIFY_HC_REGISTER_EPILOGUE='+value,'-fsyntax-only']
 run('reject-global-'+value,argv,1)
 assert 'Private HC register epilogue must not alter the native translation unit'in(H/('reject-global-'+value+'.log')).read_text()
 assert not(B/('invalid-'+value+'.o')).exists()
run('configure',['cmake','-G','Ninja','-S','tools/qualification/hc_register_epilogue','-B',B/'cpu','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_C_COMPILER=/usr/bin/cc'])
run('build-CPU',['cmake','--build',B/'cpu','--parallel','2'])
run('CTest',['ctest','--test-dir',B/'cpu','--output-on-failure','--parallel','1'])
for mode in ['normal','sanitized']:
 for case in ['map','binding']:
  with(H/('CPU-'+case+'-'+mode+'.json')).open('x')as out:
   p=subprocess.run([str(B/'cpu'/('hc-register-'+case+'-'+mode))],stdout=out,stderr=subprocess.STDOUT,
    env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1'),timeout=120)
  assert p.returncode==0,(mode,case,p.returncode)
print('Local source/CPU build complete;GPU unqualified.',flush=True)
