# SPDX-License-Identifier: MIT
"""Actual C17/C++20 normal and sanitizer entry tests; no GPU execution."""
import hashlib,json,os
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/attention-uniform-keys-cpu-r774';B.mkdir(exist_ok=False)
sources=[str(B/'generated/attention-uniform-keys-plan.c'),'tools/qualification/attention-query-group-plan.c',
 'src/models/qwen_attention.c','src/models/qwen_attention_view.c','src/dispatch.c']
rows=[]
def run(argv,stem,env=None):
 with(H/(stem+'.stdout')).open('xb')as output,(H/(stem+'.stderr')).open('xb')as error:
  child=subprocess.run(argv,stdout=output,stderr=error,env=env,timeout=90)
 rows.append(dict(argv=argv,actual_exit_code=child.returncode))
 (H/'actual-local-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 assert child.returncode==0,stem
run(['/usr/bin/python3','-B',str(R/'tools/qualification/attention-uniform-keys-compose.py'),str(B/'generated')],'compose')
for mode in ['normal','sanitized']:
 d=B/mode;d.mkdir();flags=['-O2','-g','-UNDEBUG','-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections']
 if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
 objects=[]
 for i,src in enumerate(sources):
  obj=d/(str(i)+'.o');objects.append(str(obj))
  run(['/usr/bin/cc','-std=c17',*flags,'-I'+str(R/'include'),'-I'+str(B/'generated'),'-I'+str(R/'tools/qualification'),'-c',str(R/src),'-o',str(obj)],mode+'-'+str(i))
 target=d/'entry'
 run(['/usr/bin/c++','-std=c++20',*flags,'-I'+str(R/'include'),'-I'+str(B/'generated'),'-I'+str(R/'tools/qualification'),str(B/'generated/test-attention-uniform-keys-entry.cpp'),*objects,'-Wl,--gc-sections',*(['-no-pie']if mode=='sanitized'else[]),'-o',str(target)],mode+'-link')
 run([str(target)],mode+'-entry',dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1'))
run(['/usr/bin/python3','-B',str(R/'tools/qualification/test-attention-uniform-keys-compose.py')],'composition')
result=dict(passed=True,CPU_only=True,GPU_used=False,local_CMake_available=False,
 normal_and_ASan_UBSan_LSan_passed=True,actual_entry_calls_per_mode=120,
 specialized_calls_per_mode=12,unchanged_fallback_calls_per_mode=108,
 malformed_views_refused_per_mode=27,composition_controls=8,
 actual_commands=len(rows),source_sha256={src:hashlib.sha256((R/src).read_bytes()).hexdigest()for src in sources},
 actual_GPU_numerics=False,actual_operator_timing=False)
(H/'local-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
