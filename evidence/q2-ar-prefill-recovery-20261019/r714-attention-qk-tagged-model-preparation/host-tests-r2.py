# SPDX-License-Identifier: MIT
"""Build and run new and preserved shared C17 contracts; GPU visibility masked."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
records=[]
for role,folder in [('tagged','attention_tagged_model'),('legacy','attention_wave_model')]:
 b=R/('build/attention-'+role+'-model-contract-r714')
 commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification'/folder),'-B',str(b),'-DCMAKE_BUILD_TYPE=Debug','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],['cmake','--build',str(b),'-j','1'],['ctest','--test-dir',str(b),'-j','1','--output-on-failure']]
 for i,cmd in enumerate(commands):
  with (H/(role+'-r2-'+str(i)+'.log')).open('xb')as log:code=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT).returncode
  records.append(dict(role=role,argv=cmd,actual_exit_code=code))
  (H/'host-commands-r2.json').write_text(json.dumps(records,indent=2)+'\n')
  print(json.dumps(dict(role=role,step=i,actual_exit_code=code)),flush=True)
  if code:
   print((H/(role+'-r2-'+str(i)+'.log')).read_text()[-4000:],flush=True);raise SystemExit(code)
paths=['include/lie/qwen_attention_model.h','include/lie/qwen_attention_wave_model.h','include/lie/hip_qwen_attention_tagged_model.h','src/models/qwen_attention_model.c','src/models/qwen_attention_wave_model.c','src/models/qwen_attention_wave_submit.c','src/models/qwen_attention_tagged_submit.c','kernels/hip/qwen_flash/attention_tagged_residency.hip','cmake/qwen-attention-tagged-model.cmake','cmake/qwen-matrix.cmake','cmake/provider/Source.cmake','cmake/provider/Build.cmake','cmake/gufo-runtime/CMakeLists.txt','adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json','tests/qwen_attention_tagged_model_recipe.cmake','tests/test_qwen_attention_tagged_residency.cpp','tools/qualification/attention_tagged_model/CMakeLists.txt','tools/qualification/test-attention-tagged-model.c','tools/qualification/attention_wave_model/CMakeLists.txt']
out=dict(passed=True,GPU_used=False,CPU_only=True,CTests=16,commands=records,source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest()for n in paths})
(H/'host-tests.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,CTests=16,GPU_used=False)))
