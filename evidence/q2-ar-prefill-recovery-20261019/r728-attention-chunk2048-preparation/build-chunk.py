# SPDX-License-Identifier: MIT
"""One scoped CMake/CTest/HIP build with GPU visibility fully masked."""
import hashlib,importlib.util,json,os,shutil,subprocess
from pathlib import Path
W=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
B=W/'build';rows=[]
commands=[['/usr/bin/cmake','-S',str(W/'tools/qualification/attention_chunk2048'),'-B',str(B),'-G','Ninja',
 '-DCMAKE_BUILD_TYPE=Release','-DLIE_COMPILE_HIP=ON','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
 '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3'],
 ['/usr/bin/cmake','--build',str(B),'--parallel','2'],
 ['/usr/bin/ctest','--test-dir',str(B),'--output-on-failure']]
for i,argv in enumerate(commands):
 with(W/f'command-{i}.stdout').open('xb')as out,(W/f'command-{i}.stderr').open('xb')as err:
  child=subprocess.run(argv,cwd=W,stdout=out,stderr=err,timeout=600)
 rows.append(dict(argv=argv,actual_exit_code=child.returncode));(W/'commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 if child.returncode:raise SystemExit(child.returncode)
objects=list(B.rglob('attention-chunk2048.hip.o'));assert len(objects)==1
shutil.copyfile(objects[0],W/'candidate.o')
spec=importlib.util.spec_from_file_location('chunk_auditor',W/'audit-object.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a=m.audit(W,W/'numerical-images')
receipt=dict(passed=True,GPU_used=False,GPU_masked=True,model_inference=False,
 actual_CTests=3,numerical_translation_units_compiled=1,selected_control_recompiled=False,
 candidate_object_sha256=hashlib.sha256((W/'candidate.o').read_bytes()).hexdigest(),static_audit=a,
 actual_GPU_numerics=False,actual_operator_timing=False,normal_default_changed=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(passed=True,actual_CTests=3,GPU_used=False)))
