# SPDX-License-Identifier: MIT
"""Link the exact R710 candidate and selected original object; GPU masked."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

H=Path(__file__).resolve().parent; R=H.parents[2]; P=H.parent/'r712-attention-qk-tagged-preparation'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
a=read(P/'static-audit.json');machine=read(P/'machine-branch-proof.json')
assert a['passed'] and machine['passed'] and machine['negative_machine_controls']==48
for path,digest in a['source_sha256'].items():assert sha(R/path)==digest,path
for pin in a['objects'].values():assert sha(R/pin['path'])==pin['sha256']
B=R/'build/attention-qk-tagged-qualifier-r713'
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/attention_query_group_qualification'),'-B',str(B),
 '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
 '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
 '-DLIE_ATTN_QK_TAGGED_FIXTURE=ON','-DLIE_PARENT_OBJECT='+str(R/a['objects']['selected']['path']),
 '-DLIE_QUERY_OBJECT='+str(R/a['objects']['prune']['path']),'-DPython3_EXECUTABLE=/usr/bin/python3'],
 ['cmake','--build',str(B),'--parallel','1']]
records=[]
for i,cmd in enumerate(commands):
    with(H/f'qualifier-build-{i}.log').open('xb')as log:
        child=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    records.append(dict(argv=cmd,actual_exit_code=child.returncode))
    (H/'qualifier-build-commands.json').write_text(json.dumps(records,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
from amdgpu_function_isa import function_extent
roles={role:dict(path=str(R/a['images'][kind]['path']),symbol=a['symbols']['late'][key],
 function_sha256=hashlib.sha256(function_extent(R/a['images'][kind]['path'],a['symbols']['late'][key])[2]).hexdigest())
 for role,kind,key in [('parent','selected','native'),('candidate','prune','candidate')]}
binary=B/'lie-attention-qk-tagged-qualify';linked=verify_expected_codeobjects(binary,H/'binary-images',roles)
info=subprocess.run([str(binary),'--build-info'],capture_output=True,check=True)
(H/'masked-build-info.json').write_bytes(info.stdout)
sources=['tools/qualification/attention-query-group-gpu.cpp','tools/qualification/attention_query_group_qualification/CMakeLists.txt',
 'tools/qualification/review-attention-query-group.py','tools/qualification/test-attention-query-group-review.py',
 'tools/qualification/capture-loaded-hip-code.hpp']
record=dict(passed=True,GPU_used=False,numerical_objects_recompiled=False,
 binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size,build_info=json.loads(info.stdout)),
 objects={k:a['objects'][k]for k in ['selected','prune']},
 expected_images={role:a['images'][kind]for role,kind in [('parent','selected'),('candidate','prune')]},
 graph_symbols=a['symbols'],exact_linked_images=linked,
 source_sha256=a['source_sha256']|{p:sha(R/p)for p in sources},
 machine_proof_sha256=sha(P/'machine-branch-proof.json'),actual_GPU_numerics_qualified=False,
 model_inference=False,operator_time_measured=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,numerical_recompile=False,binary=record['binary'])))
