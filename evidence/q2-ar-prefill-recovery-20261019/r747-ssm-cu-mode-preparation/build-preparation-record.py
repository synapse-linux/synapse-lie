# SPDX-License-Identifier: MIT
"""Retain inspected native ABI and tested export, without claiming a HIP build."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent;ROOT=H.parents[2];Q=ROOT/'tools/qualification'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(Q))
from amdgpu_function_isa import count_function
spec=importlib.util.spec_from_file_location('native_ssm_ABI',Q/'ssm-cu-mode-audit.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
image=H/'native-images/co00.hsaco'
selected=m.roles(m.metadata(image,'/usr/bin/llvm-readelf'),candidate=False)
fixture=read(Q/'ssm_cu_mode/native-ABI-fixture.json')
assert fixture['native_image_sha256']==sha(image) and fixture['native_metadata']==selected
isa={}
for role,row in selected.items():
    text=subprocess.check_output(['/usr/bin/llvm-objdump','--mcpu=gfx1151',
        '--disassemble-symbols='+row['.name'],'-d',str(image)],text=True)
    (H/('build-native-'+role+'-ISA.txt')).write_text(text)
    isa[role]=count_function(image,row['.name'],text)
assert sum(n for op,n in isa['projection']['instructions'].items()if op.startswith('v_wmma_f32_16x16x16_f16'))==64
assert isa['projection']['instructions']['s_barrier']==2
export=read(H/'masked-build-export.json');isolated=read(H/'build-input-check-result.json')
assert export['passed'] and isolated['passed']
assert isolated['package_sha256']==export['package_sha256']==sha(H/'masked-build-workspace.tar.gz')
assert isolated['inventory_sha256']==export['inventory_sha256']==sha(H/'masked-build-inputs.json')
assert read(H/'build-audit-CPU-thermal/result.json')['exit_code']==0
assert read(H/'build-input-CPU-thermal-r1/result.json')['exit_code']==1
assert read(H/'build-input-CPU-thermal-r2/result.json')['exit_code']==0
for name in ('build-ssm.py','prepare-masked-build.py','build-input-checks.py'):
    ast.parse((H/name).read_bytes())
plan=read(H.parent/'r746-q8-cu-mode-model256k/window-plan.json')
for field in ('source_sha256','analysis_source_sha256'):
    for name,want in plan[field].items():assert sha(ROOT/name)==want,name
sources=[Q/'ssm-cu-mode-audit.py',Q/'test-ssm-cu-mode-audit.py',
    Q/'ssm_cu_mode/native-ABI-fixture.json',Q/'ssm_cu_mode/CMakeLists.txt',
    Q/'ssm_cu_mode_component/CMakeLists.txt']
record=dict(passed=True,scope='Local-only native ABI audit and masked-build export preparation',
    new_auditor_CPU_methods=3,corrupt_ABI_or_mode_or_identity_controls=33,
    native_image_sha256=sha(image),actual_native_metadata=selected,actual_native_ISA=isa,
    native_explicit_arguments=dict(projection=12,boundary=7),
    native_kernarg_bytes=dict(projection=160,boundary=304),
    hidden_boundary_arguments=13,CPU_isolated_workspace=isolated,export=export,
    source_sha256={str(p.relative_to(ROOT)):sha(p)for p in sources},
    build_driver_sha256=sha(H/'build-ssm.py'),build_driver_syntax_checked=True,
    actual_HIP_configure_or_build=False,candidate_code_object_available=False,
    candidate_GPU_tested=False,performance_measured=False,
    missing_CPP_input_in_initial_export_preserved=True,normal_default_changed=False,
    current_R746_frozen_sources_unchanged=True,remote_stage=False,GPU_admission=False,future_grant=False)
(H/'build-preparation-result.json').write_text(json.dumps(record,indent=2)+'\n')
p=ROOT/'docs/development/validation/qwen-ssm-cu-mode-build-preparation-r747-2026-11-05.json'
p.write_text(json.dumps(record,indent=2)+'\n')
provenance_path=ROOT/'third_party/gufo/qwen-ssm-cu-mode.json';provenance=read(provenance_path)
provenance['masked_build_preparation']=dict(record=str(p.relative_to(ROOT)),sha256=sha(p),
    isolated_export_checked=True,HIP_compiled=False,GPU_tested=False,remote_stage=False)
provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
state_path=H.parent/'CURRENT.json';state=read(state_path)
assert state['active_window']['label']=='lie-q8-cu-mode-model256k-20261105-r746'
state['latest_prefill_CPU_preparation']['masked_build']=dict(record=str(p.relative_to(ROOT)),
    passed=True,isolated_export_checked=True,candidate_HIP_compiled=False,
    candidate_GPU_tested=False,performance_measured=False,new_remote_work=False)
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,source_files=export['source_files'],
    package_bytes=export['package_bytes'],actual_HIP_build=False,GPU_used=False)))
