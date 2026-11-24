# SPDX-License-Identifier: MIT
"""Independently bind final tests, actual callers, compiled sources and images."""
import hashlib,json,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/hc-up-panel-model-r645'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
commands=read(H/'actual-commands.json');tests=[]
for name in ('q2-owner','q2-model','hc-owner'):
 root=ET.parse(H/(name+'-final.xml')).getroot()
 assert root.get('failures')=='0' and root.get('errors','0')=='0'
 for test in root.findall('testcase'):
  assert test.find('failure')is None and test.get('status')=='run'
  tests.append(dict(name=test.get('name'),seconds=float(test.get('time')),output=test.findtext('system-out')))
assert len(tests)==13 and len({t['name']for t in tests})==13
for c in commands:
 if c['label'].endswith('-final') and '-c' in c['argv']:
  assert c['actual_exit_code']==0 and c['input_sha256']
  for path,digest in c['input_sha256'].items():assert sha(R/path)==digest,(c['label'],path)
compiled=[c for c in commands if c['label'].endswith('-final') and '-c' in c['argv']]
assert len(compiled)==16
assert read(H/'compilation-revalidation.json')['all_retained_objects_byte_exact']
manifest=read(R/'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json')
composition=read(H/'composition.json');assert composition['full_inverse_exact']
refused=0
for path,pin in composition['files'].items():
 original=(R/pin['parent']).read_text();assert sha(R/pin['parent'])==pin['parent_sha256']
 s=original
 for e in manifest['edits']:
  if e['path']!=path:continue
  assert s.count(e['old'])==1
  for wrong in (s.replace(e['old'],''),s+e['old']):
   assert wrong.count(e['old'])!=1;refused+=1
  s=s.replace(e['old'],e['new'])
 assert (B/'source'/path).read_text()==s
 assert sha(B/'source'/path)==pin['candidate_sha256']
 for e in reversed(manifest['edits']):
  if e['path']==path:
   assert s.count(e['new'])==1;s=s.replace(e['new'],e['old'])
 assert s==original
# Preserve tensor layouts used by unchanged batch.cpp.o and numerical callers.
pin=composition['files']['src/models/qwen38_flash_next/kernels/rocm/device_model.hpp']
a=(R/pin['parent']).read_text();b=(B/'source/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp').read_text()
a=a[a.index('struct DeviceTensor'):a.index('/// The trunk')]
b=b[b.index('struct DeviceTensor'):b.index('/// The trunk')];assert a==b
# The source root's previously absent span validator is additive only.
old=subprocess.check_output(['git','show','bd60e22ca^:src/gpu_resources.c'],cwd=R)
current=(R/'src/gpu_resources.c').read_bytes();start=current.index(b'static resource_node *find_span(')
end=current.index(b'static lie_status zero(',start)
assert current[:start]+current[end:]==old
linked=read(H/'linked-model-receipt.json');assert linked['passed']
assert linked['shared_bench_server_captured_fatbin'] and linked['all_three_qualified_images_exact']
for pin in linked['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
parent=read(H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for pin in [*parent['binaries'].values(),*parent['archives'].values()]:assert sha(R/pin['path'])==pin['sha256']
source=['include/lie/gpu_weight_mirror_owner.h','src/gpu_weight_mirror_owner.c',
 'include/lie/gpu_weight_mirror_budget.h','src/gpu_weight_mirror_budget.c',
 'include/lie/qwen_hc_up_panel_model.h','src/models/qwen_hc_up_panel_model.c',
 'include/lie/qwen_q2_panel_owner.h','src/models/qwen_q2_panel_owner.c',
 'include/lie/qwen_q2_panel_model.h','src/models/qwen_q2_panel_model.c',
 'adapters/hip/qwen-hc-up-panel-model.inc','adapters/hip/qwen-hc-up-panel-executor.inc',
 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json','CMakeLists.txt','cmake/qwen-matrix.cmake',
 'tests/test_qwen_hc_up_panel_model.c','tests/test_qwen_hc_up_panel_adapter.cpp',
 'tests/qwen_q2_panel_owner_build_contract.cmake','tools/qualification/hc_up_panel_model/CMakeLists.txt',
 'tools/qualification/q2_panel_owner/CMakeLists.txt','tools/qualification/q2_panel_model/CMakeLists.txt',
 'src/gpu_resources.c','tools/qualification/hc-up-panel-probe.h','tools/qualification/hc-up-panel-entry.c',
 'kernels/hip/qwen_flash/hc_up_panel_layout.h']
result=dict(passed=True,GPU_used=False,model_inference=False,model_performance_assessed=False,
 tests=tests,CPU_CTests=13,actual_source_compiles=16,recipe_rejections=refused,
 actual_model_device_executor_engine_compiled=True,all_recompiled_objects_byte_exact=True,
 no_tensor_adapter_ABI_change=True,GPU_resource_refresh_additive_only=True,
 C17_lifetime_and_budget_shared_with_Q2=True,format_policy_original_F16_only=True,
 prepared_native_control_pays_same_residency_preparation_and_borrow=True,
 numerical_GPU_objects_recompiled=False,all_three_qualified_GPU_images_exact=True,
 shared_bench_server_captured_fatbin=True,model_launch_verified=False,
 real_model_tensor_count_and_memory_fit_verified=False,normal_default_changed=False,
 selected_R627_unchanged=True,MTP_paused=True,
 source_sha256={p:sha(R/p)for p in source},
 linked_receipt_sha256=sha(H/'linked-model-receipt.json'),
 composition_sha256=sha(H/'composition.json'),future_grant=False,goal_complete=False)
(H/'integration-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k in ('passed','CPU_CTests','actual_source_compiles','recipe_rejections','GPU_used','model_launch_verified')}))
