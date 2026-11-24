# SPDX-License-Identifier: MIT
"""Publish executed CPU qualifier controls, keeping every GPU gate open."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
x=read(H/'qualification-preparation-result.json')
assert x['passed'] and x['actual_exit_codes']==[0]*5
archive=read(H/'qualification-archive-audit.json')
assert archive['passed'] and archive['unresolved_LIE_symbols']==[]
assert not archive['actual_link_completed']
assert read(H/'qualification-thermal-r2/result.json')['child_exit_code']==0
assert read(H/'qualification-thermal-r1/result.json')['child_exit_code']==1
assert not x['GPU_tested'] and not x['candidate_HIP_compiled']
for path,want in x['source_composition']['source_sha256'].items():
    assert sha(ROOT/'tools/qualification'/path)==want,path
for path,want in x['source_composition']['generated_sha256'].items():
    assert sha(H/'qualification-generated'/path)==want,path
sources=['ssm-cu-mode-qualification-compose.py','test-ssm-cu-mode-qualification.py',
    'ssm_cu_mode_component/CMakeLists.txt','ssm_cu_mode_component/symbols.h.in']
x['implementation_sha256']={str(Path('tools/qualification')/name):sha(ROOT/'tools/qualification'/name)for name in sources}
x.update(CPU_unittest_methods=26,new_method_controls=4,inherited_unittest_methods=22,
    deliberately_wrong_graph_cases=17,changed_composition_anchor_cases=8,
    original_negative_test_failure_retained=True,
    failure_reason='The first dependency corruption assigned its existing value;corrected test changes that value.',
    actual_local_peak_C=max(read(H/'qualification-thermal-r2/result.json')['peak_c'].values()),CPU_limit_C=98,
    frozen_R746_scope_changed=False,normal_default_changed=False,future_grant=False)
x['native_archive_dependencies']=dict(path=str((H/'qualification-archive-audit.json').relative_to(ROOT)),
    sha256=sha(H/'qualification-archive-audit.json'),selected_objects=len(archive['selected_native_members']),
    unresolved_LIE_symbols=[],actual_link_completed=False)
record=ROOT/'docs/development/validation/qwen-ssm-cu-mode-qualification-preparation-r747-2026-11-05.json'
record.write_text(json.dumps(x,indent=2)+'\n')
p=ROOT/'third_party/gufo/qwen-ssm-cu-mode.json';provenance=read(p)
provenance['qualification_harness']=dict(record=str(record.relative_to(ROOT)),sha256=sha(record),
    source=str(Path('tools/qualification')/sources[0]),CPU_tests_passed=True,
    four_distinct_projection_and_boundary_symbols=True,two_distinct_complete_images=True,
    CMake_configured=False,HIP_compiled=False,GPU_tested=False)
p.write_text(json.dumps(provenance,indent=2)+'\n')
p=H.parent/'CURRENT.json';state=read(p)
assert state['active_window']['label']=='lie-q8-cu-mode-model256k-20261105-r746'
state['latest_prefill_CPU_preparation']['qualification_harness']=dict(
    record=str(record.relative_to(ROOT)),CPU_unittest_methods=26,passed=True,
    HIP_compiled=False,GPU_tested=False,performance_measured=False)
p.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_test_methods=26,HIP_compiled=False,GPU_tested=False,new_GPU_job=False)))
