# SPDX-License-Identifier: MIT
"""Independent retained-identity/check-scope audit, without a new GPU request."""
import hashlib,importlib.util,json,re,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-reuse4-r659'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
out=read(H/'result.json');a=read(H/'static-audit.json')
assert out==read(R/'docs/development/validation/qwen-q2-reuse4-preparation-r659-2026-10-31.json')
assert out['passed']and not out['GPU_used']and not out['performance_assessed']and not out['model_inference']
assert not out['numerical_GPU_qualified']and not out['normal_default_changed']and not out['goal_complete']
for name,want in out['source_sha256'].items():assert sha(R/name)==want,name
for role in ['binary','native_object','candidate_object']:
    p=a[role];assert sha(R/p['path'])==p['sha256'],p['path']
assert a['original_control_GPU_functions_exact']==42 and a['original_full_metadata_exact']
assert (a['used_VGPR'],a['reserved_VGPR'],a['SGPR'],a['static_LDS_bytes'],a['scratch_bytes'])==(96,96,38,18560,0)
assert a['ISA']['instruction_packets']==2729 and a['native_instruction_packets']==2641
assert a['kernarg_bytes']==100 and a['user_arguments']==13 and a['original12_argument_prefix_exact']
assert a['numerical_opcode_multiset_exact']and a['barrier_count']==8
prior=read(H.parent/'r657-q2-grid4-preparation/static-audit.json')
assert a['native_object']['sha256']==prior['original_object_sha256']
s=importlib.util.spec_from_file_location('reuse4_verify_compose',R/'tools/qualification/q2-reuse4-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
generated,proof=m.compose((R/'kernels/hip/qwen_flash/routed.hpp').read_bytes())
assert generated==(B/'q2-reuse4-generated.hpp').read_bytes()
fixture=m.fixture((R/'tools/qualification/q2-wave-gpu.cpp').read_bytes())
assert fixture==(B/'q2-reuse4-gpu.cpp').read_bytes()
assert sha(B/'q2-reuse4-generated.hpp')==out['composition']['generated_sha256']
log=(H/'CTest-LastTest.log').read_text();assert len(re.findall('^Test Passed\\.$',log,re.M))==6
assert log.count('reuse4_coordinates=21453200')==2
assert read(H/'corrected-host-tests-thermal/result.json')['exit_code']==0
assert read(H/'final-host-tests-thermal/result.json')['exit_code']==8
refused=read(H/'refusal-checks.json');assert len(refused['cases'])==7
assert all(x['expected_refusal']and x['actual_exit_code']!=0 for x in refused['cases'])
root_state=read(H.parent/'CURRENT.json')
assert root_state['selected_build']==out['selected_normal_build']=='build/ssm-grid4-normal-r654'
assert not root_state['owned_gpu_work_remaining']and root_state['active_gpu_window']is None
for name in ['Q2-REUSE4-PREPARATION-R659.md','LATEST-EXPERIMENT-TESTS.md']:
    doc=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'/name
    for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        if '://'not in target and not target.startswith('#'):assert(doc.parent/target.split('#')[0]).exists(),target
checks=dict(passed=True,CPU_only=True,GPU_used=False,all_bound_sources_and_objects_exact=True,
    generated_numerical_body_and_fixture_reproduced=True,six_actual_CTests_verified=True,
    expected_wrong_maps_and_capability_refusals_verified=True,initial_failure_preserved=True,
    prior_selected_build_preserved=True,numerical_GPU_qualified=False,performance_assessed=False,
    model_PP_TG_measured=False,goal_complete=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks))
