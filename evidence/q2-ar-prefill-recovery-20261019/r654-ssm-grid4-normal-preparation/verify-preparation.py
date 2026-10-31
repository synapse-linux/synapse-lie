# SPDX-License-Identifier: MIT
"""Bind the normal preparation to real tests, source generation and linked files."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
h=read(H/'host-checks.json');b=read(H/'build-receipt.json');isa=read(H/'GPU-function-identity.json')
assert h['passed'] and b['passed'] and isa['passed']
assert not h['GPU_used'] and not b['GPU_used']
for row in h['commands']+b['commands']:assert row['actual_exit_code']==0
assert '100% tests passed out of 65' in (H/'CTest.log').read_text()
assert 'Ran 4 tests' in (H/'composition.log').read_text()
binding=read(H/'binding-cases/result.json');assert binding['passed'] and len(binding['cases'])==12
normal=next(x for x in binding['cases'] if x['case']=='normal')
assert normal['HC_panel_owner'] and '-DLIE_QWEN_SSM_GRID4_FIXED_ENABLED=1' in normal['owner_definitions']
hc=read(H/'HC-binding-cases/latest-result.json');assert hc['passed'] and len(hc['cases'])==10
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for name,want in b['generated_sha256'].items():assert sha(R/name)==want,name
for pin in [*b['archives'].values(),*b['binaries'].values(),b['numerical_image']]:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
composition=read(H/'binding-cases/normal/build/lie-ssm-grid4/ssm-grid4-fixed-body.composition.json')
assert composition['canonical_sha256']==sha(R/'kernels/hip/qwen_flash/f16_projection_body.inc')
assert composition['reversible_coordinate_edits']==1 and composition['reverse_projection_exact']
assert not composition['numerical_values_or_order_changed']
assert isa['all_existing_functions_and_metadata_exact']==b['retained_GPU_functions']==27
assert isa['qualified_grid4_function_and_metadata_exact']
assert b['other36_complete_images_exact'] and b['all_other_archive_members_exact']
assert b['one_shared_C17_policy_owner'] and b['shared_bench_server_captured_fatbin']
assert b['no_private_comparison_entry_or_environment_in_normal']
assert not b['normal_GPU_launch_verified'] and b['normal_GPU_model_comparison_pending']
assert b['normal_R648_selected'] and b['MTP_paused']
assert read(H/'host-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==0
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,performance_assessed=False,
    CPU_CTests=65,composition_tests=4,SSM_HC_CMake_cases=12,retained_HC_CMake_cases=10,
    host_checks_sha256=sha(H/'host-checks.json'),build_receipt_sha256=sha(H/'build-receipt.json'),
    full_function_identity_sha256=sha(H/'GPU-function-identity.json'),
    actual_normal_GPU_gate_pending=True,normal_R648_selected=True,MTP_paused=True,future_grant=False,goal_complete=False,
    generated_from_one_canonical_numerical_body=True,shared_bench_server_captured=True,
    plan_layout_bytes=32,preexisting_enum_values_preserved=True,
    additional_verified_source_sha256={n:sha(R/n) for n in [
        'kernels/hip/qwen_flash/f16_projection_body.inc','tools/qualification/hc-up-panel-view.hip',
        'tools/qualification/hc-up-panel-compose.py','include/lie/qwen_ssm_grid.h',
        'tests/qwen_ssm_buffer_delivery_policy.cmake','tools/qualification/test-ssm-grid4-fixed-compose.py']})
(H/'preparation-verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True)
