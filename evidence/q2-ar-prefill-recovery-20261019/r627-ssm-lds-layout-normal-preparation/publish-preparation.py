# SPDX-License-Identifier: MIT
"""Publish actual source/build checks separately from pending GPU delivery."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');compat=read(H/'compatibility-result.json')
assert b['passed'] and compat['passed'] and not b['GPU_used'] and not compat['GPU_used']
for path,want in b['source_sha256'].items():assert sha(R/path)==want,path
for pin in [*b['archives'].values(),*b['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name in ('host-commands.json','build-commands.json','compatibility-commands.json'):
    assert all(x['actual_exit_code']==0 for x in read(H/name))
thermal=[read(H/name/'result.json') for name in ('CPU-thermal','model-build-thermal','compatibility-thermal')]
assert all(x['exit_code']==x['child_exit_code']==0 and x['reason'] is None for x in thermal)
binding=R/'build/q2-ssm-lds-layout-normal-r627/source-binding/result.json'
assert read(binding)['passed'] and len(read(binding)['cases'])==10
(H/'build-binding-result.json').write_bytes(binding.read_bytes())
for name,path in [('host-last-tests.log','host'),('numerical-last-tests.log','numerical-qualifier'),('historical-last-tests.log','historical-owner')]:
    source=R/'build/q2-ssm-lds-layout-normal-r627'/path/'Testing/Temporary/LastTest.log'
    (H/name).write_bytes(source.read_bytes())
compiler=subprocess.run(['/opt/rocm/llvm/bin/clang++','--version'],capture_output=True,check=True)
(H/'compiler-version.log').write_bytes(compiler.stdout+compiler.stderr)
extra=['third_party/gufo/qwen-f16-projection-port.json','tools/qualification/ssm-lds-colour-probe.hip',
       'tools/qualification/ssm-lds-colour-compose.py','tools/qualification/ssm-lds-colour-layout.h']
receipt=dict(schema='lie.qwen.ssm-lds-layout-normal-preparation.v1',passed=True,
    GPU_used=False,model_inference=False,performance_measured=False,
    source_default_enabled_for_qualified_gfx1151_prefill=True,
    selected_normal_artifact_changed=False,actual_normal_GPU_launch_verified=False,
    normal_delivery_qualification_pending=True,
    accepted_candidate='R623 K32-dependent SSM LDS layout',
    accepted_model_receipt='docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json',
    source_body_projection=read(H/'source-body-projection.json'),
    numerical_instance_shared_with_qualifier=True,
    same_qualified_candidate_full_function_and_metadata=True,
    all25_old_GPU_functions_and_metadata_preserved=True,
    other35_complete_GPU_images_preserved=True,
    public_host_ABI_and_other11_host_entries_preserved=True,
    private_host_wrapper_removed_from_normal_product=True,
    shared_bench_server_core_and_fatbin=True,
    new_C17_route='LIE_QWEN_F16_CONV_LDS_COLOUR',
    C17_selector='lie_qwen_ssm_lds_layout_plan',
    source_eligibility='Optimized gfx1151;rows2048,M16384,K2560,channels10240,taps4;original Q8 buffer span,16B I/O alignment,all checked spans disjoint;tile128/tails/other shapes retain existing fallback.',
    no_retry_after_selected_enqueue_failure=True,normal_has_no_private_environment_override=True,
    CTests=dict(normal_delivery=55,shared_qualifier=5,historical_C17_clients=20,total=80),
    production_CMake_owner_configurations=10,expected_invalid_configurations=4,
    compiler_version_log_sha256=sha(H/'compiler-version.log'),
    build_receipt_sha256=sha(H/'build-receipt.json'),
    compatibility_receipt_sha256=sha(H/'compatibility-result.json'),
    source_sha256={**b['source_sha256'],**{name:sha(R/name) for name in extra}},
    binaries=b['binaries'],archives=b['archives'],shared_fatbin_sha256=b['shared_fatbin_sha256'],
    numerical_image=b['numerical_image'],graph_symbols=b['graph_symbols'],
    inherited_build_info_is_not_new_source_identity=True,
    original_weight_formats_and_ordered_math_preserved=True,new_precision_narrowing=False,
    CPU_peak_C=max(v for x in thermal for v in x['peak_c'].values()),CPU_limit_C=98,
    all_actual_command_exits_preserved=True,
    GPU_window_started=False,selected='R584',MTP_paused=True,future_grant=False,
    next='Qualify normal automatic delivery against saved R584 through one fresh bounded canonical2K-8Kmodel ABBA and separate actual loaded-module/dispatch profiles;reuse accepted R623full256Kcurve,no unchanged long retry.')
(H/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
dest=R/'docs/development/validation/qwen-ssm-lds-layout-normal-preparation-r627-2026-10-30.json'
dest.write_bytes((H/'result.json').read_bytes())
state_path=H.parent/'CURRENT.json';state=read(state_path)
assert state['active_runtime'] is None and state['active_gpu_window'] is None
assert state['latest_release']['label']=='lie-hc-down-buffer-20261030-r626'
assert state['selected'].startswith('R584 ')
state.update(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    latest_completed_block='R627 normal SSM layout source/C17/production-source binding and shared bench-server builds pass;80CPU/sanitizer tests;qualified kernel and all native numerics exact',
    last_completed_block='R627 canonical normal-delivery implementation/build checks complete;actual normal model/launch verification pending',
    last_goal_turn_classification='progress: integrated the accepted SSM layout into canonical source and shared C17 caller;built normal/diagnostic/control clients and verified80tests and exact GPU functions',
    next=receipt['next'],next_action=receipt['next'],next_available_safe_action=receipt['next'],
    owned_gpu_work_remaining=False,
    r627=dict(status='NORMAL_SOURCE_AND_BUILD_VERIFIED_GPU_DELIVERY_PENDING',receipt=str(dest.relative_to(R)),
        receipt_sha256=sha(dest),CPU_CTests=80,GPU_used=False,selected_normal_artifact_changed=False))
state['normal_delivery_pending'].update(remaining='Canonical source,C17 route,production-source binding,normal/control/diagnostic builds and shared bench/server linkage verified by R627;actual normal automatic launch and short matched model acceptance remain.',
    source_and_shared_build_verified=True,preparation_receipt=str(dest.relative_to(R)),
    actual_normal_GPU_launch_verified=False)
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=80,receipt=str(dest.relative_to(R)),selected='R584',actual_normal_GPU_delivery_pending=True)))
