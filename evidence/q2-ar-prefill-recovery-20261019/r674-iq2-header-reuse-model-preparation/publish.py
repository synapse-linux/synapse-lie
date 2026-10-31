# SPDX-License-Identifier: MIT
"""Record the actual shared caller checks without claiming a model GPU test."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
tests=read(H/'integration-tests.json');build=read(H/'build-receipt.json');binding=read(H/'binding-checks.json')
assert tests['passed']and build['passed']and binding['passed']
for phase in ['thermal-integration-r3','thermal-model-build-resume','thermal-binding']:
    v=read(H/phase/'result.json');assert v['exit_code']==v['child_exit_code']==0 and v['reason']is None
for phase in ['thermal-integration','thermal-integration-final','thermal-model-build']:
    assert read(H/phase/'result.json')['exit_code']==1
assert len(tests['tests'])==3 and all(x['actual_exit_code']==0 for x in build['commands'])
assert sum(x['expected_exit_code']==x['actual_exit_code']==1 for x in binding['commands'])==4
assert sha(H/'model-executor.cpp')==binding['executor_source_sha256']
assert build['all37_current_GPU_images_exact']and build['qualified_R671_R673_candidate_full_image_exact']
assert not build['numerical_GPU_object_recompiled']and not build['normal_default_changed']
for name,want in build['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*build['binaries'].values(),*build['archives'].values(),build['qualified_object'],build['candidate_image']]:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
after_CTests=[name for name,want in tests['source_sha256'].items()if sha(R/name)!=want]
assert after_CTests==['kernels/hip/qwen_flash/iq2_header_reuse_residency.hip']
after_binding=[name for name,want in binding['source_sha256'].items()if sha(R/name)!=want]
assert after_binding==['third_party/gufo/qwen-iq2-header-reuse-model.json']
source={name:sha(R/name)for name in binding['source_sha256']}
record=dict(schema='lie.qwen.iq2-header-reuse-model-preparation.v1',passed=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    previous_goal_turn='no progress: status recap only; this block implements and verifies the missing shared caller',
    source_has_uncommitted_qualification_updates=True,GPU_used=False,model_inference=False,
    performance_assessed=False,actual_model_launch_verified=False,normal_default_changed=False,
    private_instance='Exact current BN128 raw F16 header reuse R671/R673',
    runtime_caller='shared Executor::MoeExperts gate_up -> lie_qwen_iq2_header_reuse_model_submit -> retained lie_qualify_iq2_feature_header_reuse',
    model_source_recipe='adapters/gufo-state/qwen-iq2-header-reuse-model-entry-edits.json',
    shared_C17_owner=True,bench_and_server_use_same_model_archive=True,
    exact_borrowed_bindings_and_stream=True,no_allocation_wait_or_new_thread=True,
    equal_candidate_module_residency_both_arms=True,no_fallback_after_accepted_failure=True,
    existing_feature_shape_and_normal2K_8K_scope_reused=True,session_signatures_unchanged=True,
    MTP_vision_and_speculative_guards_preserved=True,concurrent_throughput_qualified=False,
    actual_CTests=3,normal_and_sanitized_C17_owner=True,
    qualified_arms_per_mode=8,native_fallback_recordings_per_mode=52,
    null_and_binding_refusals_per_mode=20,source_recipe_refusals=3,object_pin_refusals=4,
    actual_runtime_CMake_binding=True,clean_full_product_build_claimed=False,
    all37_current_GPU_images_exact=True,extra_GPU_images=1,extra_image_exact_R671_R673=True,
    host_residency_wrapper_has_no_device_module=True,numerical_GPU_object_recompiled=False,
    source_finalization=dict(changed_after_CTests=after_CTests,
        reason='Host-only residency bridge needed explicit hip_fp16.h; actual corrected compile/link passes. Tested C17 and recipe sources unchanged.',
        changed_after_binding=after_binding,
        provenance_only='Correct the recorded shared runtime function name to Executor::MoeExperts; source/compile/link inputs unchanged.'),
    retained_setup_failures=['thermal-integration/result.json','thermal-integration-final/result.json','thermal-model-build/result.json'],
    build_receipt_sha256=sha(H/'build-receipt.json'),integration_tests_sha256=sha(H/'integration-tests.json'),
    binding_checks_sha256=sha(H/'binding-checks.json'),source_sha256=source,
    actual_compiled_executor_sha256=sha(H/'model-executor.cpp'),
    binaries=build['binaries'],archives=build['archives'],candidate_image=build['candidate_image'],
    qualified_object=build['qualified_object'],hip_fatbin_sha256=build['hip_fatbin_sha256'],
    selected_normal_build='build/ssm-grid4-normal-r654',MTP_optimization_paused=True,
    open_gates=['Fresh frozen original-model GPU scope and live checks',
        'Actual OFF/ON model launches, equal loaded numerical images and unchanged phase/shape paths',
        'Matched C1 ordinary AR PP2048/chunk2048/TG128 corpus-walk ABBA and all samples',
        'Further context qualification and automatic normal delivery only after measured model benefit'],
    future_grant=False,goal_complete=False)
put(H/'result.json',record)
target=R/'docs/development/validation/qwen-iq2-header-reuse-model-preparation-r674-2026-10-31.json';put(target,record)
path=E/'CURRENT.json';raw=path.read_bytes();state=json.loads(raw)
assert raw==subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(R))],cwd=R)
assert state['selected_build']==record['selected_normal_build']and state['active_gpu_window']is None
keys=['latest_completed_block','next','next_CPU_action','next_action','next_available_safe_action','r674']
put(H/'campaign-state-before-R674.json',dict(source_commit=record['source_commit'],sha256=hashlib.sha256(raw).hexdigest(),fields={k:state.get(k)for k in keys}))
state['latest_completed_block']='R674 private shared C17 IQ2 model caller and three clients ready:3 CTests/sanitizers,actual runtime binding,37 native images plus exact R671/R673 image;model PP/TG gate open.'
next_action='Freeze the exact R674 original-model C1 AR PP2048/chunk2048/TG128 2K..8K ABBA screen against the latest actual release;verify actual OFF/ON launches,loaded images,full outputs and every signed sample before any default selection.'
for key in ['next','next_CPU_action','next_action','next_available_safe_action']:state[key]=next_action
state['r674']=dict(receipt=str(target.relative_to(R)),receipt_sha256=sha(target),status='SHARED_C17_MODEL_CALLER_AND_BUILD_TESTS_COMPLETE_MODEL_GPU_GATE_OPEN',scope_is_receipt_not_whole_goal=True)
put(path,state)
put(H/'campaign-state-reconciliation.json',dict(passed=True,previous_sha256=hashlib.sha256(raw).hexdigest(),current_sha256=sha(path),changed_top_level_keys=keys,normal_selection_and_latest_GPU_release_unchanged=True))
print(json.dumps(dict(passed=True,GPU_used=False,C17_CTests=3,clients_linked=3,exact_images=38,model_PP_TG='pending')))
