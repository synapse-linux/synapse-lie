# SPDX-License-Identifier: MIT
"""Publish actual shared-model preparation; retain every unexecuted GPU gate."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
tests=read(H/'integration-tests.json');build=read(H/'build-receipt.json');binding=read(H/'binding-checks.json')
assert tests['passed']and build['passed']and binding['passed']
for phase in ['integration','build','binding-final']:
    assert read(H/(phase+'-thermal/result.json'))['exit_code']==0,phase
for phase in ['binding','binding-corrected']:
    assert read(H/(phase+'-thermal/result.json'))['exit_code']==1,phase
changed=[]
for name,want in tests['source_sha256'].items():
    current=sha(R/name)
    if want!=current:changed.append(name)
    assert current==binding['source_sha256'][name],name
assert set(changed)=={'cmake/gufo-runtime/CMakeLists.txt','cmake/qwen-matrix.cmake'}
assert build['source_sha256']==tests['source_sha256']
assert sha(H/'model-executor.cpp')==binding['executor_source_sha256']
for name in ['include/lie/hip_qwen_q2_reuse4_model.h','src/models/qwen_q2_reuse4_submit.c',
             'kernels/hip/qwen_flash/q2_reuse4_residency.hip','adapters/gufo-state/qwen-q2-reuse4-model-entry-edits.json']:
    assert sha(R/name)==build['source_sha256'][name]
for pin in [*build['binaries'].values(),*build['archives'].values(),build['candidate_image'],build['qualified_object']]:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
assert build['all37_current_GPU_images_exact']and build['qualified_R660_candidate_full_image_exact']
assert not build['numerical_GPU_object_recompiled']and not build['normal_default_changed']
for row in build['commands']:assert row['actual_exit_code']==0,row['label']
out=dict(schema='lie.qwen.q2-reuse4-model-preparation.v1',passed=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_uncommitted_qualification_updates=True,GPU_used=False,model_inference=False,
    performance_assessed=False,actual_model_launch_verified=False,normal_default_changed=False,
    private_instance='R659/R660 original Q2_K reuse-aware CTA traversal',
    reference_source='kernels/hip/qwen_flash/routed.hpp:RoutedQ2HalfStorageKernel',
    runtime_caller='shared Executor::Moe -> lie_qwen_q2_reuse4_model_submit -> retained lie_qualify_q2_reuse4',
    model_source_recipe='adapters/gufo-state/qwen-q2-reuse4-model-entry-edits.json',
    shared_C17_owner=True,bench_and_server_use_same_model_archive=True,
    exact_borrowed_bindings_and_stream=True,no_allocation_wait_or_new_thread=True,
    equal_candidate_module_residency_both_arms=True,no_fallback_after_accepted_failure=True,
    ordinary_2048_row_phase_shape_gate_reused=True,session_signatures_unchanged=True,
    MTP_vision_and_speculative_guards_preserved=True,concurrent_throughput_qualified=False,
    actual_CTests=3,normal_and_sanitized_C17_owner=True,native_fallback_recordings_per_mode=30,
    missing_binding_refusals_per_mode=9,source_recipe_refusals=3,object_pin_refusals=5,
    actual_runtime_CMake_binding=True,clean_full_product_build_claimed=False,
    all37_current_GPU_images_exact=True,extra_GPU_images=1,extra_image_exact_R660=True,
    host_residency_wrapper_has_no_device_module=True,numerical_GPU_object_recompiled=False,
    public_execution_ABI=6,source_finalization=dict(
        changed_after_initial_compile_checks=changed,
        compiled_source_bytes_unchanged=True,
        binding_only_changes='Explicit existing numerical include directory and provenance receipt membership; finalized actual runtime configure passes',
        final_binding_sha256=sha(H/'binding-checks.json')),
    retained_setup_failures=['initial-binding-failure.json','second-binding-failure.json'],
    build_receipt_sha256=sha(H/'build-receipt.json'),integration_tests_sha256=sha(H/'integration-tests.json'),
    binding_checks_sha256=sha(H/'binding-checks.json'),source_sha256=binding['source_sha256'],
    actual_compiled_executor_sha256=sha(H/'model-executor.cpp'),
    canonical_private_executor_sha256=binding['executor_source_sha256'],
    binaries=build['binaries'],archives=build['archives'],candidate_image=build['candidate_image'],
    qualified_object=build['qualified_object'],hip_fatbin_sha256=build['hip_fatbin_sha256'],
    selected_normal_build='build/ssm-grid4-normal-r654',MTP_optimization_paused=True,
    open_gates=['Fresh frozen GPU original-model scope and live gates','Trace actual private OFF/ON model launches and both loaded images',
        'Original-model PP2048/chunk2048/TG128 C1 AR corpus-walk ABBA with all phase/context counterevidence',
        'Full-context qualification and automatic shared normal delivery of a measured benefit'],
    future_grant=False,goal_complete=False)
put(H/'result.json',out);target=R/'docs/development/validation/qwen-q2-reuse4-model-preparation-r661-2026-10-31.json';put(target,out)
path=E/'CURRENT.json';raw=path.read_bytes()
assert raw==subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(R))],cwd=R)
state=json.loads(raw);assert state['selected_build']==out['selected_normal_build']and state['active_gpu_window']is None
keys=['latest_completed_block','next','next_CPU_action','r661']
put(H/'campaign-state-before-R661.json',dict(source_commit=out['source_commit'],sha256=hashlib.sha256(raw).hexdigest(),fields={k:state.get(k)for k in keys}))
state['latest_completed_block']='R661 private shared C17 model caller/build ready:3 CTests,actual runtime binding,all37 native images plus exact R660 image,3 client links;original-model GPU/performance gate open.'
next_action='Freeze the private R661 original-model C1 PP2048/TG128 ABBA screen against the latest R660 release;verify actual OFF/ON launches,loaded images,all samples and phase/context counterevidence before any normal admission.'
state['next']=state['next_CPU_action']=next_action
state['r661']=dict(receipt=str(target.relative_to(R)),receipt_sha256=sha(target),
    status='CPU_AND_LINK_PREPARATION_COMPLETE_MODEL_GPU_GATE_OPEN',scope_is_receipt_not_whole_goal=True)
tmp=path.with_name('CURRENT-R661.tmp');put(tmp,state);tmp.replace(path)
put(H/'campaign-state-reconciliation.json',dict(passed=True,previous_sha256=hashlib.sha256(raw).hexdigest(),
    current_sha256=sha(path),changed_top_level_keys=keys,normal_selection_and_latest_GPU_release_unchanged=True,
    model_GPU_launch_claimed=False,prior_fields_retained='campaign-state-before-R661.json'))
print(json.dumps(dict(passed=True,GPU_used=False,actual_CTests=3,clients_linked=3,
    images_exact=38,original_model_GPU_gate='pending',normal_default_changed=False)))
