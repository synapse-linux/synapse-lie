# SPDX-License-Identifier: MIT
"""Prepare one same-binary actual-model scope, not GPU admission."""
from pathlib import Path
import ast,hashlib,json,shutil,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;OLD=E/'r586-ssm-q8-buffer-normal8k'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'method-draft.json').exists()
b=read(E/'r588-iq2-global32-model-preparation/build-receipt.json')
assert b['passed']and b['CPU_CTests']==27 and not b['actual_model_launch_verified']
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for name,item in b['binaries'].items():assert sha(R/item['path'])==item['sha256'],name
plan=read(OLD/'window-plan.json')
for key in list(plan):
    if 'ssm_kernel'in key or key in ['full256K_comparison_reused_from','prior_unstarted_method',
            'control_is_saved_selected_R509','candidate_is_normal_default','reference_is_R482_same_binary',
            'retained_normal_reader_owned_bytes','method_checks_sha256','analysis_source_sha256','predecessor']:
        plan.pop(key)
specs=plan['case_specs']
for x in specs[:2]:
    x['name']=x['name'].replace('8192','16384');x['start']=x['maximum']=16384
for key in ['parent','candidate']:
    src=R/b['images']['diagnostic'if key=='parent'else'global32']['path']
    assert sha(src)==b['images']['diagnostic'if key=='parent'else'global32']['sha256']
    shutil.copyfile(src,H/('expected-'+key+'.hsaco'))
prior_plan=read(E/'r587-iq2-weight-address-component/window-plan.json')
previous_review=read(OLD/read(OLD/'window-plan.json')['label']/'independent-review.json')
counts=previous_review['profiles'][1]['chunks'][0]['normalized_prefill_counts'].copy()
old_plan=read(OLD/'window-plan.json')
assert counts.pop(old_plan['native_ssm_kernel'])==36
counts[old_plan['candidate_ssm_kernel']]=36
native=next(n for n in counts if 'RoutedIq2FeatureWideKernel<128>'in n)
candidate=native.replace('RoutedIq2FeatureWideKernel','RoutedIq2WeightGlobal32Kernel')
tail=next(n for n in counts if 'RoutedIq2FixedBoundsKernel<'in n)
long_plan=read(E/'r580-ssm-q8-buffer-model256k/window-plan.json')
long_review=read(E/'r580-ssm-q8-buffer-model256k'/long_plan['label']/'independent-review.json')
late=next(n for n in long_review['profiles'][0]['prefill_counts']if 'RoutedIq2DirectCommitKernel<'in n)
assert counts[native]==counts[tail]==48
plan.update(schema='synapse-lie.iq2-global32-model8k.v1',label='lie-iq2-global32-model8k-20261030-r589',
    base_preparation_receipt='docs/development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json',
    base_acceptance_receipt='docs/development/validation/qwen-iq2-weight-address-decision-2026-10-30.json',
    build_receipt_sha256=sha(R/'docs/development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json'),
    component_verification_sha256=sha(R/'docs/development/validation/qwen-iq2-weight-address-decision-2026-10-30.json'),
    binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=b['source_sha256'],source_sha256=b['source_sha256'],
    control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=b['shared_fatbin_sha256'],hip_fatbin_sha256=b['shared_fatbin_sha256'],
    same_binary=True,same_executable_path=False,candidate_is_normal_default=False,
    control_is_current_R588_diagnostic_OFF=True,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    candidate_requires_no_base_hc_override=True,candidate_requires_no_indexer_override=True,
    cases=[x['name']for x in specs],case_specs=specs,execute_case_indices=list(range(8)),
    case_seconds={x['name']:180 if x['profiled']else 300 for x in specs},
    profile_depths=[16384],new_model_processes=8,fresh_process_warmups=2,profile_tg=1,
    variant_environment_by_arm={'OFF':'0','ON':'1'},selector='private-global32-only;shared-C17-normal-ordinary2048-scope2K..8K',
    hypothesis='Preserve the small qualified original-IQ2 global32 operator benefit in the real shared model,including extra binding/dispatch overhead;normal native tail/AR/late contexts unchanged.',
    isolation='Same R588binary OFF/ON,C1AR/noMTP,PP2048/chunk2048/TG128 corpus-walk-core,RAM0/liveOFF/SSD0,capacity262273,2/4/6/8K;two separate16K/TG1profiles include actual late native fallback;two warmups and ABBA.',
    qualification=dict(preparation='R58827host/sanitizer/source checks,12argument enqueue,exact qualified function/fullmetadata/tables and35other complete images;shared products.',
        launch='192global32 calls in the first four chunks of the ON16Kprofile;192native direct late calls and384native BN64tails;zero candidate in ordinary decode;all other counts/geometries exact.',
        numerics='24complete128-ID warm/measured vectors and two16K/TG1outputs;original physical prefixes and whole selected loaded images;R587complete raw/FP64/graphs retained,not new task-quality assessment.'),
    normal_selected='R584',selected_normal_build_unchanged='build/q2-ssm-q8-buffer-normal-r584',
    normal_default_changed=False,normal_selected_runtime_unchanged=True,no_feature_override=False,
    reference_is_retained_qualified_control=True,reference_is_R482_same_binary=False,
    native_kernel=native,candidate_kernel=candidate,native_tail_kernel=tail,native_late_kernel=late,
    expected_control_2k_counts=counts,iq2_max_compact_rows=2048*10+512*15,
    expected_image={role:dict(bytes=(H/('expected-'+role+'.hsaco')).stat().st_size,
        sha256=sha(H/('expected-'+role+'.hsaco')))for role in ['parent','candidate']},
    loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'candidate','candidate':'candidate'}},
    loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate']},
    loaded_module_audit_scope='Exact R588global32/native numerical bodies/fullmetadata/tables;35other whole images,C17owner/executor exact;runtime proof requires the newly rebuilt R588complete image hashes.',
    loaded_module_audit_sha256=sha(E/'r588-iq2-global32-model-preparation/build-receipt.json'),
    expected_rows_by_point=[2048]*4,
    predecessor_pending=prior_plan['label'],predecessor_pending_plan_sha256=sha(E/'r587-iq2-weight-address-component/window-plan.json'),
    method_only_draft=True,previous_registry_event=None,previous_registry_sha256=None,
    decision_protocol='Retain every signed sample and order stratum;no arbitrary gain floor or fitted context cutoff. Component benefit alone does not admit a default. Classify matched complete model PP and unchanged AR guard separately after all numerical/dispatch/image gates.',
    ordinary_IQ2_wide_automatic_both=True,complete_model_overhead_included=True)
binding=dict(passed=True,shared_frontends=True,diagnostic_product_prepared=True,
    accepted_numerical_functions_and_metadata_exact=True,other35_complete_GPU_images_exact=True,
    original_C17_owner_archives_reused_exact=True,actual_host_call_chain_verified=True,
    existing_normal_context_gate_preserved=True,normal_default_changed=False,
    control_binary_sha256=plan['control_binary_sha256'],candidate_binary_sha256=plan['candidate_binary_sha256'],
    build_receipt_sha256=plan['build_receipt_sha256'],same_binary=True,new_precision_narrowing=False,new_quantization=False,
    native_kernel=native,candidate_kernel=candidate,native_tail_kernel=tail,native_late_kernel=late,
    expected_image=plan['expected_image'],complete_model_overhead_included=True)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
review=(OLD/'review.py').read_text().replace('Frozen original-Q8 SSM shared-model comparison against saved R509; canonical original walks and exact per-chunk dispatch.',
    'Frozen original-IQ2 global32 shared-model comparison;canonical walks and late fallback.')
tree=ast.parse(review);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='expected_specs')
lines=review.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['def expected_specs():\n return '+repr(specs)+'\n'];review=''.join(lines)
review=review.replace("LIE_DIAG_SSM_Q8_BUFFER='0',LC_ALL=", "LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_IQ2_WEIGHT_GLOBAL32='1'if s['candidate']else'0',LC_ALL=")
review=review.replace("v['same_binary']is False","v['same_binary']is True")
start=review.index(" assert p['schema']==");end=review.index(' profiles=[profile_check',start)
review=review[:start]+''' assert p['schema']=='synapse-lie.iq2-global32-model8k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is False
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 for key in ['passed','shared_frontends','diagnostic_product_prepared','accepted_numerical_functions_and_metadata_exact','other35_complete_GPU_images_exact','original_C17_owner_archives_reused_exact','actual_host_call_chain_verified','existing_normal_context_gate_preserved','complete_model_overhead_included','same_binary']:assert b[key]is True,key
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['control_binary_sha256']==b['candidate_binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
 assert not b['new_precision_narrowing']and not b['new_quantization']
 assert p['same_binary']is True and p['same_executable_path']is False and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':'0','ON':'1'}and p['profile_depths']==[16384]
 assert p['reference_is_retained_qualified_control']is True
 for k in ['native_kernel','candidate_kernel','native_tail_kernel','native_late_kernel','expected_image']:assert p[k]==b[k]
'''+review[end:]
review=review.replace(" for v in profiles:assert v['output_ids']==runs[0]['points'][v['depth']//2048-1]['native_output_ids'][:1]", " assert profiles[0]['output_ids']==profiles[1]['output_ids']")
review=review.replace('actual_buffer_ssm_launches_verified=True','actual_global32_launches_verified=True,native_late_fallback_verified=True')
(H/'review.py').write_text(review)
inputs={n:str((H/n).relative_to(R))for n in ['review.py','reference-frontiers.json','profile-review.py','binding.json','expected-candidate.hsaco','created-storage.json','core-case.py','walk-review.py','window_progress.py','storage-inspect.py','expected-parent.hsaco']}
inputs.update({'qwen-control':b['binaries']['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],
    'tokens.json':old_plan['local_inputs']['tokens.json']})
plan.update(local_inputs=inputs,staged_sha256={n:sha(R/path)for n,path in inputs.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in inputs.items()})
text=(H/'window-runner.py').read_text();tree=ast.parse(text);lines=text.splitlines(keepends=True)
spec_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='expected_specs')
scope_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed_node=next(n for n in scope_node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
excluded={'local_inputs','staged_sha256','staged_sizes','runner_source_sha256','launcher_sha256',
 'local_driver_sha256','external_checker_sha256','source_commit','source_has_frozen_uncommitted_qualification_updates',
 'analysis_source_sha256','method_checks_sha256','predecessor_pending','predecessor_pending_plan_sha256',
 'previous_registry_event','previous_registry_sha256','predecessor','method_only_draft'}
fixed={k:v for k,v in plan.items()if k not in excluded}
for node,replacement in sorted([(spec_node,'def expected_specs():\n return '+repr(specs)+'\n'),
        (fixed_node,'    fixed = '+repr(fixed)+'\n')],key=lambda x:x[0].lineno,reverse=True):
    lines[node.lineno-1:node.end_lineno]=[replacement]
(H/'window-runner.py').write_text(''.join(lines))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                 ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    plan[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,method_draft=True,cases=plan['cases'],same_binary=True,
    profile_depth=16384,measured_depths=plan['depths'],staged_files=len(inputs))),flush=True)
