# SPDX-License-Identifier: MIT
"""Bind the complete shared-model comparison to the saved selected reference."""
import ast
import collections
import csv
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent; R=H.parents[2]; E=H.parent
OLD=E/'r570-hc-moe-balanced-model256k'; PRIOR=E/'r578-ssm-q8-address-component'
BUILD=E/'r579-ssm-q8-buffer-model-preparation'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(n,v):(H/n).write_text(json.dumps(v,indent=2)+'\n')
def replace_function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body.rstrip()+'\n'];return ''.join(lines)

assert not(H/'method-draft.json').exists()
receipt=R/'docs/development/validation/qwen-ssm-q8-buffer-model-preparation-2026-10-29.json'
b=read(receipt);build=read(BUILD/'build-receipt.json')
assert b['passed']and b['CPU_CTests']==22 and read(BUILD/'final-checks.json')['passed']
assert b['old24_GPU_functions_and_full_metadata_exact']and b['other35_complete_GPU_images_exact']
assert b['buffer_GPU_function_and_metadata_exact_to_R578']and b['shared_bench_server_captured']
assert not b['normal_default_changed']and not b['actual_model_launch_verified']
for n,d in b['source_sha256'].items():assert sha(R/n)==d,n
control=R/'build/q2-hc-moe-normal-candidate-r509/synapse-lie-bench-captured'
assert sha(control)=='b7cc8bf8303d2abf0ab1e2a2e906c3c2d9c45f9d80e956e0eafc532f655b3a8f'
candidate=R/b['binaries']['captured']['path'];assert sha(candidate)==b['binaries']['captured']['sha256']
p=read(OLD/'window-plan.json');old_label=p['label'];label='lie-ssm-q8-buffer-model256k-20261029-r580'
for n in ['core-case.py','walk-review.py','reference-frontiers.json','created-storage.json',
          'storage-inspect.py','window_progress.py','launch-window.py','drive-window.py','collect.py',
          'external-check.py','replay.py','observe.py','profile-review.py','review.py',
          'test-method.py','test-freeze.py','freeze-plan.py','window-runner.py']:
    (H/n).write_text((OLD/n).read_text().replace(old_label,label))
for role,source in [('parent',BUILD/'selected-images/co00.hsaco'),('candidate',R/build['candidate_image']['path'])]:
    (H/('expected-'+role+'.hsaco')).write_bytes(source.read_bytes())
image={role:dict(sha256=sha(H/('expected-'+role+'.hsaco')),bytes=(H/('expected-'+role+'.hsaco')).stat().st_size)for role in ['parent','candidate']}
private=subprocess.check_output(['c++filt',build['buffer_kernel_symbol']],text=True).strip()
native=private.replace('DenseF16SsmQ8AddressKernel<2, ','DenseF16GEMMKernel<')
assert native!=private and 'DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, true' in native
trace=next((OLD/read(OLD/'window-plan.json')['label']).glob('0-profile-control-262144-profile/**/*_kernel_trace.csv'))
rows=[];started=False
for row in csv.DictReader(trace.open()):
    if '::EmbedKernel('in row['Kernel_Name']:
        if started:break
        started=True
    if started:rows.append(row)
assert sum(x['Kernel_Name']==native for x in rows)==36
boundaries=[x for x in rows if '::SsmConvBoundaryKernel('in x['Kernel_Name']]
assert len(boundaries)==36 and len({x['Kernel_Name']for x in boundaries})==1
boundary=boundaries[0]['Kernel_Name']
geometry_fields=('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z')
assert {tuple(int(x[k])for k in geometry_fields)for x in boundaries}=={(256,1,1,10240,64,3)}
binding=dict(passed=True,shared_frontends=True,old24_GPU_functions_and_full_metadata_exact=True,
    buffer_GPU_function_and_metadata_exact_to_R578=True,other35_complete_GPU_images_exact=True,
    old_C17_core_and_matrix_functions_exact=True,all12_normal_public_numerical_entries_exact=True,
    matched_public_entry_changes=b['matched_public_entry_changes'],actual_host_call_chain_verified=True,
    private_build_only=True,build_receipt_sha256=sha(receipt),
    control_binary_sha256=sha(control),candidate_binary_sha256=sha(candidate),
    native_ssm_kernel=native,candidate_ssm_kernel=private,boundary_ssm_kernel=boundary,
    expected_image=image,new_precision_narrowing=False,new_quantization=False,
    same_executable_and_path=False,process_static_C17_policy=True,
    control_is_saved_selected_R509=True,complete_model_overhead_included=True)
save('binding.json',binding)
for key in ['analysis_source_sha256','method_checks_sha256','predecessor','previous_registry_event',
            'previous_registry_sha256','native_hc_moe_kernel','candidate_hc_moe_kernel']:
    p.pop(key,None)
for s in p['case_specs']:
    s['binary']='qwen-candidate'if s['candidate']else'qwen-control'
p.update(schema='synapse-lie.ssm-q8-buffer-model256k.v1',label=label,method_only_draft=True,
    predecessor_pending=read(PRIOR/'window-plan.json')['label'],
    predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
    base_preparation_receipt=str(receipt.relative_to(R)),build_receipt_sha256=sha(receipt),
    base_acceptance_receipt='docs/development/validation/qwen-ssm-q8-address-component-2026-10-29.json',
    control_binary_sha256=sha(control),candidate_binary_sha256=sha(candidate),
    control_hip_fatbin_sha256='d865d57ee7bfb78e93d414f44778828c81914aad23f6fde18227a52a4b33ef3d',
    hip_fatbin_sha256=b['shared_fatbin_sha256'],expected_image=image,
    native_ssm_kernel=native,candidate_ssm_kernel=private,boundary_ssm_kernel=boundary,
    selector='LIE_DIAG_SSM_Q8_BUFFER',same_binary=False,same_executable_path=False,
    control_is_saved_selected_R509=True,complete_model_overhead_included=True,
    loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'candidate','candidate':'candidate'}},
    private_OFF_module_residency_proven=False,
    loaded_module_audit_sha256=sha(BUILD/'build-receipt.json'),
    loaded_module_audit_scope='R579 shared C17/model:24original SSM functions/fullmetadata,exact R578buffer function/fullmetadata,35other complete GPUimages and old C17functions exact. Saved selected R509 control versus R579 candidate includes complete host integration overhead. Actual model dispatch remains unverified until the new traces.',
    hypothesis='Retain the R578buffer32 complete-operator0.689177% latency benefit in the actual shared-model prefill caller, including every integration cost versus saved selected R509. No minimum-gain cutoff or post-hoc context fit.',
    isolation='Saved selected R509 control versus R579 buffer candidate,identical original physical corpus,context262273,PP2048/chunk2048/TG128,C1 AR/cache0/noMTP. Two separate full256K/TG1traces,two process warmups,four complete2K..256KABBA walks. Profiled times are diagnostic only.',
    qualification=dict(preparation='R579:22host/sanitizer/actual160byte entry tests,exact qualified R578buffer kernel;all native24functions and other35images unchanged.',
        numerics='Full physical input and128output-ID vectors at all768warm/measured frontiers plus two256K/TG1profiles;original stored precision preserved;R578full arrays/FP64/graph qualifier passed.',
        launch='Exactly36SSM projections plus36unchanged convolution boundaries per2048-token chunk;4608each per256Kprofile. Other phase/kernel counts and geometry equal;ordinary AR unchanged.'),
    binary_source_sha256_at_build=b['source_sha256'],source_sha256=b['source_sha256'],
    current_source_sha256=b['source_sha256'],component_verification_sha256=sha(PRIOR/'verification.json'),
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True)
for name in ['qwen-control','qwen-candidate']:p['expected_build_info'][name]=json.loads(b['masked_preflight_identities']['captured'])
spec_body='def expected_specs():\n return '+repr(p['case_specs'])+'\n'
for name in ['review.py','window-runner.py']:
    text=(H/name).read_text();(H/name).write_text(replace_function(text,'expected_specs',spec_body))
for name in ['core-case.py','review.py','test-method.py']:
    text=(H/name).read_text().replace('LIE_DIAG_HC_MOE_BALANCED','LIE_DIAG_SSM_Q8_BUFFER')
    if name=='core-case.py':text=text.replace('same_binary=True','same_binary=False')
    if name=='review.py':
        text=text.replace('synapse-lie.hc-moe-balanced-model256k.v1',p['schema']).replace("v['same_binary']is True","v['same_binary']is False")
        text=text.replace("assert b['passed']and b['shared_frontends']and b['existing_HC_functions_exact']==24","assert b['passed']and b['shared_frontends']and b['old24_GPU_functions_and_full_metadata_exact']")
        text=text.replace("assert b['complete_metadata_exact']and b['unchanged_other_images']==35 and b['existing_C17_functions_exact']==11 and b['matrix_C17_functions_exact']==12","assert b['buffer_GPU_function_and_metadata_exact_to_R578']and b['other35_complete_GPU_images_exact']and b['old_C17_core_and_matrix_functions_exact']")
        text=text.replace("assert b['native_host_entries_exact']==19 and b['actual_host_call_chain_verified']and b['private_build_only'] and b['qualified_candidate_exact']","assert b['all12_normal_public_numerical_entries_exact']and b['actual_host_call_chain_verified']and b['private_build_only']and b['control_is_saved_selected_R509']and b['complete_model_overhead_included']")
        text=text.replace("assert b['control_binary_sha256']==b['candidate_binary_sha256']","assert b['control_binary_sha256']!=b['candidate_binary_sha256']")
        text=text.replace("assert p['same_binary']is True and p['same_executable_path']is True", "assert p['same_binary']is False and p['same_executable_path']is False")
        text=text.replace("['native_hc_moe_kernel','candidate_hc_moe_kernel','expected_image']","['native_ssm_kernel','candidate_ssm_kernel','boundary_ssm_kernel','expected_image']")
        text=text.replace('actual_balanced_launches_verified','actual_buffer_ssm_launches_verified')
    (H/name).write_text(text)
for n in p['local_inputs']:
    if(H/n).exists():p['local_inputs'][n]=str((H/n).relative_to(R))
p['local_inputs'].update({'qwen-control':str(control.relative_to(R)),'qwen-candidate':str(candidate.relative_to(R))})
save('preparation-state.json',p)
print(json.dumps(dict(prepared=True,GPU_used=False,cases=len(p['cases']),same_binary=False,SSM_calls_per_chunk=36,normal_default_changed=False)))
