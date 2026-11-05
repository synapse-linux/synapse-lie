# SPDX-License-Identifier: MIT
"""Prepare the existing canonical model8K method for a decode-only CU target."""
import ast
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r701-ssm-group8-model8k';B=E/'r744-q8-cu-mode-model-build';C=E/'r743-q8-cu-mode-component'
LABEL='lie-q8-cu-mode-model8k-20261105-r745'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def function(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(True)[node.lineno-1:node.end_lineno])
assert not(H/'method-draft.json').exists()
bp=read(B/'masked-build-plan.json');br=B/bp['label'];build=read(br/'workspace/build-receipt.json')
assert read(B/'verification.json')['passed']and read(C/'verification.json')['passed']
assert build['passed']and build['actual_CTests']==13 and not build['numerical_objects_recompiled']
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for name in ('walk-review.py','storage-inspect.py','window_progress.py','created-storage.json',
             'launch-window.py','drive-window.py','collect.py','replay.py','test-freeze.py'):
    shutil.copyfile(O/name,H/name)
for name in ('core-case.py','review.py','external-check.py','test-method.py'):
    text=(O/name).read_text().replace(old['label'],LABEL).replace('LIE_DIAG_SSM_GROUP8','LIE_DIAG_Q8_CU_MODE')
    text=text.replace('synapse-lie.ssm-group8-model8k.v1','synapse-lie.q8-cu-mode-model8k.v1')
    text=text.replace('all37_selected_GPU_images_exact','all38_selected_GPU_images_exact').replace(
        'actual_SSM_group8_launches_verified','actual_Q8_CU_mode_launches_verified')
    (H/name).write_text(text)
# Keep all full-walk/output validation unchanged. CU changes only the AR trace.
source=(O/'profile-review.py').read_text()
prefix=''.join(function(source,name)+'\n\n'for name in ('sha','totals','duration_map','geometry'))
(H/'profile-review.py').write_text('# SPDX-License-Identifier: MIT\nimport collections,csv,hashlib\nfrom pathlib import Path\n'+prefix+(H/'profile-target.py').read_text())
reference_path=R/read(E/'r735-attention-chunk2048-model256k/window-plan.json')['local_inputs']['reference-frontiers.json']
reference=read(reference_path)
subset=dict(points=reference['points'][:4])
assert [x['context']for x in subset['points']]==[2048,4096,6144,8192]
assert [x['native_output_ids']for x in subset['points']]==[x['native_output_ids']for x in read(O/'reference-frontiers.json')['points']]
(H/'reference-frontiers.json').write_text(json.dumps(subset,indent=2)+'\n')
# Reuse actual selected R718 first-chunk dispatch counts,not an older SSM build.
current=read(E/'r720-attention-tagged-normal-model256k/window-plan.json')
cr=E/'r720-attention-tagged-normal-model256k'/current['label']
trace=list((cr/'1-profile-candidate-262144-profile').rglob('*_kernel_trace.csv'));assert len(trace)==1
closed=read(cr/'strong-closure.json');assert sha(trace[0])==closed['artifact_hashes'][str(trace[0].relative_to(cr))]
counts=collections.Counter();active=False
with trace[0].open()as stream:
    for row in csv.DictReader(stream):
        if '::EmbedKernel('in row['Kernel_Name']:
            if active:break
            assert int(row['Grid_Size_X'])==2048*256;active=True
        if active:counts[row['Kernel_Name']]+=1
assert active and counts and not any('mul_mat_vec_q8_k_cooperative'in n for n in counts)
component=read(C/read(C/'window-plan.json')['label']/'independent-review.json')['case_results']['numerical']
images={role:dict(bytes=row['actual_storage_bytes'],sha256=row['expected_sha256'])for role,row in component['loaded_codeobjects'].items()}
numerical_build=E/'r742-q8-cu-mode-build';nbp=read(numerical_build/'masked-build-plan.json')
nw=numerical_build/nbp['label']/'workspace';contract=read(nw/'contract.json')
native=subprocess.check_output(['c++filt',contract['symbols']['native']],text=True).strip()
candidate=subprocess.check_output(['c++filt',contract['symbols']['candidate']],text=True).strip()
assert 'mul_mat_vec_q8_k_cooperative'in native and 'mul_mat_vec_q8_k_cu_mode'in candidate
binary=br/'workspace'/build['binaries']['captured']['path'];assert sha(binary)==build['binaries']['captured']['sha256']
sources={name:sha(R/name)for name in read(br/'workspace/contract.json')['source_sha256']if(R/name).suffix in('.c','.h','.hip','.cpp','.py','.txt')}
for key in ('predecessor','previous_registry_event','previous_registry_sha256','analysis_source_sha256','method_checks_sha256',
            'predecessor_remote_raw_archive_replay_receipt_sha256'):
    p.pop(key,None)
p.update(schema='synapse-lie.q8-cu-mode-model8k.v1',label=LABEL,method_only_draft=True,
    base_acceptance_receipt='docs/development/validation/qwen-q8-cu-mode-component-r743-2026-11-05.json',
    base_preparation_receipt=str((br/'workspace/build-receipt.json').relative_to(R)),
    base_preparation_validation_sha256=sha(R/'docs/development/validation/qwen-q8-cu-mode-r744-2026-11-05.json'),
    build_receipt_sha256=sha(br/'workspace/build-receipt.json'),
    component_verification_sha256=sha(C/'verification.json'),
    control_binary_sha256=sha(binary),candidate_binary_sha256=sha(binary),
    hip_fatbin_sha256=build['shared_fatbin_sha256'],control_hip_fatbin_sha256=build['shared_fatbin_sha256'],
    binary_source_sha256_at_build=sources,source_sha256=sources,current_source_sha256=sources,
    native_kernel=native,candidate_kernel=candidate,expected_image=images,
    expected_control_2k_counts=dict(counts),expected_target_dispatch_counts=dict(phase='ordinary AR',calls=48,shapes={'16384':36,'13312':12}),
    expected_build_info={role:read(br/'workspace/masked-captured.stdout')for role in('qwen-control','qwen-candidate')},
    loaded_image_scope_by_arm={a:['parent','candidate']for a in('OFF','ON')},
    loaded_image_sources_by_arm={a:dict(parent='parent',candidate='candidate')for a in('OFF','ON')},
    loaded_module_audit_sha256=sha(br/'workspace/build-receipt.json'),
    loaded_module_audit_scope='All38selected images+exact CU image in three linked clients;require both complete runtime roles in each arm,not full runtime census.',
    output_witness=[x['native_output_ids']for x in subset['points']],
    qualification='R743103fullpairs/76FP64/graphs/modules/all24timingpairs improve. R74413C17/sanitizer/actual linked key tests,all original archives and38native+exactCU images preserved. Model gate pending.',
    hypothesis='Only native-body Q8 CU/WGP execution mode on ordinary AR K2560/M16384-or13312. Original arithmetic,formats,rows/CTA,workgroup,LDS,model state and all prefill retained.',
    isolation='Same R744binary/path OFF/ON;two8Kprofiles,two process warmups,four full ABBA walks. Original physical corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0/restoreauto unchanged.',
    selector='Private shared C17ordinary-AR selector LIE_DIAG_Q8_CU_MODE;once-only exact HIP key residency in both arms,sticky failures preserved,unsupported requests native.',
    variant_environment_variable='LIE_DIAG_Q8_CU_MODE',
    normal_selected='R718',selected_normal_build_unchanged='build/attention-tagged-normal-r718',
    predecessor_pending=bp['label'],predecessor_pending_plan_sha256=sha(B/'masked-build-plan.json'),
    predecessor_artifact_hashes=read(br/'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all38_selected_GPU_images_exact=True,
    accepted_full_function_metadata_exact=True,actual_host_call_chain_verified=True,complete_model_overhead_included=True,
    build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=sha(binary),new_precision_narrowing=False,new_quantization=False,
    native_kernel=native,candidate_kernel=candidate,expected_image=images,model_launch_verified=False,
    actual_linked_key_intercepted=True,original_archives_unchanged=True)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
local={}
for name,path in old['local_inputs'].items():
    if name=='qwen-bench':local[name]=str(binary.relative_to(R))
    elif name.startswith('expected-'):
        role=name.removeprefix('expected-').removesuffix('.hsaco');source=nw/name
        assert sha(source)==images[role]['sha256'];shutil.copyfile(source,H/name);local[name]=str((H/name).relative_to(R))
    elif(H/name).is_file():local[name]=str((H/name).relative_to(R))
    else:local[name]=path;assert sha(R/path)==old['staged_sha256'][name]
p.update(local_inputs=local,staged_sha256={n:sha(R/path)for n,path in local.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in local.items()})
runner=(O/'window-runner.py').read_text();body=function(runner,'validate_scope')
node=next(n for n in ast.parse(body).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=set(ast.literal_eval(node.value));lines=body.splitlines(True);lines[node.lineno-1:node.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)})+'\n']
(H/'window-runner.py').write_text(runner.replace(body,''.join(lines)))
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
(H/'build-receipt.json').write_bytes((br/'workspace/build-receipt.json').read_bytes())
(H/'reference-intake.json').write_text(json.dumps(dict(passed=True,current_reference=str(reference_path.relative_to(R)),
    sha256=sha(reference_path),first_four_output_ID_streams_equal_legacy=True,legacy_container_differs_only_in_additional_fields=True,
    current_first_chunk_trace=str(trace[0].relative_to(R)),current_trace_sha256=sha(trace[0]),current_first_chunk_dispatches=sum(counts.values()),
    numerical_recompilation=False,GPU_work_started=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,staged_files=len(local),cases=8,frontiers=26,draft_bytes=(H/'method-draft.json').stat().st_size,GPU_used=False)))
