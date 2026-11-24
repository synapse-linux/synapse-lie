# SPDX-License-Identifier: MIT
"""Bind one canonical same-binary original-model256K comparison."""
import ast,copy,hashlib,json,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r735-attention-chunk2048-model256k';B=E/'r779-attention-uniform-keys-model-build';C=E/'r777-attention-uniform-keys-component'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'method-draft.json').exists()
bp=read(B/'masked-build-plan.json');assert read(B/'verification.json')['passed']is False and read(B/'verification.json')['external_passed']and read(B/'external-check.json')['passed']and read(B/'post-release-static-review.json')['passed']
w=B/bp['label']/'workspace';b=read(w/'build-receipt.json');assert b['passed']and b['actual_CTests']==19 and not b['numerical_objects_recompiled']and b['executor_object_unchanged']
assert read(w.parent/'independent-review.json')['passed']is False and read(B/'post-release-static-review.json')['original_review_failure_preserved']and read(C/'verification.json')['passed']
for n,pin in b['binaries'].items():assert sha(w/pin['path'])==pin['sha256']
# Copy only final artifacts needed by later scopes; archives/images stay exact.
localbuild=R/'build/attention-uniform-keys-model-r779';localbuild.mkdir(exist_ok=True,parents=True)
for pin in [*b['binaries'].values(),*b['archives'].values()]:
 source=w/pin['path'];target=localbuild/source.name;assert not target.exists()or sha(target)==pin['sha256'];
 if not target.exists():shutil.copyfile(source,target)
 assert sha(target)==pin['sha256']
for n in ['core-case.py','walk-review.py','review.py','profile-review.py','storage-inspect.py','window_progress.py','created-storage.json','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py','window-runner.py','test-method.py','test-freeze.py']:
 text=(O/n).read_text().replace('lie-q2-attention-chunk2048-model256k-20261105-r735','lie-q2-attention-uniform-keys-model256k-20261106-r780').replace('synapse-lie.attention-chunk2048-model256k.v1','synapse-lie.attention-uniform-keys-model256k.v1').replace('LIE_DIAG_ATTENTION_CHUNK2048','LIE_DIAG_ATTENTION_UNIFORM_KEYS').replace('WmmaTaggedChunk2048Kernel','WmmaTaggedUniformKeysKernel')
 text=text.replace('all38_selected_GPU_images_exact','all39_selected_GPU_images_exact').replace('actual_host_call_chain_verified','static_shared_call_chain_bound').replace('actual_early_late_compact_tag_attention_launches_verified','actual_early_late_complete_chunk_attention_launches_verified')
 (H/n).write_text(text)
(H/'launch-window.py').write_bytes((E/'r720-attention-tagged-normal-model256k/launch-window.py').read_bytes())
# Distinguish exact selected tagged control, complete-chunk candidate and dense native.
pf=H/'profile-review.py';s=pf.read_text().replace("assert not any('WmmaQkTaggedAttentionKernel' in row['Kernel_Name']for _,_,row in decode)","assert not any(any(stem in row['Kernel_Name']for stem in ('WmmaQkTaggedAttentionKernel','WmmaTaggedUniformKeysKernel'))for _,_,row in decode)")
s=s.replace("or 'WmmaQkTaggedAttentionKernel' in n}","or 'WmmaQkTaggedAttentionKernel' in n or 'WmmaTaggedUniformKeysKernel' in n}")
s=s.replace('compact_tag_selected','complete_chunk_selected').replace('compact_tag_calls','chunk_specialized_calls').replace('tagged_early_calls','specialized_early_calls').replace('actual_compact_tag_launch_verified','actual_complete_chunk_launch_verified');pf.write_text(s)
# CPU discrimination reuses the actual selected R758 ON trace as the new parent.
test=H/'test-method.py';s=test.read_text().replace("closed=E/'r720-attention-tagged-normal-model256k'","closed=E/'r758-q8-cu-normal-model256k'");test.write_text(s)
old=read(O/'window-plan.json');p=copy.deepcopy(old);current=read(E/'r720-attention-tagged-normal-model256k/window-plan.json')
for key in ['predecessor','previous_registry_event','previous_registry_sha256','method_checks_sha256','analysis_source_sha256','predecessor_artifact_hashes','predecessor_pending','predecessor_pending_plan_sha256']:p.pop(key,None)
native=current['candidate_attention_kernel'];early=current['candidate_early_kernel'];private=native.replace('WmmaQkTaggedAttentionKernel','WmmaTaggedUniformKeysKernel');private_early=early.replace('WmmaQkTaggedAttentionKernel','WmmaTaggedUniformKeysKernel')
component=read(C/'result.json');images=component['imported_images']
source=read(B/'workspace-inputs.json');source_sha={n:pin['sha256']for n,pin in source.items()if n.startswith(('include/','src/','tools/','kernels/'))}
assert all(sha(R/n)==want for n,want in source_sha.items())
p.update(label='lie-q2-attention-uniform-keys-model256k-20261106-r780',schema='synapse-lie.attention-uniform-keys-model256k.v1',method_only_draft=True,
 native_attention_kernel=native,native_early_kernel=early,candidate_attention_kernel=private,candidate_early_kernel=private_early,
 expected_image=images,control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 hip_fatbin_sha256=b['shared_fatbin_sha256'],control_hip_fatbin_sha256=b['shared_fatbin_sha256'],
 base_preparation_receipt=str((w/'build-receipt.json').relative_to(R)),base_preparation_receipt_sha256=sha(w/'build-receipt.json'),build_receipt_sha256=sha(w/'build-receipt.json'),
 base_acceptance_receipt='evidence/q2-ar-prefill-recovery-20261019/r777-attention-uniform-keys-component/result.json',
 prior_component_qualification=dict(receipt='evidence/q2-ar-prefill-recovery-20261019/r777-attention-uniform-keys-component/result.json',sha256=sha(R/'evidence/q2-ar-prefill-recovery-20261019/r777-attention-uniform-keys-component/result.json'),full_elements_bit_exact=176615424,changed_input_graph_replays=9,mixed_operator_result_retained=True,actual_identical128K_regression_retained=True,operator_losses_and_both_orders_retained=True),
 component_verification_sha256=sha(C/'verification.json'),loaded_module_audit_sha256=sha(w/'build-receipt.json'),loaded_module_audit_scope='All39 selected images+exact R777candidate statically verified in all three clients;require both target whole images resident in both arms. No full runtime module inventory claim.',
 binary_source_sha256_at_build=source_sha,current_source_sha256=source_sha,source_sha256=source_sha,binary_or_kernel_rebuilt=True,numerical_GPU_objects_recompiled=False,executor_recompiled=False,host_model_relinked=True,original_frozen_build_review_passed=False,independent_post_release_artifact_review_sha256=sha(B/'post-release-static-review.json'),
 variant_environment_variable='LIE_DIAG_ATTENTION_UNIFORM_KEYS',selector='Existing shared C17 ordinary-prefill sparse PP2048 request/view owner;candidate scalarizes only uniform integer key metadata;runtime query geometry stays. Both arms materialize exact parent/private handles and preserve sticky failures. Other phases/tails/shapes remain unchanged.',
 hypothesis='Measure the exact R777 GPU-qualified uniform integer attention metadata through the unchanged current R757 executor and shared C17 entry. Retain all small positives and losses. No arithmetic/precision/cache change,context cutoff or minimum gain floor.',
 isolation='Same exact R779 binary/path OFF/ON. Original physical corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0 and unchanged snapshots. Two256K/TG1profiles,two full process warmups,four full ABBA walks. NormalR757 selected.',
 qualification=dict(preparation='R77919CPU/sanitizer/linked-handle tests plus corrected independent saved-artifact review;three clients share40exact GPU images,all39selected images retained,executor unmodified.',numerics='R77729fullpairs/176615424exact elements,nine graphs,FP64/37hashes/full replay. Require all768 new full128-ID model streams to match fixed native reference.',launch='12dense first-chunk calls unchanged;372early+1152late tagged calls in control become integer-uniform only in ON. Both whole target images resident in both arms;all other geometry and AR counts exact.'),
 normal_selected='R757',selected_normal_build_unchanged='build/q8-cu-normal-r757',
 control_is_saved_selected_R584=False,control_is_current_R757_numeric_control=True,
 predecessor_pending=bp['label'],predecessor_pending_plan_sha256=sha(B/'masked-build-plan.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all39_selected_GPU_images_exact=True,accepted_full_function_metadata_exact=True,static_shared_call_chain_bound=True,
 host_call_chain_evidence='Exact R757executor/archive preservation,shared C17phase/view tests,three actual linked clients and actual saved-object-address interception. Actual model execution pending.',complete_model_overhead_included=True,
 build_receipt_sha256=sha(w/'build-receipt.json'),binary_sha256=b['binaries']['captured']['sha256'],new_precision_narrowing=False,new_quantization=False,native_attention_kernel=native,candidate_attention_kernel=private,native_dense_kernel=p['native_dense_kernel'],native_early_kernel=early,candidate_early_kernel=private_early,expected_image=images,actual_model_launch_verified=False,model_performance_assessed=False)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
identity=read(w/'masked-private-captured.stdout');p['expected_build_info']={'qwen-control':identity,'qwen-candidate':identity}
local={}
for n,path in old['local_inputs'].items():
 if n=='qwen-bench':local[n]=str((localbuild/'synapse-lie-bench-captured').relative_to(R))
 elif n.startswith('expected-'):
  role=n.removeprefix('expected-').removesuffix('.hsaco');candidates=[x for x in(w/'model-images-bench').glob('*.hsaco')if sha(x)==images[role]['sha256']];assert len(candidates)==1;dest=H/n;shutil.copyfile(candidates[0],dest);local[n]=str(dest.relative_to(R))
 elif (H/n).exists():local[n]=str((H/n).relative_to(R))
 else:assert sha(R/path)==old['staged_sha256'][n];local[n]=path
p['local_inputs']=local;p['staged_sha256']={n:sha(R/f)for n,f in local.items()};p['staged_sizes']={n:(R/f).stat().st_size for n,f in local.items()}
# The strict finite scope changes; all keeper helpers/main/stage inventory stay exact.
runner=H/'window-runner.py';s=runner.read_text();tree=ast.parse(s);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');node=next(n for n in fn.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets));keys=set(ast.literal_eval(node.value));lines=s.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)})+'\n'];runner.write_text(''.join(lines))
assert p['variant_environment_variable']=='LIE_DIAG_ATTENTION_UNIFORM_KEYS'
assert 'WmmaTaggedChunk2048Kernel'not in p['candidate_attention_kernel']
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n');print(json.dumps(dict(prepared=True,GPU_used=False,cases=8,frontiers=128,model_build='R779')))
