# SPDX-License-Identifier: MIT
"""Bind one full original-Q2 model comparison to the exact current R714 clients."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r641-attention-wave-model256k';C=E/'r713-attention-qk-tagged-component';B=E/'r714-attention-qk-tagged-model-preparation'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fn(s,name):
 n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==name)
 return ''.join(s.splitlines(True)[n.lineno-1:n.end_lineno])
assert not(H/'method-draft.json').exists()
b=read(B/'build-receipt.json');assert b['passed']and read(B/'publication-check.json')['passed']and read(B/'delivery-verification.json')['passed']
assert read(B/'linked-residency-proof.json')['passed']and read(B/'host-tests.json')['CTests']==16
for name,w in b['source_sha256'].items():assert sha(R/name)==w,name
for pin in [*b['archives'].values(),*b['binaries'].values(),b['qualified_object']]:assert sha(R/pin['path'])==pin['sha256']
component=read(C/'result.json');assert component['passed']and component['exact_saved_CPU_replay']
old=read(O/'window-plan.json');p=copy.deepcopy(old)
LABEL='lie-q2-attention-tagged-model256k-20261101-r715';SCHEMA='synapse-lie.attention-tagged-model256k.v1'
for n in ['core-case.py','walk-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py','window-runner.py','test-method.py','test-freeze.py']:
 text=(O/n).read_text().replace(old['label'],LABEL).replace(old['schema'],SCHEMA).replace('LIE_DIAG_ATTENTION_WAVE_STAGING','LIE_DIAG_ATTENTION_QK_TAGGED')
 text=text.replace('WmmaWaveOwnedKAttentionKernel','WmmaQkTaggedAttentionKernel').replace('all36_selected_GPU_images_exact','all37_selected_GPU_images_exact').replace('actual_late_V_wave_attention_launches_verified','actual_early_late_compact_tag_attention_launches_verified')
 (H/n).write_text(text)
for key in ['predecessor','previous_registry_event','previous_registry_sha256','method_checks_sha256','analysis_source_sha256']:p.pop(key,None)
native=old['native_attention_kernel'];private=native.replace('WmmaCausalAttentionKernel','WmmaQkTaggedAttentionKernel');early=old['native_early_kernel'];private_early=early.replace('WmmaCausalAttentionKernel','WmmaQkTaggedAttentionKernel')
expected={role:{k:pin[k]for k in ['bytes','sha256']}for role,pin in [('parent',component['native_image']),('candidate',component['candidate_image'])]}
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all37_selected_GPU_images_exact=True,
 accepted_full_function_metadata_exact=True,actual_host_call_chain_verified=True,
 host_call_chain_evidence='R71416CPU/sanitizer contracts,public host/import targets,exact source inversion,three actual link maps and actual saved-handle interception;model launch pending',
 complete_model_overhead_included=True,build_receipt_sha256=sha(B/'build-receipt.json'),binary_sha256=b['binaries']['captured']['sha256'],
 new_precision_narrowing=False,new_quantization=False,native_attention_kernel=native,candidate_attention_kernel=private,
 native_dense_kernel=old['native_dense_kernel'],native_early_kernel=early,candidate_early_kernel=private_early,expected_image=expected,
 actual_model_launch_verified=False,model_performance_assessed=False)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
p.update(label=LABEL,schema=SCHEMA,method_only_draft=True,
 candidate_attention_kernel=private,candidate_early_kernel=private_early,expected_image=expected,
 expected_attention_dispatch_counts=dict(dense=12,early_sparse=372,late_sparse=1152,total_sparse=1524,calls_per_chunk=12,first_candidate_frontier=4096,late_start=65536),
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],hip_fatbin_sha256=b['shared_fatbin_sha256'],control_hip_fatbin_sha256=b['shared_fatbin_sha256'],
 base_preparation_receipt=str((B/'build-receipt.json').relative_to(R)),base_preparation_receipt_sha256=sha(B/'build-receipt.json'),build_receipt_sha256=sha(B/'build-receipt.json'),
 base_acceptance_receipt='docs/development/validation/qwen-attention-qk-tagged-component-r713-2026-11-01.json',
 prior_component_qualification=dict(receipt='docs/development/validation/qwen-attention-qk-tagged-component-r713-2026-11-01.json',sha256=sha(R/'docs/development/validation/qwen-attention-qk-tagged-component-r713-2026-11-01.json'),
  full_elements_bit_exact=101117952,actual_mask_both_order_means_positive=True,identical256K_regression_retained=True),
 component_verification_sha256=sha(C/'verification.json'),loaded_module_audit_sha256=sha(B/'build-receipt.json'),
 loaded_module_audit_scope='All37native+exactR713private images static exact;require full native/private attention images resident in both arms. No full runtime module inventory claim.',
 binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=b['source_sha256'],source_sha256=b['source_sha256']|component['source_sha256'],
 binary_or_kernel_rebuilt=False,numerical_GPU_objects_recompiled=False,variant_environment_variable='LIE_DIAG_ATTENTION_QK_TAGGED',
 selector='Shared C17 ordinaryPP2048 sparse24/2heads,d256,ratio4;native early/late geometry and2048-word workspace. Wide bitmap fallback retains native QK. Unsupported regimes,AR,MTP,vision,tails remain native.',
 hypothesis='Measure the exact R713 compact-tag GPU object through the R714 shared model caller,retaining current R654 HC-panel/grid4 normal and all model overhead. Keep small positives and all counterevidence;no fitted cutoff or minimum gain floor.',
 isolation='Same exact R714 binary/path OFF/ON;original physical corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0 and unchanged snapshots. Two256K/TG1profiles,two full process warmups,four full ABBA walks. NormalR654 selected.',
 qualification=dict(preparation='R71416CPU/sanitizer tests,actual linked HIP key checks,bench/server/captured38-image binding;all37native+R713image exact.',
  numerics='R71323arrays/101117952exact elements,graphs,FP64/36hashes/replay. Require every new warmup/measured model output-ID vector to match the fixed native oracle.',
  launch='12dense calls firstchunk remain native;372early+1152late sparse calls become tagged only in ON. Both whole attention images required in both arms;all other geometry and AR counts exact.'),
 predecessor_pending=read(C/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(C/'window-plan.json'),predecessor_artifact_hashes=read(C/read(C/'window-plan.json')['label']/'strong-closure.json')['artifact_hashes'],
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
identity=read(B/'masked-captured.log');p['expected_build_info']={'qwen-control':identity,'qwen-candidate':identity}
# Inputs and full native vectors come from the latest fully closed model trial.
reference=E/'r702-ssm-group8-model256k';rp=read(reference/'window-plan.json');strong=read(reference/rp['label']/'strong-closure.json')
assert read(reference/'verification.json')['passed']and read(reference/'publication-verification.json')['passed']
for name in ['tokens.json','reference-frontiers.json']:
 file=R/rp['local_inputs'][name];assert sha(file)==rp['staged_sha256'][name]==strong['artifact_hashes'][name]
 p['local_inputs'][name]=str(file.relative_to(R))
for name in list(p['local_inputs']):
 if (H/name).exists():p['local_inputs'][name]=str((H/name).relative_to(R))
p['local_inputs']['qwen-bench']=b['binaries']['captured']['path']
for role in ['parent','candidate']:
 matches=[x for x in(B/'private-model-images').glob('*.hsaco')if sha(x)==expected[role]['sha256']]
 assert len(matches)==1 and matches[0].stat().st_size==expected[role]['bytes'];p['local_inputs']['expected-'+role+'.hsaco']=str(matches[0].relative_to(R))
p['local_inputs']['profile-review.py']=str((H/'profile-review.py').relative_to(R))
# Keep all stage/lifetime helper bodies; bind the changed finite scope only.
runner=(H/'window-runner.py').read_text();tree=ast.parse(runner)
scope=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(n for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=set(ast.literal_eval(fixed.value));keys|={'candidate_early_kernel','variant_environment_variable'}
lines=runner.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)})+'\n'];(H/'window-runner.py').write_text(''.join(lines))
p['staged_sha256']={n:sha(R/f)for n,f in p['local_inputs'].items()};p['staged_sizes']={n:(R/f).stat().st_size for n,f in p['local_inputs'].items()}
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],frontiers=128,model_build='R714')))
