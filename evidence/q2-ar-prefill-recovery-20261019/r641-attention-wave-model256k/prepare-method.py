# SPDX-License-Identifier: MIT
"""Bind one original-model attention comparison to the actual R640 clients."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r636-q2-code-global32-model256k';C=E/'r639-attention-wave-staging-component'
B=E/'r640-attention-wave-model-preparation'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(s,name,body):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name);lines=s.splitlines(True)
 return ''.join(lines[:n.lineno-1])+body.rstrip()+'\n'+''.join(lines[n.end_lineno:])
assert not (H/'method-draft.json').exists()
build=read(B/'build-receipt.json');assert build['passed']and read(B/'publication-check.json')['passed']
assert len(read(B/'integration-tests.json')['tests'])==5
assert read(C/'verification.json')['passed']and read(C/'independent-exact-CPU-replay.json')['passed']
for path,want in build['source_sha256'].items():assert sha(R/path)==want,path
for pin in [*build['binaries'].values(),*build['archives'].values()]:assert sha(R/pin['path'])==pin['sha256']
for n in ['core-case.py','walk-review.py','review.py','storage-inspect.py','window_progress.py',
 'created-storage.json','window-runner.py','launch-window.py','drive-window.py','collect.py',
 'replay.py','external-check.py','reference-frontiers.json']:(H/n).write_bytes((O/n).read_bytes())
old=read(O/'window-plan.json');p=json.loads(json.dumps(old))
label='lie-q2-attention-wave-model256k-20261031-r641';schema='synapse-lie.attention-wave-model256k.v1'
native='void lie::qwen_hip::attention::WmmaCausalAttentionKernel<4u, 16u, true, true, 2048u>(float const*, float const*, __half const*, __half const*, unsigned int const*, unsigned int, float*, unsigned int, unsigned int, unsigned int)'
private=native.replace('WmmaCausalAttentionKernel','WmmaWaveOwnedKAttentionKernel')
dense=native.replace('<4u, 16u, true, true, 2048u>','<16u, 16u, false, false, 2048u>')
early=native.replace('<4u, 16u, true, true, 2048u>','<4u, 16u, true, false, 2048u>')
parent=E/'r638-attention-wave-staging-preparation/retained-native-attention.hip.o'
assert sha(parent)=='6ec31f1369f68d46c189ab2a3ddcf21126c0da1d46090edef9dccc981024472b'
expected={'parent':dict(bytes=604904,sha256='ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528'),
 'candidate':dict(bytes=228144,sha256='189d2d0b0da924d898e20fbd2f5eb8e817f94748c6c6ab965795b9befe2f4f51')}
images={}
for role,pin in expected.items():
 matches=[x for x in (B/'candidate-complete-images').glob('*.hsaco')if sha(x)==pin['sha256']]
 assert len(matches)==1 and matches[0].stat().st_size==pin['bytes'];images[role]=matches[0]
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,
 all36_selected_GPU_images_exact=True,accepted_full_function_metadata_exact=True,
 actual_host_call_chain_verified=True,host_call_chain_evidence='Source composition, C17 recording tests, actual linked archive maps; GPU selection pending',
 complete_model_overhead_included=True,build_receipt_sha256=sha(B/'build-receipt.json'),
 binary_sha256=build['binaries']['captured']['sha256'],new_precision_narrowing=False,new_quantization=False,
 native_attention_kernel=native,candidate_attention_kernel=private,expected_image=expected,
 native_dense_kernel=dense,native_early_kernel=early,
 actual_model_launch_verified=False,model_performance_assessed=False)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
for key in ['native_q2_kernel','candidate_q2_kernel','expected_q2_dispatch_counts','prior_short_model_qualification']:
 p.pop(key,None)
p.update(label=label,schema=schema,method_only_draft=True,
 native_attention_kernel=native,candidate_attention_kernel=private,native_dense_kernel=dense,native_early_kernel=early,
 expected_image=expected,expected_attention_dispatch_counts=dict(dense=12,early_sparse=372,late_sparse=1152,
  calls_per_chunk=12,first_late_frontier=67584,late_start=65536),
 control_binary_sha256=build['binaries']['captured']['sha256'],candidate_binary_sha256=build['binaries']['captured']['sha256'],
 hip_fatbin_sha256=build['hip_fatbin_sha256'],control_hip_fatbin_sha256=build['hip_fatbin_sha256'],
 build_receipt_sha256=sha(B/'build-receipt.json'),base_preparation_receipt=str((B/'build-receipt.json').relative_to(R)),
 base_preparation_receipt_sha256=sha(B/'build-receipt.json'),
 base_acceptance_receipt='docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json',
 prior_component_qualification=dict(receipt='docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json',
  sha256=sha(R/'docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json'),
  full_elements_bit_exact=101117952,actual_mask_latency_mixed=True,identical_mask_regressions_retained=True),
 component_verification_sha256=sha(C/'verification.json'),loaded_module_audit_sha256=sha(B/'build-receipt.json'),
 loaded_module_audit_scope='All36selected images static exact; native attention and exact R639 candidate required resident in both runtime arms; no complete runtime inventory claim.',
 binary_source_sha256_at_build=build['source_sha256'],current_source_sha256=build['source_sha256'],source_sha256=build['source_sha256'],
 binary_or_kernel_rebuilt=False,selector='Private shared C17 ordinary2048-row sparse24/2heads,d256,ratio4 and native late-V start>=65536; original short2048-word workspace,borrowed spans,one enqueue,no accepted-failure retry.',
 reference_output_contract='All128hash-bound retained native vectors at identical input/capacity/checkpoint protocol; no reference timings reused and no task-quality claim.',
 hypothesis='Measure the exact R639 wave-owned attention GPU object through the shared original-model late-V caller,retaining whole-model overhead,earlier native prefixes and ordinary AR guard. Retain every small gain and opposing context/order sign;no fitted cutoff.',
 isolation='Same R640 captured bench binary/path OFF/ON. No numerical rebuild. Original physical corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0 and existing auto snapshots. Two256K/TG1profiles,two full warmups,four full2K-256KABBA walks. NormalR627selected.',
 qualification=dict(preparation='R640five focused host/sanitizer/provider tests;bench/server/captured links and37exact images; no numerical GPU object recompile.',
  numerics='R639101117952bit-exact component elements,FP64 witnesses,graphs,30hashes/replay. New original-model profile outputs and all768TG128warmup/measured vectors must equal retained native IDs.',
  launch='12attention launches per2048chunk:12dense firstchunk,372early sparse through64K,1152late sparse from67584through256K. Candidate changes only those1152late calls. Both full attention images resident in both arms;all unrelated geometry and AR counts exact.'),
 predecessor_pending=read(C/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(C/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
for key in ['predecessor','previous_registry_event','previous_registry_sha256','method_checks_sha256','analysis_source_sha256']:p.pop(key,None)
identity=json.loads((B/'masked-captured.log').read_text().splitlines()[0]);assert identity==old['expected_build_info']['qwen-control']
assert identity==old['expected_build_info']['qwen-candidate']
# Reuse only reader/reference/source facts,never old wall times or launch proof.
for n in ['launch-window.py','collect.py','replay.py','external-check.py']:
 f=H/n;f.write_text(f.read_text().replace(old['label'],label))
for n in ['core-case.py','review.py']:
 f=H/n;s=f.read_text().replace('LIE_DIAG_Q2_CODE_GLOBAL32','LIE_DIAG_ATTENTION_WAVE_STAGING')
 s=s.replace(old['schema'],schema).replace('native_q2_kernel','native_attention_kernel').replace('candidate_q2_kernel','candidate_attention_kernel')
 s=s.replace('actual_global32_Q2_launches_verified','actual_late_V_wave_attention_launches_verified')
 f.write_text(s)
p['local_inputs']['qwen-bench']=build['binaries']['captured']['path']
for role,path in images.items():p['local_inputs']['expected-'+role+'.hsaco']=str(path.relative_to(R))
for n in list(p['local_inputs']):
 if n not in ['qwen-bench','tokens.json','expected-parent.hsaco','expected-candidate.hsaco']:
  p['local_inputs'][n]=str((H/n).relative_to(R))
assert (H/'profile-review.py').exists(),'Write the attention trace reviewer before preparing the scope'
p['staged_sha256']={n:sha(R/f)for n,f in p['local_inputs'].items()}
p['staged_sizes']={n:(R/f).stat().st_size for n,f in p['local_inputs'].items()}
runner=(H/'window-runner.py').read_text();tree=ast.parse(runner)
scope=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(n for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=set(ast.literal_eval(fixed.value))
keys-={'native_q2_kernel','candidate_q2_kernel','expected_q2_dispatch_counts','prior_short_model_qualification'}
keys|={'native_attention_kernel','candidate_attention_kernel','native_dense_kernel','native_early_kernel',
 'expected_attention_dispatch_counts','prior_component_qualification'}
lines=runner.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)})+'\n']
(H/'window-runner.py').write_text(''.join(lines))
for key,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
 ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/n)
(H/'method-draft.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],frontiers=128,whole_seconds=p['whole_seconds'])))
