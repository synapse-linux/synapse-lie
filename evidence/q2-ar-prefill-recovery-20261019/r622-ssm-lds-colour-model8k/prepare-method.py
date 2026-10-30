# SPDX-License-Identifier: MIT
"""Adapt only the declared SSM target over the existing model benchmark method."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r600-output-q8-address-model8k';P=E/'r621-ssm-lds-colour-component'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(s,name,text):
 n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==name);lines=s.splitlines(keepends=True)
 return ''.join(lines[:n.lineno-1])+text.rstrip()+'\n'+''.join(lines[n.end_lineno:])
b=read(H/'build-receipt.json');assert b['passed']and b['exact_R620_complete_26_function_image']
p=read(O/'window-plan.json');oldlabel=p['label']
for name in ['core-case.py','walk-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','launch-window.py','drive-window.py','replay.py','review.py','profile-review.py','test-method.py','collect.py','observe.py']:
 s=(O/name).read_text()
 if name in ['core-case.py','review.py','test-method.py']:s=s.replace('LIE_DIAG_OUTPUT_Q8_BUFFER','LIE_DIAG_SSM_LDS_COLOUR')
 if name in ['profile-review.py','test-method.py']:s=s.replace('4096,10,1','4096,64,1')
 s=s.replace('DenseF16OutputQ8AddressKernel','DenseF16SsmLdsColourKernel').replace('Original Q8 recurrent output','Original Q8 SSM projection')
 s=s.replace('actual_output_buffer_launches_verified','actual_lds_colour_launches_verified')
 s=s.replace('buffer32_selected','lds_colour_selected').replace('buffer32_calls','lds_colour_calls').replace('actual_buffer32_launch_verified','actual_lds_colour_launch_verified')
 s=s.replace('synapse-lie.output-q8-address-model8k.v1','synapse-lie.ssm-lds-colour-model8k.v1')
 if name=='test-method.py':s=s.replace("OLD=E/'r593-iq2-global32-composition8k'","OLD=E/'r600-output-q8-address-model8k'")
 (H/name).write_text(s)
p.update(label='lie-ssm-lds-colour-model8k-20261030-r622',schema='synapse-lie.ssm-lds-colour-model8k.v1',
 hypothesis='Private K32-dependent A/B LDS address permutation only,over the exact R620/R621 GPU module and selected R584 native body. Complete original-model overhead charged;no minimum gain floor.',
 isolation='Same captured bench binary/path OFF/ON;canonical C1AR PP2048/chunk2048/TG128 corpus-walk2/4/6/8K ABBA plus two8K/TG1diagnostics and two process warmups;MTPpaused.',
 method_only_draft=True,normal_default_changed=False,candidate_is_normal_default=False,
 base_acceptance_receipt='docs/development/validation/qwen-ssm-lds-colour-component-r621-2026-10-30.json',
 base_preparation_receipt='docs/development/validation/qwen-ssm-lds-colour-model-preparation-2026-10-30.json',
 component_verification_sha256=sha(P/'cpu-review-recovery/CPU-recovery-result.json'),build_receipt_sha256=sha(H/'build-receipt.json'),
 binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=b['source_sha256'],source_sha256=b['source_sha256'],
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 hip_fatbin_sha256=b['shared_fatbin_sha256'],control_hip_fatbin_sha256=b['shared_fatbin_sha256'],
 expected_image={role:dict(bytes=(R/b['numerical_image']['path']).stat().st_size,sha256=b['numerical_image']['sha256'])for role in ['parent','candidate']},
 selector='Private LIE_DIAG_SSM_LDS_COLOUR;shared C17 exact2048rows/M16384/K2560/channels10240/taps4/nativebuffer plan and disjoint checked spans;native fallback for all other envelopes.',
 qualification='R621 full arrays/FP64/history/coefficient lifetime/graph/image,validated by corrected saved CPU replay;original frozen reviewer failure retained. Original-model PP/TG and actual selection remain unqualified until this scope completes.',
 predecessor_pending=read(P/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 loaded_module_audit_scope='Actual target complete26-function module bound to two identical capture roles;other35images statically exact,not an actual runtime census of all modules.',
 loaded_module_audit_sha256=b['numerical_image']['sha256'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
p.pop('predecessor',None)
p['native_kernel']=subprocess.check_output(['c++filt',b['graph_symbols']['parent']],text=True).strip()
p['candidate_kernel']=subprocess.check_output(['c++filt',b['graph_symbols']['candidate']],text=True).strip()
assert p['expected_control_2k_counts'][p['native_kernel']]==36
binding=dict(passed=True,shared_frontends=True,same_binary=True,same_executable_path=True,same_GPU_fatbin_both=True,
 accepted_numerical_functions_and_metadata_exact=True,other35_complete_GPU_images_exact=True,
 original_C17_owner_archives_preserved_with_one_added_selector=True,actual_host_call_chain_verified=True,
 complete_model_overhead_included=True,control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
 build_receipt_sha256=p['build_receipt_sha256'],shared_fatbin_sha256=b['shared_fatbin_sha256'],
 new_precision_narrowing=False,new_quantization=False,normal_default_changed=False,
 native_kernel=p['native_kernel'],candidate_kernel=p['candidate_kernel'],expected_image=p['expected_image'])
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={'tokens.json':p['local_inputs']['tokens.json']}
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']:
 inputs[name]=str((H/name).relative_to(R))
for name in ['qwen-control','qwen-candidate']:inputs[name]=b['binaries']['captured']['path']
for role in ['parent','candidate']:inputs['expected-'+role+'.hsaco']=b['numerical_image']['path']
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()},expected_build_info={n:json.loads(b['masked_preflight_identities']['captured'])for n in ['qwen-control','qwen-candidate']})
runner=(O/'window-runner.py').read_text()
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
text=''.join(runner.splitlines(keepends=True)[node.lineno-1:node.end_lineno]);lines=text.splitlines()
node=next(x for x in ast.parse(text).body[0].body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in x.targets))
fixed={k:p[k]for k in ast.literal_eval(node.value)}
lines[next(i for i,s in enumerate(lines)if s.strip().startswith('fixed = '))]='    fixed = '+repr(fixed)
runner=replace_function(runner,'validate_scope','\n'.join(lines));(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(oldlabel,p['label']))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
# The host receipt is a preparation checkpoint, not a GPU/model result.
(R/p['base_preparation_receipt']).write_bytes((H/'build-receipt.json').read_bytes())
print(json.dumps(dict(prepared=True,GPU_started=False,cases=p['cases'],same_binary=True,numerical_object_recompiled=False)))
