# SPDX-License-Identifier: MIT
"""Prepare one original-model comparison from the exercised shared-core method."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r628-ssm-lds-layout-normal8k';P=E/'r632-q2-code-global32-model-preparation'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(P/'build-receipt.json');assert b['passed'] and read(P/'finish-build-corrected-thermal/result.json')['exit_code']==0
old=read(O/'window-plan.json');p=dict(old);label='lie-q2-code-global32-model8k-20261030-r635';schema='synapse-lie.q2-code-global32-model8k.v1'
for name in ['core-case.py','walk-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','window-runner.py','review.py','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py']:
 s=(O/name).read_text().replace(old['label'],label).replace(old['schema'],schema)
 if name=='core-case.py':
  s=s.replace("env['LIE_DIAG_SSM_LDS_COLOUR']='0'","env['LIE_DIAG_SSM_LDS_COLOUR']='0'\n env['LIE_DIAG_Q2_CODE_GLOBAL32']='1'if spec['candidate']else'0'")
  s=s.replace('same_binary=False','same_binary=True')
 if name=='review.py':
  s=s.replace("LIE_DIAG_SSM_LDS_COLOUR='0',LC_ALL", "LIE_DIAG_SSM_LDS_COLOUR='0',LIE_DIAG_Q2_CODE_GLOBAL32='1'if s['candidate']else'0',LC_ALL")
  s=s.replace("v['same_binary']is False","v['same_binary']is True")
  s=s.replace('private_OFF_module_residency_proven=False','private_OFF_module_residency_proven=True')
  start=s.index(' assert b[\'passed\']',s.index('def check(r,want):'))
  end=s.index(' profiles=[',start)
  s=s[:start]+''' assert b['passed'] and b['shared_frontends'] and b['C17_phase_owner']
 assert b['all36_selected_GPU_images_exact'] and b['accepted_full_function_metadata_exact']
 assert b['actual_host_call_chain_verified'] and b['complete_model_overhead_included']
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-bench']
 assert not b['new_precision_narrowing'] and not b['new_quantization']
 assert p['same_binary'] is True and p['same_executable_path'] is True and p['normal_default_changed'] is False
 assert p['variant_environment_by_arm']=={'OFF':'0','ON':'1'}
 assert p['reference_is_retained_qualified_control'] is True and p['profile_depths']==[8192]
 for k in ['native_q2_kernel','candidate_q2_kernel','expected_image']:assert p[k]==b[k]
'''+s[end:]
  s=s.replace("and p['candidate_is_normal_default']is True","and p['candidate_is_normal_default']is False")
  s=s.replace('actual_lds_layout_ssm_launches_verified','actual_global32_Q2_launches_verified')
  s=s.replace("'binary': 'qwen-control'","'binary': 'qwen-bench'").replace("'binary': 'qwen-candidate'","'binary': 'qwen-bench'")
 if name=='window-runner.py':
  s=s.replace("str(root / name), '--suite'", "str(root / 'qwen-bench'), '--suite'")
  s=s.replace("[('qwen-control','control_binary_sha256'),('qwen-candidate','candidate_binary_sha256')]", "[('qwen-bench','control_binary_sha256')]")
 if name=='collect.py':
  s=s.replace("'--exclude=qwen-control'","'--exclude=qwen-bench'")
  s=s.replace("name in ('qwen-control','qwen-candidate')","name in ('qwen-bench',)")
 if name=='replay.py':s=s.replace("['qwen-control','qwen-candidate']","['qwen-bench']")
 (H/name).write_text(s)
s=(E/'r455-q2-fixed-surface-same-binary256k/profile-review.py').read_text()
s=s.replace('fixed_surface','code_global32').replace('fixed_q2_calls','global32_q2_calls')
(H/'profile-review.py').write_text(s)
for k in ['native_ssm_kernel','candidate_ssm_kernel','boundary_ssm_kernel','full256K_comparison_reused_from','prior_unstarted_method','previous_registry_event','previous_registry_sha256','predecessor','analysis_source_sha256','method_checks_sha256','method_checks_source_sha256']:
 p.pop(k,None)
a=read(E/'r630-q2-code-address-preparation/complete-ISA-final/audit.json')
for key,role in [('native_q2_kernel','selected'),('candidate_q2_kernel','global32')]:p[key]=subprocess.check_output(['c++filt',a['resources'][role]['symbol']],text=True).strip()
image={'parent':b['native_image'],'candidate':b['candidate_image']}
p.update(label=label,schema=schema,method_only_draft=True,
 hypothesis='Original Q2_K global32 code addresses in ordinary2048-row prefill; compare the exact accepted numerical body through shared C17/core/executor, with both original and candidate modules resident in both arms.',
 isolation='One executable/path; only LIE_DIAG_Q2_CODE_GLOBAL32 OFF/ON; two8K/TG1profiles, two full8Kprocess warmups, four2K-8KPP2048/chunk2048/TG128 C1AR/noMTP ABBA walks. Normal SSM R627 enabled in both.',
 base_acceptance_receipt='docs/development/validation/qwen-q2-code-address-component-r631-2026-10-30.json',
 base_preparation_receipt=str((P/'build-receipt.json').relative_to(R)),base_preparation_receipt_sha256=sha(P/'build-receipt.json'),
 build_receipt_sha256=sha(P/'build-receipt.json'),component_verification_sha256=sha(E/'r631-q2-code-address-component/result.json'),
 binary_source_sha256_at_build={'control':b['source_sha256'],'candidate':b['source_sha256']},
 source_sha256=b['source_sha256'],current_source_sha256=b['source_sha256'],
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 control_hip_fatbin_sha256=b['hip_fatbin_sha256'],hip_fatbin_sha256=b['hip_fatbin_sha256'],
 expected_image={role:dict(bytes=(R/pin['path']).stat().st_size,sha256=pin['sha256'])for role,pin in image.items()},
 same_binary=True,same_executable_path=True,candidate_is_normal_default=False,normal_default_changed=False,
 selected_normal_build_unchanged='build/q2-ssm-lds-layout-normal-r627',control_is_saved_selected_R584=False,
 reference_is_R482_same_binary=False,reference_is_retained_qualified_control=True,
 selector='Private ordinary-prefill2048-row C17 gate; original storedQ2_K/m2560/k640/BN48; borrowed arguments unchanged; resident query in both arms; no retry after failed load/submission.',
 qualification=dict(preparation='Three actual CPU/sanitizer/provider tests; all36selectedGPUimages unchanged; exact full qualified global32 function/metadata; sharedbench/server/captured.',
  numerics='R63166complete array pairs/2112FP64witnesses; unchanged full function/data/metadata, distinct CUID/debugimage. Verify all24full128-IDwalk outputs and every physical prefix.',
  launch='Exactly48native/global32Q2down per2048chunk,192/profile; normalize only that exact name; full native+candidate loaded bytes required for BOTH arms; othergeometry/decode counts unchanged.'),
 predecessor_pending='lie-q2-code-global32-model8k-20261030-r634',predecessor_pending_plan_sha256=sha(E/'r634-q2-code-global32-model8k/window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_has_frozen_uncommitted_qualification_updates=True,
 variant_environment_by_arm={'OFF':'0','ON':'1'},private_OFF_module_residency_proven=False,
 complete_loaded_module_inventory_proven=False,loaded_module_audit_scope='Complete native/candidate images in both arms; other36static image identities preserved; no complete runtime inventory claim.',
 loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'candidate'},'ON':{'parent':'parent','candidate':'candidate'}},
 loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate']},performance_assessed=False,
 whole_seconds=2400,review_seconds=300,normal_selected='R627',normal_selected_runtime_unchanged=True)
for s in p['case_specs']:s['binary']='qwen-bench'
p['cases']=[s['name']for s in p['case_specs']]
info=read(P/'masked-captured.log')
p['expected_build_info']={'qwen-control':info,'qwen-candidate':info}
p['expected_q2_dispatch_counts']={'Q2_down_per_chunk':48,'chunks_per_profile':4,'Q2_down_per_profile':192}
p['loaded_module_audit_sha256']=sha(P/'GPU-image-identity-audit.json')
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all36_selected_GPU_images_exact=True,
 accepted_full_function_metadata_exact=True,actual_host_call_chain_verified=True,complete_model_overhead_included=True,
 build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['control_binary_sha256'],
 new_precision_narrowing=False,new_quantization=False,**{k:p[k]for k in ['native_q2_kernel','candidate_q2_kernel','expected_image']})
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={n:str((H/n).relative_to(R))for n in ['core-case.py','walk-review.py','review.py','profile-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']}
inputs['qwen-bench']=b['binaries']['captured']['path'];inputs['tokens.json']=old['local_inputs']['tokens.json']
for role,pin in image.items():inputs['expected-'+role+'.hsaco']=pin['path']
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()})
# All same-binary specs are an independent literal in the runner and reader.
s=(H/'window-runner.py').read_text();nodes=ast.parse(s).body
node=next(n for n in nodes if isinstance(n,ast.FunctionDef)and n.name=='expected_specs');s=s[:node.col_offset]if False else s
lines=s.splitlines(True);lines[node.lineno-1:node.end_lineno]=['def expected_specs():\n    return '+repr(p['case_specs'])+'\n'];s=''.join(lines)
tree=ast.parse(s);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
fixedkeys=set(ast.literal_eval(assign.value));fixedkeys.discard('boundary_ssm_kernel');fixedkeys.discard('native_ssm_kernel');fixedkeys.discard('candidate_ssm_kernel');fixedkeys.discard('full256K_comparison_reused_from');fixedkeys.discard('prior_unstarted_method');fixedkeys|={'native_q2_kernel','candidate_q2_kernel'}
lines=s.splitlines(True);lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(fixedkeys)if k in p})+'\n'];s=''.join(lines)
# Exact stage inventory still checked before the runner accepts bytes.
tree=ast.parse(s);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='names'for t in n.targets));lines=s.splitlines(True);lines[assign.lineno-1:assign.end_lineno]=['    names = '+repr(set(inputs))+'\n'];(H/'window-runner.py').write_text(''.join(lines))
# The bundle receiver carries its own pre-stage inventory, independently of
# validate_scope. Update its exact set for the single-executable protocol.
source=(H/'window-runner.py').read_text();tree=ast.parse(source)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='stage_bundle')
condition=next(n for n in node.body if isinstance(n,ast.If))
assert isinstance(condition.test,ast.Compare) and isinstance(condition.test.comparators[0],ast.Set)
a=condition.test.comparators[0];lines=source.splitlines(True)
assert a.lineno==a.end_lineno
line=lines[a.lineno-1];lines[a.lineno-1]=line[:a.col_offset]+repr(set(inputs))+line[a.end_col_offset:]
(H/'window-runner.py').write_text(''.join(lines))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],same_binary=True)))
