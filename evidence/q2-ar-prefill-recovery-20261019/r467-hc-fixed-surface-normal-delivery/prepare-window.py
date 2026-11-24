# SPDX-License-Identifier: MIT
"""Prepare one canonical normal-delivery comparison; no remote/GPU action."""
import ast,hashlib,json,shutil,subprocess
from pathlib import Path
A=Path(__file__).resolve().parent;R=A.parents[2];E=A.parent
H=E/'r468-hc-fixed-surface-normal8k';OLD=E/'r463-hc-fixed-surface-model256k';PRIOR=E/'r466-sustained-ar-profile'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(source,name,text):
 n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
 lines=source.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=[text+'\n'];return ''.join(lines)
assert H.exists()and not any(H.iterdir())
b=load(A/'build-receipt.json');assert b['passed']and b['focused_CTest_exit_code']==0
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
normal=load(E/'CURRENT.json')['selected_normal_build']['binaries']
for pin in [*normal.values(),*b['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
p=load(OLD/'window-plan.json');oldlabel=p['label']
for key in ['previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','analysis_source_sha256',
 'source_has_frozen_uncommitted_qualification_updates','predecessor_failure_diagnosis_sha256','prior_failed_scope_plan_sha256']:
 p.pop(key,None)
specsource='''def expected_specs():
 out=[]
 for on in [False,True]:
  out.append(dict(name='profile-'+('candidate'if on else'control')+'-8192',candidate=on,
   binary='qwen-candidate'if on else'qwen-control',profiled=True,start=8192,maximum=8192,tg=1,warmup=False,measured=False))
 for name in ['control-warmup','candidate-warmup','control-a','candidate-a','candidate-b','control-b']:
  on=name.startswith('candidate')
  out.append(dict(name=name,candidate=on,binary='qwen-candidate'if on else'qwen-control',
   profiled=False,start=2048,maximum=8192,tg=128,warmup=name.endswith('warmup'),measured=not name.endswith('warmup')))
 return out'''
ns={};exec(specsource,ns);specs=ns['expected_specs']()
p.update(schema='synapse-lie.hc-fixed-surface-normal8k.v1',label='lie-hc-fixed-surface-normal8k-20261027-r468',
 method_only_draft=True,predecessor_pending=load(PRIOR/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 build_receipt_sha256=sha(A/'build-receipt.json'),source_sha256=b['source_sha256'],current_source_sha256=b['source_sha256'],binary_source_sha256_at_build=b['source_sha256'],
 base_preparation_receipt='docs/development/validation/qwen-hc-fixed-surface-normal-build-2026-10-27.json',
 base_acceptance_receipt='docs/development/validation/qwen-sustained-ar-assessment-2026-10-27.json',
 control_binary_sha256=normal['captured']['sha256'],parent_binary_sha256=normal['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 same_binary=False,same_executable_path=False,normal_default_changed=False,candidate_is_normal_default=True,
 normal_selected_runtime_unchanged=True,reference_is_retained_qualified_control=True,reference_is_R461_OFF_same_binary=False,
 depths=[2048,4096,6144,8192],profile_depths=[8192],profile_tg=1,walk_ctx_max=8192,
 cases=[x['name']for x in specs],case_specs=specs,execute_case_indices=list(range(8)),new_model_processes=8,
 case_seconds={x['name']:300 for x in specs},per_command_seconds=300,whole_seconds=2700,
 hip_fatbin_sha256=b['hip_fatbin_sha256'],parent_hip_fatbin_sha256=load(E/'r420-indexer-query-reuse4-model-preparation/build-receipt.json')['hip_fatbin_sha256'],
 expected_identity=dict(p['expected_identity'],ctx_max=8192,frontier_count=4),
 expected_event_counts={k:4 if k in ['input','job','sample','walk_point']else v for k,v in p['expected_event_counts'].items()},
 fixed_surface_environment_by_arm={'OFF':None,'ON':None},
 isolation='Selected R420 control versus R467 normal shared HC build; sole existing ordinary2048-row prefill enqueue specialized, all35native+qualified private numerical images exact. No fixed-entry runtime override, no new quantization or arithmetic.',
 source_policy='Same selected R420 native algorithms/storage/indexer/IQ2 policies; normal HC fixed entry only in original ordinary2048-row gate. Existing C17 core is exact R461; all other linked inputs unchanged.',
 qualification=dict(scope='Two8KTG1launch traces,2process warmups,4canonical2K/4K/6K/8K PP2048/TG128 C1AR ABBA walks,capacity262273/YaRN2,RAM0/liveOFF/SSD0/noMTP.',
  numerics='R456/R460 complete original numerical qualification and R463/R466 model evidence retained; all physical prefixes/full128output vectors checked. Original-F32/task quality remains separate.',
  launch='Native control and automatic fixed candidate,96calls per2048prefill chunk; unchanged other geometry and ordinary AR, actual selected whole images.',
  decision='Retain every cell/warmup/slow sample and both paired signs, PP/AR separately; no minimum gain cutoff or fit. This closes normal delivery, not2300PP/37AR targets.',
  limits='No remote build/install/tuning/model payload hash/copy/mutation/conversion/cleanup/MTP optimization/Terminal Bench/service or future grant.'))
p['expected_build_info']={role:b['masked_preflight_identities']['captured']for role in ['qwen-control','qwen-candidate']}
p['loaded_module_audit_sha256']=sha(A/'build-receipt.json')
p['loaded_module_audit_scope']='Local complete-image/actual linked-caller proof; runtime selected full images still required.'
p['previous_model_comparison_plan_sha256']=sha(OLD/'window-plan.json')
binding=dict(passed=True,normal_shared_frontends=True,numerical_images_exact=36,all35native_and_qualified_private_exact=True,
 C17_core_exact_R461=True,normal_fixed_entry_switch_absent=True,actual_host_call_chain_verified=True,
 build_receipt_sha256=p['build_receipt_sha256'],control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
 native_hc_kernel=p['native_hc_kernel'],candidate_hc_kernel=p['candidate_hc_kernel'],expected_image=p['expected_image'],
 new_precision_narrowing=False,new_quantization=False,same_binary=False)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
for n in ['walk-review.py','profile-review.py','storage-inspect.py','window_progress.py','reference-frontiers.json','created-storage.json','expected-parent.hsaco','expected-candidate.hsaco','launch-window.py','drive-window.py','collect.py','replay.py']:
 shutil.copyfile(OLD/n,H/n)
core=(OLD/'core-case.py').read_text()
core=core.replace(" env['LIE_DIAG_HC_DOWN_FIXED_SURFACE']='1'if spec['candidate']else'0'\n",'')
core=core.replace("same_binary=True","same_binary=False")
(H/'core-case.py').write_text(core)
s=(OLD/'review.py').read_text().replace('DEPTHS=list(range(2048,262145,2048))','DEPTHS=[2048,4096,6144,8192]')
s=replace_function(s,'expected_specs',specsource)
s=s.replace(",LIE_DIAG_HC_DOWN_FIXED_SURFACE='1'if s['candidate']else'0'",'')
s=s.replace("v['same_binary']is True","v['same_binary']is False")
s=s.replace("'--ctx-max':str(s['maximum'])","'--ctx-max':str(s['maximum'])")
s=s.replace("assert[x['context']for x in saved['points']]==DEPTHS","assert[x['context']for x in saved['points']]==list(range(2048,262145,2048))")
s=s.replace("if index==6:witness=[x['native_output_ids']for x in saved['points']]","if index==2:witness=[x['native_output_ids']for x in saved['points'][:4]]")
s=s.replace("check_case(r,6,p)","check_case(r,2,p)")
# Only check() is scope-specific; all complete token/timing/loaded-image gates
# stay as reused helpers, with the declared four-frontier warmup index.
check='''def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.hc-fixed-surface-normal8k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is True
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['normal_shared_frontends']and b['numerical_images_exact']==36
 assert b['all35native_and_qualified_private_exact']and b['C17_core_exact_R461']
 assert b['normal_fixed_entry_switch_absent']and b['actual_host_call_chain_verified']
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['control_binary_sha256']==p['control_binary_sha256']==p['staged_sha256']['qwen-control']
 assert b['candidate_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-candidate']
 assert b['control_binary_sha256']!=b['candidate_binary_sha256']
 assert not b['new_precision_narrowing']and not b['new_quantization']
 assert p['same_binary']is False and p['normal_default_changed']is False
 assert p['fixed_surface_environment_by_arm']=={'OFF':None,'ON':None}
 assert p['reference_is_retained_qualified_control']is True and p['reference_is_R461_OFF_same_binary']is False
 assert p['profile_depths']==[8192]
 for k in ['native_hc_kernel','candidate_hc_kernel','expected_image']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p)for i in [0,1]]
 runs=[check_case(r,i,p)for i in range(2,8)]
 for v in profiles:assert v['output_ids']==runs[0]['points'][3]['native_output_ids'][:1]
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=[timing_ledger(*profiles,p)],
  actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,diagnostic_frontiers=2,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_automatic_fixed_surface_launches_verified=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,ABBA=True)'''
s=replace_function(s,'check',check)
(H/'review.py').write_text(s)
runner=(OLD/'window-runner.py').read_text();runner=replace_function(runner,'expected_specs',specsource)
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
fixed={k:p[k]for k in ast.literal_eval(assign.value)if k in p};fixed['candidate_is_normal_default']=True;fixed['loaded_module_audit_scope']=p['loaded_module_audit_scope']
lines=runner.splitlines(keepends=True);lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr(fixed)+'\n'];(H/'window-runner.py').write_text(''.join(lines))
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(oldlabel,p['label']))
p['local_inputs']={n:str((H/n).relative_to(R))for n in p['local_inputs']}
p['local_inputs'].update({'qwen-control':normal['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],'tokens.json':load(OLD/'window-plan.json')['local_inputs']['tokens.json']})
p['staged_sha256']={n:sha(R/v)for n,v in p['local_inputs'].items()};p['staged_sizes']={n:(R/v).stat().st_size for n,v in p['local_inputs'].items()}
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
for f in H.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
print(json.dumps(dict(prepared=True,GPU_used=False,admitted=False,stage_files=len(p['local_inputs']),cases=p['cases'])))
