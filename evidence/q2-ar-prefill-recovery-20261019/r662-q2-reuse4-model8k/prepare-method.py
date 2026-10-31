# SPDX-License-Identifier: MIT
"""Bind the retained canonical model protocol to the actual R661 shared caller."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r635-q2-code-global32-model8k';CURRENT=E/'r655-ssm-grid4-normal8k'
PREP=E/'r661-q2-reuse4-model-preparation';P=E/'r660-q2-reuse4-component'
LABEL='lie-q2-reuse4-model8k-20261031-r662';SCHEMA='synapse-lie.q2-reuse4-model8k.v1'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
prep=read(PREP/'result.json');build=read(PREP/'build-receipt.json')
assert prep['passed']and read(PREP/'verification.json')['passed']and not prep['GPU_used']
assert read(P/'publication-verification.json')['passed']and read(P/'result.json')['passed']
for name,want in prep['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*build['binaries'].values(),*build['archives'].values(),build['qualified_object']]:assert sha(R/pin['path'])==pin['sha256']
(H/'build-receipt.json').write_bytes((PREP/'build-receipt.json').read_bytes())
old=read(O/'window-plan.json');current=read(CURRENT/'window-plan.json');p=copy.deepcopy(current)
for name in ['walk-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json']:
    (H/name).write_bytes((CURRENT/name).read_bytes())
for name in ['launch-window.py','drive-window.py','collect.py','replay.py','external-check.py']:
    text=(O/name).read_text().replace(old['label'],LABEL).replace(old['schema'],SCHEMA)
    (H/name).write_text(text)
core=(CURRENT/'core-case.py').read_text().replace('same_binary=False','same_binary=True')
anchor=" env['LIE_DIAG_IQ2_WEIGHT_GLOBAL32']='0'"
assert core.count(anchor)==1
core=core.replace(anchor,anchor+"\n env['LIE_DIAG_Q2_REUSE4']='1'if spec['candidate']else'0'",1)
(H/'core-case.py').write_text(core)
profile=(O/'profile-review.py').read_text().replace('code_global32','reuse4').replace('global32_q2_calls','reuse4_q2_calls')
profile=profile.replace("depth in [8192,16384,262144]","depth==8192")
profile=profile.replace("    assert len(chunks)==depth//2048 and embeds==1 and decode",'''    preparation=[v for v in events if v[2]['Kernel_Name']==plan['pack_kernel']]
    assert len(preparation)==96
    first=min(v[0]for v in chunks[0])
    assert all(v[1]<=first and geometry(v[2])==[256,1,1,409600,1,1]for v in preparation)
    assert len(chunks)==depth//2048 and embeds==1 and decode''')
profile=profile.replace('        normalized.update(norm)','        if index==0:assert dict(norm)==plan[\'expected_control_2k_counts\']\n        normalized.update(norm)')
profile=profile.replace('actual_reuse4_launch_verified=candidate,performance_assessed=False)',
    'actual_reuse4_launch_verified=candidate,HC_preparation_calls=len(preparation),performance_assessed=False)')
(H/'profile-review.py').write_text(profile)
review=(O/'review.py').read_text().replace(old['schema'],SCHEMA).replace('LIE_DIAG_Q2_CODE_GLOBAL32','LIE_DIAG_Q2_REUSE4').replace('actual_global32_Q2','actual_reuse4_Q2')
review=review.replace("LIE_DIAG_SSM_Q8_BUFFER='0',",'').replace("LIE_DIAG_SSM_LDS_COLOUR='0',",'')
review=review.replace("LIE_DIAG_IQ2_NARROW_COMMIT='0')","LIE_DIAG_IQ2_NARROW_COMMIT='0',LIE_DIAG_IQ2_WEIGHT_GLOBAL32='0')")
review=review.replace('all36_selected_GPU_images_exact','all37_selected_GPU_images_exact')
hc=function((CURRENT/'review.py').read_text(),'hc_ready')
position=review.index("if __name__=='__main__':")
review=review[:position]+hc+'\n\n'+review[position:]
review=review.replace(' return dict(direct_original=True,',' hc=hc_ready(r,stem,p)\n return dict(HC_preparation=hc,direct_original=True,')
(H/'review.py').write_text(review)
native_info=read(E/'r656-selected-kernel-intake/q2-current.json')
native_symbol=native_info['symbol'];candidate_symbol=read(E/'r659-q2-reuse4-preparation/static-audit.json')['candidate_symbol']
images={}
matches=[x for x in (PREP/'parent-complete-images').glob('*.hsaco')if sha(x)==native_info['module_sha256']]
assert len(matches)==1
images['parent']=dict(path=str(matches[0].relative_to(R)),sha256=sha(matches[0]))
images['candidate']=build['candidate_image']
names={role:subprocess.check_output(['c++filt',symbol],text=True).strip()
    for role,symbol in [('parent',native_symbol),('candidate',candidate_symbol)]}
prior=read(P/'window-plan.json')
for key in ['native_kernel','candidate_kernel','normal_environment_has_no_grid4_override','variant_selection_by_arm','predecessor',
    'previous_registry_event','previous_registry_sha256','analysis_source_sha256','method_checks_sha256']:
    p.pop(key,None)
specs=copy.deepcopy(old['case_specs']);assert all(s['binary']=='qwen-bench'for s in specs)
source=dict(read(P/'window-plan.json')['source_sha256']);source.update(prep['source_sha256'])
counts=copy.deepcopy(read(CURRENT/current['label']/'independent-review.json')['profiles'][1]['chunks'][0]['normalized_prefill_counts'])
count=counts.pop(current['native_kernel']);assert count==36;counts[current['candidate_kernel']]=count
assert counts[names['parent']]==48
p.update(label=LABEL,schema=SCHEMA,case_specs=specs,cases=[s['name']for s in specs],method_only_draft=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,
    hypothesis='Reuse-aware Q2 feature/descriptor traversal through the shared C17 ordinary-prefill owner, exact R660 numerical object; normal HC and SSM remain enabled in both arms.',
    isolation='Same executable/path,sole LIE_DIAG_Q2_REUSE4 OFF/ON;two8K diagnostic traces,two process warmups,four C1AR PP2048/chunk2048/TG128 corpus walks2/4/6/8K ABBA;MTPpaused.',
    same_binary=True,same_executable_path=True,same_GPU_fatbin_both=True,candidate_is_normal_default=False,
    normal_default_changed=False,selected_normal_build_unchanged='build/ssm-grid4-normal-r654',
    variant_environment_by_arm={'OFF':'0','ON':'1'},reference_is_retained_qualified_control=True,
    base_acceptance_receipt='docs/development/validation/qwen-q2-reuse4-component-r660-2026-10-31.json',
    base_preparation_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
    base_preparation_validation_sha256=sha(PREP/'result.json'),component_verification_sha256=sha(P/'publication-verification.json'),
    binary_source_sha256_at_build=build['source_sha256'],current_source_sha256=source,source_sha256=source,
    control_binary_sha256=build['binaries']['captured']['sha256'],candidate_binary_sha256=build['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=build['hip_fatbin_sha256'],hip_fatbin_sha256=build['hip_fatbin_sha256'],
    expected_image={role:dict(bytes=(R/pin['path']).stat().st_size,sha256=pin['sha256'])for role,pin in images.items()},
    loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'candidate'},'ON':{'parent':'parent','candidate':'candidate'}},
    loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate']},
    loaded_module_audit_scope='Actual complete current Q2 native and retained private images in both arms;other36 images statically exact,not a full runtime census.',
    loaded_module_audit_sha256=images['candidate']['sha256'],
    native_q2_kernel=names['parent'],candidate_q2_kernel=names['candidate'],expected_control_2k_counts=counts,
    expected_q2_dispatch_counts={'Q2_down_per_chunk':48,'chunks_per_profile':4,'Q2_down_per_profile':192},
    normal_HC_panel_preserved_both=True,HC_mirror_bytes_both=629145600,pack_kernel=current['pack_kernel'],
    selector='Private shared C17 ordinary2048-row/realQ2_K/M2560/K640/BN48 admission;immutable session scope;equal residency;no native retry after accepted failure.',
    qualification='R66033full arrays/1056FP64/changed-descriptor graphs/actual loaded images;R661shared C17 caller,three host-client links,all37 current images preserved. Model launch/rates remain pending.',
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    predecessor_artifact_hashes=read(P/prior['label']/'strong-closure.json')['artifact_hashes'],
    whole_seconds=2400,private_OFF_module_residency_proven=False,performance_assessed=False,
    normal_selected='R654',normal_selected_runtime_unchanged=True)
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all37_selected_GPU_images_exact=True,
    accepted_full_function_metadata_exact=True,actual_host_call_chain_verified=True,complete_model_overhead_included=True,
    build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['control_binary_sha256'],
    new_precision_narrowing=False,new_quantization=False,
    **{k:p[k]for k in ['native_q2_kernel','candidate_q2_kernel','expected_image']})
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={name:str((H/name).relative_to(R))for name in ['core-case.py','walk-review.py','profile-review.py','review.py',
    'storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']}
inputs['tokens.json']=current['local_inputs']['tokens.json'];inputs['qwen-bench']=build['binaries']['captured']['path']
for role,pin in images.items():inputs['expected-'+role+'.hsaco']=pin['path']
info=read(PREP/'masked-captured.log')
p.update(local_inputs=inputs,staged_sha256={n:sha(R/path)for n,path in inputs.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in inputs.items()},
    expected_build_info={'qwen-control':info,'qwen-candidate':info})
runner=(O/'window-runner.py').read_text()
runner=replace(runner,'expected_specs','def expected_specs():\n    return '+repr(specs))
scope=function(runner,'validate_scope');nodes=ast.parse(scope).body[0].body
fixed=next(n for n in nodes if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
legacy=ast.literal_eval(fixed.value)
obsolete=set(legacy)-set(p)
assert obsolete=={'candidate_requires_no_base_hc_override','candidate_requires_no_indexer_override',
    'control_is_saved_selected_R584','reference_is_R482_same_binary',
    'ordinary_IQ2_wide_automatic_both','retained_normal_reader_owned_bytes'},obsolete
values={k:p[k]for k in legacy if k not in obsolete}
for k in ['expected_control_2k_counts','normal_HC_panel_preserved_both','HC_mirror_bytes_both','pack_kernel']:values[k]=p[k]
lines=scope.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n']
runner=replace(runner,'validate_scope',''.join(lines));(H/'window-runner.py').write_text(runner)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
    ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
test=(E/'r652-ssm-grid4-fixed-model8k/test-method.py').read_text()
test=test.replace("OLD=E/'r622-ssm-lds-colour-model8k'","OLD=E/'r635-q2-code-global32-model8k'")
test=test.replace("assert p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']","assert p['staged_sha256']['qwen-bench']==p['control_binary_sha256']==p['candidate_binary_sha256']")
test=test.replace("assert p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']","assert all(s['binary']=='qwen-bench'for s in p['case_specs'])")
test=test.replace("p['native_kernel']","p['native_q2_kernel']").replace("p['candidate_kernel']","p['candidate_q2_kernel']")
test=test.replace('LIE_DIAG_SSM_GRID4_FIXED','LIE_DIAG_Q2_REUSE4').replace('[256,1,1,4096,64,1]','[256,1,1,5120,657,1]')
test=test.replace("for n in ['qwen-control','qwen-candidate']:","for n in ['qwen-control','qwen-candidate']:")
test=test.replace("str(r/n),'--suite'","str(r/'qwen-bench'),'--suite'")
test=test.replace("f=dummy/'qwen-control'","f=dummy/'qwen-bench'").replace('staged_files=14','staged_files=13')
(H/'test-method.py').write_text(test)
(H/'method-adaptation.json').write_text(json.dumps(dict(CPU_only=True,GPU_used=False,
    keeper_donor=str(O),reader_control_donor='r652-ssm-grid4-fixed-model8k',
    walk_reader_current_source=str(CURRENT/'walk-review.py'),
    keeper_changes=['expected_specs','validate_scope'],numerical_build=False,
    current_parent='R654 qualified by R655',normal_HC_and_SSM_preserved=True,future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,staged_files=len(inputs),cases=p['cases'],same_binary=True)))
