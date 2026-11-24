# SPDX-License-Identifier: MIT
"""Prepare normal R648 versus automatic R654 using the retained exact run method."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r652-ssm-grid4-fixed-model8k';P=E/'r653-ssm-grid4-fixed-model256k'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(text,name,new):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(True)
    return ''.join(lines[:node.lineno-1])+new.rstrip()+'\n'+''.join(lines[node.end_lineno:])

old=read(O/'window-plan.json');p=dict(old)
build_path=E/'r654-ssm-grid4-normal-preparation/build-receipt.json'
b=read(build_path);v=read(build_path.parent/'preparation-verification.json')
c=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
assert b['passed'] and v['passed'] and b['normal_HC_panel_preserved']
assert read(P/'publication-verification.json')['passed']
for record in [b,c]:
    for pin in [*record['archives'].values(),*record['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
label='lie-ssm-grid4-normal8k-20261031-r655';schema='synapse-lie.ssm-grid4-normal8k.v1'
specs=read(O/'window-plan.json')['case_specs']
for spec in specs:spec['binary']='qwen-candidate' if spec['candidate'] else 'qwen-control'
spec_source='def expected_specs():\n return '+repr(specs)+'\n'
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','test-method.py',
             'storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json',
             'launch-window.py','drive-window.py','replay.py','collect.py','external-check.py','observe.py']:
    text=(O/name).read_text().replace(old['label'],label).replace(old['schema'],schema)
    if name=='core-case.py':
        text=text.replace(" env['LIE_DIAG_SSM_Q8_BUFFER']='0'\n",'')
        text=text.replace(" env['LIE_DIAG_SSM_GRID4_FIXED']='1'if spec['candidate']else'0'\n",'')
        text=text.replace('same_binary=True','same_binary=False')
    elif name=='review.py':
        text=text.replace('Frozen original-IQ2 global32 shared-model comparison;canonical walks and late fallback.',
            'Frozen normal SSM comparison; exact core walks, outputs, images and signed timing.')
        text=replace_function(text,'expected_specs',spec_source)
        text=text.replace("LIE_DIAG_SSM_Q8_BUFFER='0',",'')
        text=text.replace("LIE_DIAG_SSM_GRID4_FIXED='1'if s['candidate']else'0',",'')
        text=text.replace("v['same_binary']is True","v['same_binary']is False")
        text=replace_function(text,'check', '''def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.ssm-grid4-normal8k.v1' and p['case_specs']==expected_specs()
 assert p['cases']==[s['name'] for s in expected_specs()] and p['candidate_is_normal_default'] is True
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 for key in ['passed','shared_frontends','accepted_numerical_functions_and_metadata_exact',
     'other36_complete_GPU_images_exact','shared_C17_policy_with_one_added_route',
     'actual_host_call_chain_verified','complete_model_overhead_included',
     'all_other_archive_members_exact','normal_HC_panel_preserved_both']:
  assert b[key] is True,key
 for key in ['same_binary','same_executable_path','same_GPU_fatbin_both','normal_default_changed']:
  assert b[key] is False and p[key] is False,key
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['control_binary_sha256']==p['control_binary_sha256']==p['staged_sha256']['qwen-control']
 assert b['candidate_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-candidate']
 assert p['control_binary_sha256']!=p['candidate_binary_sha256']
 assert b['control_hip_fatbin_sha256']==p['control_hip_fatbin_sha256']
 assert b['candidate_hip_fatbin_sha256']==p['hip_fatbin_sha256']
 assert p['control_hip_fatbin_sha256']!=p['hip_fatbin_sha256']
 assert p['normal_environment_has_no_grid4_override'] is True and p['profile_depths']==[8192]
 assert 'variant_environment_by_arm' not in p
 assert not b['new_precision_narrowing'] and not b['new_quantization']
 for k in ['native_kernel','candidate_kernel','expected_image']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p) for i in [0,1]]
 runs=[check_case(r,i,p) for i in range(2,8)]
 assert profiles[0]['output_ids']==profiles[1]['output_ids']
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=[timing_ledger(*profiles,p)],
  actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,diagnostic_frontiers=2,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_grid4_fixed_launches_verified=True,
  actual_automatic_normal_selection_verified=True,normal_HC_panel_preserved_both=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,ABBA=True)
''')
    elif name=='profile-review.py':
        text=text.replace('Exact IQ2 address selection, native tails/late fallback and signed closure.',
            'Actual normal SSM selection, retained HC, complete geometry and signed closure.')
    elif name=='test-method.py':
        text=text.replace("OLD=E/'r622-ssm-lds-colour-model8k'","OLD=E/'r652-ssm-grid4-fixed-model8k'")
        text=text.replace("assert p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']",
            "assert p['staged_sha256']['qwen-control']!=p['staged_sha256']['qwen-candidate']")
        text=text.replace("assert p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']",
            "assert p['local_inputs']['qwen-control']!=p['local_inputs']['qwen-candidate']")
        text=text.replace("assert p['same_binary']is True and p['same_executable_path']is True and p['candidate_is_normal_default']is False",
            "assert p['same_binary']is False and p['same_executable_path']is False and p['candidate_is_normal_default']is True")
        text=text.replace("('wrong-same-binary',lambda q:q.__setitem__('same_binary',False))",
            "('wrong-same-binary',lambda q:q.__setitem__('same_binary',True))")
        text=text.replace("('private-env',lambda q:q['variant_environment_by_arm'].__setitem__('ON','0'))",
            "('private-env',lambda q:q.__setitem__('normal_environment_has_no_grid4_override',False))")
        text=text.replace("('false-same-binary-record',lambda q:q.__setitem__('same_binary',False))",
            "('wrong-same-binary-record',lambda q:q.__setitem__('same_binary',True))")
    (H/name).write_text(text)

previous=read(P/'window-plan.json')
sources=dict(b['source_sha256']);sources.update(v['additional_verified_source_sha256'])
sources['third_party/gufo/qwen-f16-projection-port.json']=sha(R/'third_party/gufo/qwen-f16-projection-port.json')
control_image=build_path.parent/'selected-view-images/co00.hsaco'
candidate_image=R/b['numerical_image']['path']
expected_image={role:dict(bytes=f.stat().st_size,sha256=sha(f)) for role,f in [('parent',control_image),('candidate',candidate_image)]}
assert expected_image['parent']['sha256']!=expected_image['candidate']['sha256']
p.update(label=label,schema=schema,method_only_draft=True,case_specs=specs,cases=[s['name'] for s in specs],
    hypothesis='Automatic normal shared C17 SSM fixed-grid selection preserves the R653 qualified body and current HC.',
    isolation='Saved normal R648 versus normal R654; no SSM diagnostic override; two8Kprofiles,two warmups,four PP2048/TG128 C1AR ABBA walks through8K.',
    same_binary=False,same_executable_path=False,same_GPU_fatbin_both=False,
    candidate_is_normal_default=True,normal_default_changed=False,normal_environment_has_no_grid4_override=True,
    selected_normal_build_unchanged='build/hc-up-panel-normal-r648',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-grid4-fixed-model256k-r653-2026-10-31.json',
    base_preparation_receipt=str(build_path.relative_to(R)),build_receipt_sha256=sha(build_path),
    component_verification_sha256=sha(P/'publication-verification.json'),
    binary_source_sha256_at_build=b['source_sha256'],current_source_sha256=sources,source_sha256=sources,
    control_binary_sha256=c['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=c['hip_fatbin_sha256'],hip_fatbin_sha256=b['shared_fatbin_sha256'],
    expected_image=expected_image,loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'candidate','candidate':'candidate'}},
    selector='Automatic normal C17 fixed-grid route; exact qualified shape/span envelope; established fallback outside it.',
    qualification='Same full instructions/metadata as R651/R653;65CPU tests and current actual HIP/C17/three-client link gates pass;normal model gate pending.',
    predecessor_pending=previous['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    loaded_module_audit_scope='Actual complete selected SSM/HC projection image per arm;other36images statically exact,not a runtime census.',
    loaded_module_audit_sha256=expected_image['candidate']['sha256'],
    whole_seconds=1800,binary_or_kernel_rebuilt=False,
    decision_protocol='Keep every signed sample. Retain PP only with positive aggregate and both order pairs;no arbitrary gain floor or fitted context cutoff. Do not promote normal artifact if the aggregate AR guard is negative in both orders;investigate that cost separately even with unchanged dispatch.',
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
p.pop('predecessor',None);p.pop('variant_environment_by_arm',None)
p['variant_selection_by_arm']={'OFF':'selected normal R648','ON':'automatic normal R654'}
binding=dict(passed=True,shared_frontends=True,same_binary=False,same_executable_path=False,same_GPU_fatbin_both=False,
    accepted_numerical_functions_and_metadata_exact=True,other36_complete_GPU_images_exact=True,
    shared_C17_policy_with_one_added_route=True,all_other_archive_members_exact=True,
    actual_host_call_chain_verified=True,complete_model_overhead_included=True,normal_HC_panel_preserved_both=True,
    control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
    control_hip_fatbin_sha256=p['control_hip_fatbin_sha256'],candidate_hip_fatbin_sha256=p['hip_fatbin_sha256'],
    build_receipt_sha256=p['build_receipt_sha256'],new_precision_narrowing=False,new_quantization=False,normal_default_changed=False,
    native_kernel=p['native_kernel'],candidate_kernel=p['candidate_kernel'],expected_image=expected_image)
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={'tokens.json':old['local_inputs']['tokens.json']}
for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']:
    inputs[name]=str((H/name).relative_to(R))
inputs.update({'qwen-control':c['binaries']['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],
    'expected-parent.hsaco':str(control_image.relative_to(R)),'expected-candidate.hsaco':str(candidate_image.relative_to(R))})
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f) for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()},
    expected_build_info={'qwen-control':json.loads((E/'r648-hc-up-panel-normal-preparation/masked-captured.log').read_text()),
                         'qwen-candidate':json.loads((build_path.parent/'masked-captured.log').read_text())})
runner=(O/'window-runner.py').read_text()
runner=replace_function(runner,'expected_specs',spec_source)
node=next(x for x in ast.parse(runner).body if isinstance(x,ast.FunctionDef) and x.name=='validate_scope')
fixed=next(x for x in node.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fixed' for t in x.targets))
keys=ast.literal_eval(fixed.value).keys()
values={k:p[k] for k in keys if k!='variant_environment_by_arm'}
for k in ['normal_environment_has_no_grid4_override','variant_selection_by_arm']:values[k]=p[k]
lines=runner.splitlines(True);lines[fixed.lineno-1]='    fixed = '+repr(values)+'\n'
(H/'window-runner.py').write_text(''.join(lines))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,normal_comparison=True,GPU_used=False,predecessor=previous['label'],cases=p['cases'])),flush=True)
