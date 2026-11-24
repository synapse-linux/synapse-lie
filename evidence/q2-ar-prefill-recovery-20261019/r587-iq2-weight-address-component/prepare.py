# SPDX-License-Identifier: MIT
"""Bind exact IQ2 clients to one raw/mixed scope; no remote access or GPU work."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r536-iq2-feature-half-stage-component';LAST=E/'r586-ssm-q8-buffer-normal8k'
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def packed(value):return(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
def function_replace(source,name,replacement):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    lines=source.splitlines(keepends=True);return ''.join(lines[:node.lineno-1])+replacement+'\n\n'+''.join(lines[node.end_lineno:])

assert not(H/'method-draft.json').exists()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
receipt_path=R/'docs/development/validation/qwen-iq2-weight-address-qualifier-2026-10-29.json'
receipt=read(receipt_path);q=E/'r583-iq2-weight-address-qualifier';build=read(q/'build-result.json')
assert receipt['passed']and not receipt['GPU_used']and not receipt['numerical_objects_recompiled']
for name,digest in receipt['source_sha256'].items():assert sha(R/name)==digest,name
for item in receipt['qualified_clients']['members']:assert sha(R/item['path'])==item['sha256'],item['path']
current=read(E/'CURRENT.json');assert current['selected_build']=='build/q2-ssm-q8-buffer-normal-r584'
assert current['active_gpu_window']is None and current['owned_gpu_work_remaining']is False
prior=read(LAST/'window-plan.json');seed=read(OLD/'window-plan.json')
label='lie-iq2-weight-address-20261030-r587'
for name in ['launch-window.py','drive-window.py']:shutil.copyfile(LAST/name,H/name)
for old,new in [('core-case.py','nested-core-case.py'),('review-root.py','nested-review.py')]:shutil.copyfile(OLD/old,H/new)
external=(LAST/'external-check.py').read_text();assert external.count('lie-ssm-q8-buffer-normal8k-20261029-r585')==1
(H/'external-check.py').write_text(external.replace('lie-ssm-q8-buffer-normal8k-20261029-r585',label))
common={
    'stage-review.py':'tools/qualification/review-iq2-weight-address.py',
    'review-iq2-feature-wave-output.py':'tools/qualification/review-iq2-feature-wave-output.py',
    'review-iq2-feature-wide.py':'tools/qualification/review-iq2-feature-wide.py',
    'review-iq2-real-route.py':'tools/qualification/review-iq2-real-route.py',
    'review-iq2-halfwave.py':'tools/qualification/review-iq2-halfwave.py',
    'review-iq2-weight-raw.py':'tools/qualification/review-iq2-weight-raw.py',
    'review-ssm-register-b.py':'tools/qualification/review-ssm-register-b.py',
    'review-ssm-wave16.py':'tools/qualification/review-ssm-wave16.py',
    'route-review.py':str((E/'r349-iq2-real-mixed-paired/route-review.py').relative_to(R)),
    'oracle-grid.json':str((E/'r349-iq2-real-mixed-paired/oracle-grid.json').relative_to(R)),
    'real-routes.json':'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'}
inputs=dict(common)
inputs.update({name:str((H/name).relative_to(R))for name in ['core-case.py','nested-core-case.py','nested-review.py','review.py']})
for mode in ['raw','global32','buffer32']:
    inputs['fixture-'+mode]=build['fixtures'][mode]['path']
    for role in (['parent','candidate']if mode=='raw'else['parent','carry','candidate']):
        inputs[f'expected-{mode}-{role}.hsaco']=str((q/f'expected-{mode}-{role}.hsaco').relative_to(R))
hashes={n:sha(R/f)for n,f in inputs.items()};sizes={n:(R/f).stat().st_size for n,f in inputs.items()}
identities={}
for mode in ['raw','global32','buffer32']:
    name='fixture-'+mode;call=subprocess.run([str(R/inputs[name]),'--build-info'],capture_output=True,timeout=20)
    assert call.returncode==0
    identities[name]=json.loads(call.stdout)
    assert identities[name]['synthetic']is True and identities[name]['model_inference']is False
    (H/('masked-'+mode+'-build-info.json')).write_bytes(call.stdout)
aliases={};children={};symbols=build['numerical_symbols']
for mode in ['raw','global32','buffer32']:
    aliases[mode]={name:name for name in common}
    aliases[mode]['fixture']='fixture-'+mode
    roles=['parent','candidate']if mode=='raw'else['parent','carry','candidate']
    for role in roles:aliases[mode]['expected-'+role+'.hsaco']=f'expected-{mode}-{role}.hsaco'
    child=dict(label=label+'-'+mode,model_inference=False,
        staged_sha256={name:hashes[source]for name,source in aliases[mode].items()},
        loaded_images={role:dict(bytes=sizes[f'expected-{mode}-{role}.hsaco'],sha256=hashes[f'expected-{mode}-{role}.hsaco'])for role in roles})
    if mode=='raw':
        child.update(schema='synapse-lie.iq2-weight-byte-transport.v1',performance_assessed=False,
            experts=11,source_bytes=4646400,tuple_bytes=5632000,alignment_phases=8,arms=3)
    else:
        functions=dict(native64=symbols['NATIVE64'],native128=symbols['CONTROL'],candidate=symbols[mode.upper()])
        names={role:subprocess.check_output(['c++filt',symbol],text=True).strip()for role,symbol in
            dict(parent=functions['native64'],carry=functions['native128'],candidate=functions['candidate']).items()}
        assert all('RoutedIq2'in name and not name.startswith('_Z')for name in names.values())
        child.update(schema='synapse-lie.iq2-feature-weight-'+mode+'-mixed.v1',
            operator='iq2-feature-weight-'+mode+'-real',address_mode=mode,
            cases=['gather0','gather1','profile0','profile1'],case_gather_modes={'gather0':0,'gather1':1},
            case_seconds={'gather0':900,'gather1':900,'profile0':300,'profile1':300},
            control_features=128,candidate_features=128,candidate_tile_rows=128,
            profiler_path='/opt/rocm/bin/rocprofv3',symbols=functions,profile_kernel_names=names,
            real_route_data_sha256=hashes['real-routes.json'])
    children[mode]=child
specs=[dict(name='raw',mode='raw',inner_index=None)]
for indices in [[0,1],[2,3]]:
    for mode in ['global32','buffer32']:
        for index in indices:specs.append(dict(name=mode+'-'+children[mode]['cases'][index],mode=mode,inner_index=index))
cases=[x['name']for x in specs]
plan=dict(schema='synapse-lie.iq2-weight-address-window.v1',label=label,
    method_only_draft=True,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    boot_id=prior['boot_id'],registry_path=prior['registry_path'],model_assets=prior['model_assets'],model_path=prior['model_path'],
    cases=cases,case_specs=specs,fixture_names=['fixture-raw','fixture-global32','fixture-buffer32'],
    child_plans=children,child_plan_sha256={mode:hashlib.sha256(packed(child)).hexdigest()for mode,child in children.items()},
    inner_aliases=aliases,case_seconds={s['name']:180 if s['mode']=='raw'else 900 if s['inner_index']<2 else 300 for s in specs},
    whole_seconds=7200,per_command_seconds=900,review_seconds=1200,cpu_limit_mc=100000,
    min_memory_available_kib=64*1024**2,runtime_min_memory_available_kib=16*1024**2,
    min_storage_free_bytes=24*1024**3,runtime_min_storage_free_bytes=4*1024**3,
    installed_files=seed['installed_files'],profiler_path=seed['profiler_path'],
    fixed_environment={},leases=[],lease_policy='owner-waived-five-fds',ports=[],future_grant=False,
    model_inference=False,model_selected=False,model_throughput_assessed=False,quality_assessed=False,
    production_default_changed=False,MTP_optimization_paused=True,
    raw_array_collection='Four complete numerical GZip arrays and one full raw transport archive retained/hash verified on .157;independent exact CPUreplay,not local payload-copy claim.',
    comparison_contract=seed['comparison_contract'],operation_contract=seed['operation_contract'],array_encoding=seed['array_encoding'],
    hypothesis='One original-IQ2 addressing axis: uniform64-bit expert base plus bounded32-bit relative offsets,global versus buffer delivery. Preserve original66-byte codes/scales,K16order,WMMA,F32/SwiGLU,all barriers/tails and existingF16activation.',
    source_sha256=receipt['source_sha256'],prior_CPU_static_preparation_sha256=sha(receipt_path),
    local_inputs=inputs,staged_sha256=hashes,staged_sizes=sizes,preflight_identities=identities,
    authorization='Standing user authorization for all necessary .157 tests and CPU100C. Original-FD/peerwaivers:leases=[],no lock or port claim. Fresh boot/registry/KFD/modelstat/resources,own bounded groups/strong/release/two external scans/exact CPUreplay required. No model payload/hash/conversion/remote build/install/tuning/foreign cleanup/future grant.',
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(LAST/'window-plan.json'))
source=(OLD/'window-runner.py').read_text()
old_inventory=next(n for n in ast.walk(ast.parse(source))if isinstance(n,ast.Compare)and ast.get_source_segment(source,n.left)=='set(expected)')
old_set=ast.get_source_segment(source,old_inventory.comparators[0]);source=source.replace(old_set,repr(set(inputs)),1)
source=source.replace("name == 'fixture'","name.startswith('fixture-')")
source=source.replace("for name in ('fixture',):","for name in p['fixture_names']:")
source=source.replace("        info=json.loads((root/'fixture-preflight.log').read_text())\n        validate_preflight(info)","            validate_preflight(json.loads(check.stdout),name,p)")
source=function_replace(source,'validate_preflight',"def validate_preflight(info,name,p):\n    exact(info,p['preflight_identities'][name])")
variable={'method_only_draft','source_commit','source_sha256','local_inputs','staged_sha256','staged_sizes',
    'predecessor_pending','predecessor_pending_plan_sha256','previous_registry_event','previous_registry_sha256',
    'method_checks_sha256','predecessor','analysis_source_sha256','source_has_frozen_uncommitted_qualification_updates',
    'live_state_verified_for_new_scope','runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256'}
fixed={k:v for k,v in plan.items()if k not in variable}
validation="def validate_scope(p,method_only=False):\n    fixed = "+repr(fixed)+"\n    exact({key:p[key]for key in fixed},fixed)\n    if not method_only and(p.get('method_only_draft')is not False or p.get('predecessor_pending')):raise RuntimeError('draft cannot admit')\n    names = "+repr(set(inputs))+"\n    if not all(set(p[k])==names for k in ['local_inputs','staged_sha256','staged_sizes']):raise RuntimeError('stage inventory differs')\n    for n in names:\n        if type(p['staged_sizes'][n])is not int or p['staged_sizes'][n]<1:raise RuntimeError('stage size differs')\n        d=p['staged_sha256'][n]\n        if type(d)is not str or len(d)!=64 or any(c not in '0123456789abcdef'for c in d):raise RuntimeError('stage digest differs')\n"
source=function_replace(source,'validate_scope',validation)
(H/'window-runner.py').write_text(source)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:plan[key]=sha(H/name)
for path in H.glob('*.py'):ast.parse(path.read_text())
(H/'method-draft.json').write_bytes(packed(plan))
print(json.dumps(dict(passed=True,GPU_used=False,model_inference=False,draft_only=True,
    stage_files=len(inputs),case_names=cases,exact_numerical_objects_reused=True)))
