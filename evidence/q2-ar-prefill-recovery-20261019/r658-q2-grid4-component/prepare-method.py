# SPDX-License-Identifier: MIT
"""Derive one typed Q2 comparison from the exercised component keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r631-q2-code-address-component';P=E/'r655-ssm-grid4-normal8k'
LABEL='lie-q2-grid4-20261031-r658';CASES=['native-grid4']
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
b=read(H/'build-receipt.json');client=b['client']
assert b['passed']and not b['GPU_used']and b['numerical_objects_reused_exact']
assert read(H/'build-CPU-thermal/result.json')['exit_code']==0
assert read(H/'reader-CPU-thermal/result.json')['exit_code']==0
assert sha(R/client['path'])==client['sha256']
for name in ['launch-window.py','drive-window.py']:(H/name).write_bytes((OLD/name).read_bytes())
case=(OLD/'core-case.py').read_text()
old="assert index in (0,1) and p['cases']==['native-global32', 'global32-buffer128']"
assert case.count(old)==1
case=case.replace(old,"assert index==0 and p['cases']==['native-grid4']",1).replace('timeout=890','timeout=590')
(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R)),
    'review-q2-grid4-window.py':'tools/qualification/review-q2-grid4-window.py',
    'review-q2-grid4.py':'tools/qualification/review-q2-grid4.py',
    'review-q2-code-reuse.py':'tools/qualification/review-q2-code-reuse.py',
    'q2-array-oracle.py':'tools/qualification/q2-array-oracle.py',
    'review-attention-mask-union-run.py':'tools/qualification/review-attention-mask-union-run.py',
    'fixture':client['path']}
images={}
for role,pin in client['images'].items():
    assert sha(R/pin['path'])==pin['sha256']
    local['expected-'+role+'.hsaco']=pin['path']
    images[role]={k:pin[k]for k in ['sha256','bytes']}
copies={name:name for name in ['fixture','review-q2-grid4.py','review-q2-code-reuse.py',
    'q2-array-oracle.py','review-attention-mask-union-run.py','expected-parent.hsaco','expected-candidate.hsaco']}
contract=dict(operator='q2-grid4',target='gfx1151',m=2560,logical_k=640,physical_k=768,
    tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256=client['sha256'],
    original_argument_prefix=12,candidate_arguments=13,
    candidate_descriptor_argument=dict(index=12,bytes=4,offset=96,kernarg_bytes=100),
    images={role:{k:pin[k]for k in ['sha256','bytes','symbol','display_name']}for role,pin in client['images'].items()})
child=dict(schema='synapse-lie.q2-grid4-component.v1',cases=['fixture'],operator='q2-grid4',reference='native',
    fixture_argv=['./fixture','--qualify','arrays.bin.gz'],numerical_contract=contract,
    model_inference=False,quality_assessed=False,normal_default_changed=False,future_grant=False,
    staged_sha256={dest:sha(R/local[src])for dest,src in copies.items()},
    staged_sizes={dest:(R/local[src]).stat().st_size for dest,src in copies.items()})
(H/'component.json').write_text(json.dumps(child,sort_keys=True,indent=2)+'\n')
local['component.json']=str((H/'component.json').relative_to(R))
scope=dict(case='native-grid4',directory='native-grid4',comparison_id=1,binary='fixture',
    plan_file='component.json',plan_sha256=sha(H/'component.json'),copies=copies,
    function_symbols={role:pin['symbol']for role,pin in client['images'].items()})
prior=read(P/'window-plan.json');p=copy.deepcopy(read(OLD/'window-plan.json'))
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor',
          'method_checks_sha256','live_state_verified_for_new_scope']:p.pop(k,None)
for k in ['boot_id','registry_path','model_path','model_assets','authorization']:p[k]=prior[k]
p.update(schema='synapse-lie.q2-grid4-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,method_only_draft=True,
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    cases=CASES,case_seconds={'native-grid4':600},whole_seconds=1800,per_command_seconds=600,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],cpu_limit_mc=100000,future_grant=False,
    component_specs=[scope],loaded_images=images,local_inputs=local,
    staged_sha256={n:sha(R/path)for n,path in local.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in local.items()},
    operation_contract=dict(comparisons=1,complete_array_pairs=33,FP64_witnesses=1056,
        changed_input_graph_replays=3,actual_graphs=1,graph_kernel_nodes=2,
        explicit_graph_arguments=25,graph_dependency_edges=1,M=2560,logical_K=640,physical_K=768,
        threads=256,wave=32,timing_pairs_per_comparison=16,warmup_pairs_per_comparison=4,
        measured_pairs_per_comparison=12,calls_per_timing_arm=8,conditioning_calls=2),
    hypothesis='One coordinate-only group4 traversal of the current original Q2 down feature/descriptor grid, including partial groups. Exact R657 numerical objects and current native function;no precision, tile width, code transport, mirror, model or normal-default change.',
    comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,
        timing_scope='Complete eager operator plus stream synchronization wall time;two equal conditioning calls,eight calls per arm,two declared warmup and six alternating AB/BA pairs per distribution;no model PP/TG'),
    build_proof_sha256=sha(H/'build-receipt.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json'))
runner=(OLD/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
stage=stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr({'fixture':client['build_info']})+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope_source=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope_source).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={key:p[key]for key in ast.literal_eval(node.value)}
a=scope_source.index('    expected=');z=scope_source.index('\n',a)
scope_source=scope_source[:a]+'    expected='+repr(expected)+scope_source[z:]
runner=replace(runner,'validate_scope',scope_source)
main=function(runner,'main').replace("('fixture','fixture2')","('fixture',)")
main=main.replace('review-q2-code-address-window.py','review-q2-grid4-window.py')
runner=replace(runner,'main',main);(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r628-ssm-lds-layout-normal8k'","P = H.parent / 'r655-ssm-grid4-normal8k'")
freeze=replace(freeze,'closed_predecessor',function((P/'freeze-plan.py').read_text(),'closed_predecessor'))
freeze=freeze.replace('Freeze one component scope after verified R416 retirement and fresh live reads.','Freeze one Q2 scope after verified R655 retirement and fresh live reads.')
(H/'freeze-plan.py').write_text(freeze)
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r626-hc-down-buffer-component'","OLD=H.parent/'r631-q2-code-address-component'")
a=test.index('main=source_function(');z=test.index('assert ast.dump',a)
test=test[:a]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace(\"('fixture','fixture2')\",\"('fixture',)\").replace('review-q2-code-address-window.py','review-q2-grid4-window.py')\n"+test[z:]
test=test.replace("['fixture','fixture2']","['fixture']").replace("target='review-q2-code-address-window.py'","target='review-q2-grid4-window.py'")
test=test.replace('for index in [0,1]:','for index in [0]:')
(H/'test-method.py').write_text(test)
test=(OLD/'test-freeze.py').read_text().replace("H.parent/'r623-ssm-lds-colour-model256k/freeze-plan.py'","H.parent/'r655-ssm-grid4-normal8k/freeze-plan.py'")
test=test.replace("m.P.name=='r628-ssm-lds-layout-normal8k'","m.P.name=='r655-ssm-grid4-normal8k'")
(H/'test-freeze.py').write_text(test)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
p['source_sha256']=dict(b['prior_source_sha256']);p['source_sha256'].update(b['source_sha256'])
p['source_sha256']['tools/qualification/test-q2-code-reuse-review.py']=sha(R/'tools/qualification/test-q2-code-reuse-review.py')
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,cases=CASES,staged_files=len(local),whole_seconds=1800)))
