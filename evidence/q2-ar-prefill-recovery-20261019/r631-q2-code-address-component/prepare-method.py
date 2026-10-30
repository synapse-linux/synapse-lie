# SPDX-License-Identifier: MIT
"""Seal two Q2 component comparisons over the previously exercised keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r626-hc-down-buffer-component';PRIOR=E/'r628-ssm-lds-layout-normal8k'
LABEL='lie-q2-code-address-20261030-r631';CASES=['native-global32','global32-buffer128']
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
b=read(H/'build-receipt.json');assert b['passed']and not b['GPU_used']
assert read(H/'build-CPU-thermal/result.json')['exit_code']==0
assert read(H/'reader-CPU-thermal/result.json')['exit_code']==0
for name in ('launch-window.py','drive-window.py'):(H/name).write_bytes((OLD/name).read_bytes())
local={'core-case.py':str((H/'core-case.py').relative_to(R)),
    'review-q2-code-address-window.py':'tools/qualification/review-q2-code-address-window.py',
    'review-q2-code-address.py':'tools/qualification/review-q2-code-address.py',
    'review-q2-code-reuse.py':'tools/qualification/review-q2-code-reuse.py',
    'q2-array-oracle.py':'tools/qualification/q2-array-oracle.py',
    'review-attention-mask-union-run.py':'tools/qualification/review-attention-mask-union-run.py'}
specs=[];images={};clients={}
for index,role in enumerate(('global32','buffer128')):
    client=b['clients'][role];assert sha(R/client['path'])==client['sha256']
    binary='fixture'if index==0 else'fixture2';local[binary]=client['path'];clients[binary]=client['build_info']
    copies={'fixture':binary,**{name:name for name in ('review-q2-code-address.py','review-q2-code-reuse.py',
        'q2-array-oracle.py','review-attention-mask-union-run.py')}}
    for arm,key in [('parent',client['parent_kind']),('candidate',role)]:
        pin=client['images'][arm];name='expected-'+key+'.hsaco'
        assert sha(R/pin['path'])==pin['sha256']
        if name in local:assert local[name]==pin['path']
        local[name]=pin['path'];copies['expected-'+arm+'.hsaco']=name
        images[key]={k:pin[k]for k in ('sha256','bytes')}
    contract=dict(operator='q2-code-'+role,target='gfx1151',m=2560,logical_k=640,physical_k=768,
        tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256=client['sha256'],
        images={arm:{k:pin[k]for k in ('sha256','bytes','symbol','display_name')}
            for arm,pin in client['images'].items()})
    child=dict(schema='synapse-lie.q2-code-address-component.v1',cases=['fixture'],
        operator='q2-code-'+role,reference=client['parent_kind'],fixture_argv=['./fixture','--qualify','arrays.bin.gz'],
        numerical_contract=contract,model_inference=False,quality_assessed=False,
        normal_default_changed=False,future_grant=False,
        staged_sha256={dest:sha(R/local[src])for dest,src in copies.items()},
        staged_sizes={dest:(R/local[src]).stat().st_size for dest,src in copies.items()})
    file='component-'+role+'.json';(H/file).write_text(json.dumps(child,sort_keys=True,indent=2)+'\n')
    local[file]=str((H/file).relative_to(R))
    specs.append(dict(case=CASES[index],directory=CASES[index],comparison_id=index+1,binary=binary,
        plan_file=file,plan_sha256=sha(H/file),copies=copies,
        function_symbols={arm:pin['symbol']for arm,pin in client['images'].items()}))
case=(OLD/'core-case.py').read_text().replace("assert index==0 and p['cases']==['operand-buffer']",
    "assert index in (0,1) and p['cases']=="+repr(CASES))
case=case.replace(";(root/'loaded-images').mkdir()",'')
case=case.replace("str(root/'loaded-images')","str(root)")
case=case.replace("(root/'fixture.jsonl')","(root/'fixture.stdout.jsonl')")
case=case.replace('timeout=290','timeout=890')
(H/'core-case.py').write_text(case)
prior=read(PRIOR/'window-plan.json');p=copy.deepcopy(read(OLD/'window-plan.json'))
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor',
            'method_checks_sha256','live_state_verified_for_new_scope'):p.pop(key,None)
for key in ('boot_id','registry_path','model_path','model_assets','authorization'):p[key]=prior[key]
p.update(schema='synapse-lie.q2-code-address-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,
    method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
    cases=CASES,case_seconds={c:900 for c in CASES},whole_seconds=2400,per_command_seconds=900,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],cpu_limit_mc=100000,future_grant=False,
    min_disk_free_bytes=16*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
    component_specs=specs,loaded_images=images,local_inputs=local,
    staged_sha256={name:sha(R/path)for name,path in local.items()},
    staged_sizes={name:(R/path).stat().st_size for name,path in local.items()},
    operation_contract=dict(comparisons=2,complete_array_pairs=66,FP64_witnesses=2112,
        changed_input_graph_replays=6,actual_graphs=2,graph_kernel_nodes=4,
        explicit_graph_arguments=48,graph_dependency_edges=2,M=2560,logical_K=640,physical_K=768,
        threads=256,wave=32,timing_pairs_per_comparison=16,warmup_pairs_per_comparison=4,
        measured_pairs_per_comparison=12,calls_per_timing_arm=8,conditioning_calls=2),
    hypothesis='Exact original Q2 codes: native versus bounded global32 offsets, then generality-matched global32 versus buffer128 transport. Native already loads b128; no byte reduction, speed, precision or normal selection claim.',
    comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,
        timing_scope='Complete eager operator plus stream synchronization wall time, two equal conditioning calls, eight calls per arm, two declared warmups and six balanced pairs per distribution;no model PP/TG'),
    build_proof_sha256=sha(H/'build-receipt.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json'))
runner=(OLD/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
stage=stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr(clients)+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={key:p[key]for key in ast.literal_eval(node.value)}
a=scope.index('    expected=');z=scope.index('\n',a)
scope=scope[:a]+'    expected='+repr(expected)+scope[z:]
runner=replace(runner,'validate_scope',scope)
main=function(runner,'main').replace("('fixture',)","('fixture','fixture2')")
main=main.replace('review-hc-down-buffer-window.py','review-q2-code-address-window.py')
runner=replace(runner,'main',main)
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r623-ssm-lds-colour-model256k'",
    "P = H.parent / 'r628-ssm-lds-layout-normal8k'")
(H/'freeze-plan.py').write_text(freeze)
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r497-hc-down-reuse-component'",
    "OLD=H.parent/'r626-hc-down-buffer-component'")
a=test.index('main=source_function(');z=test.index('assert ast.dump',a)
test=test[:a]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace(\"('fixture',)\",\"('fixture','fixture2')\").replace('review-hc-down-buffer-window.py','review-q2-code-address-window.py')\n"+test[z:]
test=test.replace("name in ['fixture']","name in ['fixture','fixture2']")
test=test.replace("for name in ['fixture']:","for name in ['fixture','fixture2']:")
test=test.replace("target='review-hc-down-buffer-window.py'","target='review-q2-code-address-window.py'")
test=test.replace('for index in [0]:','for index in [0,1]:')
(H/'test-method.py').write_text(test)
(H/'test-freeze.py').write_text((OLD/'test-freeze.py').read_text().replace(
    "assert m.P.name=='r623-ssm-lds-colour-model256k'",
    "assert m.P.name=='r628-ssm-lds-layout-normal8k'"))
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
p['source_sha256']=dict(read(R/'docs/development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json')['source_sha256'])
p['source_sha256'].update(b['source_sha256'])
p['source_sha256']['tools/qualification/test-q2-code-address-review.py']=sha(R/'tools/qualification/test-q2-code-address-review.py')
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,cases=CASES,staged_files=len(local),whole_seconds=2400)))
