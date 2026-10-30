# SPDX-License-Identifier: MIT
"""Prepare one new HC scope; a pending R623 predecessor cannot admit GPU work."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r497-hc-down-reuse-component';P=E/'r623-ssm-lds-colour-model256k'
LABEL='lie-hc-down-buffer-20261030-r626'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def function(source,name):
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
def replace(source,name,new):
    old=function(source,name);assert source.count(old)==1
    return source.replace(old,new.rstrip()+'\n',1)
assert not (H/'method-draft.json').exists()
b=read(H/'build-result.json');assert b['passed'] and not b['GPU_used']
for item in (b['binary'],b['exact_numerical_object'],b['exact_native_fallback_object']):
    assert sha(R/item['path'])==item['sha256']
for name in ('launch-window.py','drive-window.py'):(H/name).write_bytes((OLD/name).read_bytes())
case=(OLD/'core-case.py').read_text()
case=case.replace("index in [0,1,2]and p['cases']==['selected-reuse','matched-reuse','selected-matched']",
    "index==0 and p['cases']==['operand-buffer']")
case=case.replace('timeout=890','timeout=290')
(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R)),
    'review-hc-down-buffer-window.py':'tools/qualification/review-hc-down-buffer-window.py',
    'review-hc-down-buffer.py':b['independent_reader']['path'],
    'review-hc-down-buffer-base.py':b['independent_base_reader']['path'],
    'fixture':b['binary']['path']}
image=read(E/'r625-hc-down-buffer-preparation/ISA-audit.json')['image']
images={role:dict(sha256=image['sha256'],bytes=image['bytes']) for role in ('parent','candidate')}
for role in images:
    path=H/('expected-'+role+'.hsaco');path.write_bytes((R/image['path']).read_bytes())
    local[path.name]=str(path.relative_to(R))
copies={'fixture':'fixture','review-hc-down-buffer.py':'review-hc-down-buffer.py',
    'review-hc-down-buffer-base.py':'review-hc-down-buffer-base.py',
    **{'loaded-images/expected-'+role+'.hsaco':'expected-'+role+'.hsaco' for role in images}}
child=dict(schema='synapse-lie.hc-down-buffer-component.v1',cases=['fixture'],
    axis='original-F16-raw-buffer128-addressing',variant_pair=[0,1],
    function_symbols=b['function_symbols'],array_encoding='hc-chain-typed-v1',
    performance_assessed=True,model_inference=False,quality_assessed=False,
    normal_default_changed=False,future_grant=False,loaded_images=images,
    staged_sha256={dest:sha(R/local[src]) for dest,src in copies.items()},
    staged_sizes={dest:(R/local[src]).stat().st_size for dest,src in copies.items()})
(H/'component.json').write_text(json.dumps(child,sort_keys=True,indent=2)+'\n')
local['component.json']=str((H/'component.json').relative_to(R))
prior=read(P/'window-plan.json');p=copy.deepcopy(read(OLD/'window-plan.json'))
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor',
            'method_checks_sha256','live_state_verified_for_new_scope'):
    p.pop(key,None)
for key in ('boot_id','registry_path','model_path','model_assets','authorization'):p[key]=prior[key]
p.update(schema='synapse-lie.hc-down-buffer-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    cases=['operand-buffer'],case_seconds={'operand-buffer':300},whole_seconds=1200,per_command_seconds=600,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],cpu_limit_mc=100000,future_grant=False,
    min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
    component_specs=[dict(case='operand-buffer',directory='operand-buffer',comparison_id=1,binary='fixture',
        plan_file='component.json',plan_sha256=sha(H/'component.json'),copies=copies,function_symbols=b['function_symbols'])],
    operation_contract=dict(comparisons=1,complete_array_pairs=120,explicit_selected_shape_array_pairs=104,
        separately_labelled_native_fallback_pairs=16,FP64_witnesses=216,timed_complete_arrays=168,
        changed_input_graph_replays=3,actual_graphs=3,graph_kernel_nodes=8,explicit_graph_arguments=32,
        graph_dependency_edges=5,private_rows=2048,M=320,K=10240,threads=256,
        timing_pairs_per_comparison=14,warmup_pairs_per_comparison=2,measured_pairs_per_comparison=12,
        calls_per_event=48,distinct_timing_banks=3,prewarm_graph_replays_per_arm=64,
        prewarm_calls_per_arm=192,equal_idle_ms_per_arm=500),
    loaded_images=images,local_inputs=local,staged_sha256={n:sha(R/f) for n,f in local.items()},
    staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,
        timing_scope='Same-process events over complete down/SiLU/F32/RN-half;3distinct operand banks,500ms idle and64graph replays per arm outside events,48calls per event,2warmup+12balanced pairs;not model PP/TG'),
    hypothesis='Only raw-buffer128/32-bit address delivery for original F16 W/X;exact native fixed-surface control,64x32/BK256/1buffer,original ordered K16 FP32 chains,0.25SiLU and both F32/RN-half outputs. No speed prediction;full arrays/FP64/graphs/loaded-image acceptance before timing interpretation.',
    build_proof_sha256=sha(H/'build-result.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-hc-down-buffer-preparation-r625-2026-10-30.json'))
runner=(OLD/'window-runner.py').read_text();stage=function(runner,'stage_bundle')
a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
stage=stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr({'fixture':b['build_info']})+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope');node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets))
expected={k:p[k] for k in ast.literal_eval(node.value)}
a=scope.index('    expected=');z=scope.index('\n',a)
scope=scope[:a]+'    expected='+repr(expected)+scope[z:];runner=replace(runner,'validate_scope',scope)
main=function(runner,'main').replace("('fixture','fixture2','fixture3')","('fixture',)")
main=main.replace('review-hc-down-reuse-window.py','review-hc-down-buffer-window.py')
runner=replace(runner,'main',main);(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r485-q8-local-owner-component'","OLD=H.parent/'r497-hc-down-reuse-component'")
start=test.index('main=source_function(');end=test.index('assert ast.dump',start)
test=test[:start]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace(\"('fixture','fixture2','fixture3')\",\"('fixture',)\").replace('review-hc-down-reuse-window.py','review-hc-down-buffer-window.py')\n"+test[end:]
test=test.replace("['fixture','fixture2','fixture3']","['fixture']").replace("target='review-hc-down-reuse-window.py'","target='review-hc-down-buffer-window.py'").replace('for index in [0,1,2]:','for index in [0]:')
(H/'test-method.py').write_text(test)
freeze=(OLD/'freeze-plan.py').read_text()
for node in ast.parse(freeze).body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='P' for t in node.targets):
        old=''.join(freeze.splitlines(keepends=True)[node.lineno-1:node.end_lineno]);freeze=freeze.replace(old,"P = H.parent / 'r623-ssm-lds-colour-model256k'\n",1);break
freeze=replace(freeze,'closed_predecessor',function((P/'freeze-plan.py').read_text(),'closed_predecessor'))
freeze=freeze.replace("'method-verified-thermal/result.json'","'method-thermal/result.json'")
(H/'freeze-plan.py').write_text(freeze)
for field,name in (('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')):
    p[field]=sha(H/name)
new_sources=['hc-down-buffer-fixture-compose.py','hc-down-buffer-graph.h','hc-down-buffer-graph.hpp',
    'hc-down-buffer-gpu.cpp','review-hc-down-buffer.py','review-hc-down-buffer-window.py',
    'test-hc-down-buffer-graph.c','test-hc-down-buffer-review.py','test-hc-down-buffer-fixture-compose.py',
    'hc-down-chain-gpu.cpp','review-hc-down-chain.py','hc-down-graph-inspect.hpp',
    'capture-loaded-main.cpp','capture-loaded-hip-code.hpp']
p['source_sha256']=dict(read(E/'r625-hc-down-buffer-preparation/self-check.json')['source_sha256'])
p['source_sha256'].update({'tools/qualification/'+name:sha(R/'tools/qualification'/name) for name in new_sources})
p['source_sha256']['tools/qualification/hc_down_buffer_component/CMakeLists.txt']=sha(R/'tools/qualification/hc_down_buffer_component/CMakeLists.txt')
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=p['cases'],pending_predecessor=prior['label'])))
