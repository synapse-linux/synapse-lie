# SPDX-License-Identifier: MIT
"""Bind the compiled lossless panel fixture to the unchanged exercised keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r626-hc-down-buffer-component';PREP=E/'r643-hc-up-panel-implementation';PRIOR=E/'r641-attention-wave-model256k'
LABEL='lie-hc-up-panel-20261031-r644'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,new):
    old=function(source,name);assert source.count(old)==1
    return source.replace(old,new.rstrip()+'\n',1)
assert not (H/'method-draft.json').exists()
receipt=R/'docs/development/validation/qwen-hc-up-panel-implementation-r643-2026-10-31.json'
qualified=read(receipt);assert qualified['passed'] and not qualified['GPU_used']
assert qualified['implementation']['private_numerical_kernels_present']
for group in ('source_sha256','evidence_sha256','normal_linked_product_sha256'):
    for path,want in qualified[group].items():assert sha(R/path)==want,path
assert read(PREP/'retention-check.json')['passed']
b=read(PREP/'qualifier-receipt.json');a=read(PREP/'isa-receipt.json')
assert sha(R/b['frozen_binary']['path'])==b['frozen_binary']['sha256']
for name in ('launch-window.py','drive-window.py'):(H/name).write_bytes((OLD/name).read_bytes())
case=(OLD/'core-case.py').read_text().replace("['operand-buffer']","['panel-up']").replace('timeout=290','timeout=890')
(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R)),
    'review-hc-up-panel-window.py':'tools/qualification/review-hc-up-panel-window.py',
    'review-hc-up-panel.py':'tools/qualification/review-hc-up-panel.py',
    'review-hc-mix-parallel.py':'tools/qualification/review-hc-mix-parallel.py',
    'fixture':b['frozen_binary']['path']}
images={}
for role,item in b['expected_images'].items():
    source=R/item['path'];assert sha(source)==item['sha256']
    path=H/('expected-'+role+'.hsaco');path.write_bytes(source.read_bytes())
    local[path.name]=str(path.relative_to(R));images[role]=dict(sha256=sha(source),bytes=source.stat().st_size)
symbols={'pack':a['pack']['symbol']}
for x in a['private_variants']:
    symbols[x['role']+'_native']=x['parent_symbol'];symbols[x['role']+'_panel']=x['private_symbol']
symbols['inject']=next(x['symbol'] for x in a['native_function_bytes_and_metadata_exact']
    if x['role']=='deferred' and 'HcInjectDeferredNormKernel' in x['symbol'])
operation=dict(comparisons=1,raw_pack_alignments=8,raw_pack_original_elements=26214400,
    numerical_records=35,complete_array_pairs=121,FP64_witnesses=560,original_panel_permutations=43,
    changed_input_graph_replays=6,actual_graphs=38,graph_kernel_nodes=65,graph_dependency_edges=27,
    private_rows=2048,numerical_rows=[96,127,128,129,2047,2048,2049],M=10240,K=320,
    consumer_threads=512,pack_threads=256,consumer_routes=2,optional_deferred_injection=True,
    timing_cells=6,timing_pairs_per_cell=8,warmup_pairs_per_cell=2,measured_pairs_per_cell=6,
    calls_per_event=32,distinct_timing_banks=3,prewarm_graph_replays_per_arm=8,
    timing_scopes=['resident-consumer','prepare-plus-consumer'],original_and_mirror_resident_in_both_arms=True,
    numerical_reduction_or_precision_changed=False)
copies={'fixture':'fixture','review-hc-up-panel.py':'review-hc-up-panel.py',
    'review-hc-mix-parallel.py':'review-hc-mix-parallel.py',
    **{'loaded-images/expected-'+role+'.hsaco':'expected-'+role+'.hsaco' for role in images}}
child=dict(schema='synapse-lie.hc-up-panel-component.v1',cases=['fixture'],
    axis='original-F16-HC-up-K32-panel-weight-delivery',variant_pair=[0,1],function_symbols=symbols,
    array_encoding='LIEHCP01',operation_contract=operation,performance_assessed=True,
    model_inference=False,quality_assessed=False,normal_default_changed=False,future_grant=False,
    loaded_images=images,staged_sha256={dest:sha(R/local[src]) for dest,src in copies.items()},
    staged_sizes={dest:(R/local[src]).stat().st_size for dest,src in copies.items()})
(H/'component.json').write_text(json.dumps(child,sort_keys=True,indent=2)+'\n')
local['component.json']=str((H/'component.json').relative_to(R))
prior=read(PRIOR/'window-plan.json');old=read(OLD/'window-plan.json');p=copy.deepcopy(old)
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor',
    'method_checks_sha256','live_state_verified_for_new_scope'):p.pop(key,None)
for key in ('boot_id','registry_path','model_path','model_assets','authorization'):p[key]=prior[key]
p.update(schema='synapse-lie.hc-up-panel-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
    cases=['panel-up'],case_seconds={'panel-up':930},whole_seconds=2400,per_command_seconds=900,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],cpu_limit_mc=100000,future_grant=False,
    min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
    component_specs=[dict(case='panel-up',directory='panel-up',comparison_id=1,binary='fixture',
        plan_file='component.json',plan_sha256=sha(H/'component.json'),copies=copies,function_symbols=symbols)],
    operation_contract=operation,loaded_images=images,local_inputs=local,
    staged_sha256={n:sha(R/f) for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,context_cutoff_fitted=False,
        timing_scope='Same-process complete HC up/mix consumers; optional deferred injection preserved. Separate resident and preparation-plus-consumer graph events. Three banks,8warm graph replays/arm,32calls/event,2warmup+6balanced pairs/cell;6cells. Not model PP/TG or cold-cache evidence.'),
    hypothesis='Only immutable original-F16 HC-up weight panel addresses change; native BM256/BN128/BK1 and ordered F32 chains/normalization/Q8 publication remain. No speed prediction; full arrays,independent FP64,graph bindings and complete loaded images precede timing interpretation.',
    build_proof_sha256=sha(PREP/'qualifier-receipt.json'),prior_CPU_static_preparation_sha256=sha(receipt))
runner=(OLD/'window-runner.py').read_text();stage=function(runner,'stage_bundle')
begin=stage.index('    if set(expected) != ');end=stage.index(':\n',begin)
stage=stage[:begin]+'    if set(expected) != '+repr(set(local))+stage[end:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr({'fixture':b['build_info']})+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope');node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets))
expected={key:p[key] for key in ast.literal_eval(node.value)}
begin=scope.index('    expected=');end=scope.index('\n',begin)
scope=scope[:begin]+'    expected='+repr(expected)+scope[end:];runner=replace(runner,'validate_scope',scope)
runner=replace(runner,'main',function(runner,'main').replace('review-hc-down-buffer-window.py','review-hc-up-panel-window.py'))
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(old['label'],LABEL))
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r497-hc-down-reuse-component'","OLD=H.parent/'r626-hc-down-buffer-component'")
begin=test.index('main=source_function(');end=test.index('assert ast.dump',begin)
test=test[:begin]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace('review-hc-down-buffer-window.py','review-hc-up-panel-window.py')\n"+test[end:]
test=test.replace("target='review-hc-down-buffer-window.py'","target='review-hc-up-panel-window.py'")
(H/'test-method.py').write_text(test)
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r623-ssm-lds-colour-model256k'","P = H.parent / 'r641-attention-wave-model256k'")
freeze=freeze.replace("==148","==147")
freeze=freeze.replace("['qwen-control','qwen-candidate']","['qwen-bench']")
(H/'freeze-plan.py').write_text(freeze)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
    ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
p['source_sha256']=dict(qualified['source_sha256'])
p['source_sha256']['tools/qualification/review-hc-up-panel-window.py']=sha(R/'tools/qualification/review-hc-up-panel-window.py')
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=p['cases'],
    numerical_records=35,timing_cells=6,source_commit=p['source_commit'])),flush=True)
