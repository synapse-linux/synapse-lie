# SPDX-License-Identifier: MIT
"""Prepare one scalar-panel component scope, retaining the qualified keeper."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
R=H.parents[2]
O=H.parent/'r551-q2-weight-panel-component'
P=H.parent/'r559-q2-panel-short-model256k'
Q=H.parent/'r562-q2-panel-native-qualifier'
read=lambda p:json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def replace(source,name,text):
    old=function(source,name);assert source.count(old)==1
    return source.replace(old,text.rstrip()+'\n')


def put(name,text):
    if (H/name).exists():
        assert (H/name).read_text()==text,name
        return
    with (H/name).open('x') as f:f.write(text)


receipt=read(R/'docs/development/validation/qwen-q2-panel-native-qualifier-2026-10-29.json')
assert receipt['passed'] and not receipt['GPU_used']
for name,digest in receipt['source_sha256'].items():assert sha(R/name)==digest,name
build=read(Q/'build-result.json');assert sha(R/build['fixture']['path'])==build['fixture']['sha256']
old=read(O/'window-plan.json');prior=read(P/'window-plan.json')
label='lie-q2-panel-native-20261029-r563'
for name in ('core-case.py','launch-window.py','drive-window.py','replay.py'):
    put(name,(O/name).read_text())
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],label))
local={'fixture':build['fixture']['path'],'core-case.py':str((H/'core-case.py').relative_to(R))}
for name in ('review-q2-panel-native.py','review-q2-weight-panel.py','review-q2-code-reuse.py',
             'q2-array-oracle.py','review-attention-mask-union-run.py'):
    local[name]='tools/qualification/'+name
images={}
native=read(H.parent/'r561-q2-panel-native-decode/ISA-proof.json')
pack=read(H.parent/'r549-q2-weight-panel-preparation/ISA-proof.json')
symbols={}
for role,key in [('parent','CONTROL'),('candidate','CANDIDATE'),('carry','PACK')]:
    image=build['images'][key]
    local['expected-'+role+'.hsaco']=image['path']
    symbols['pack' if role=='carry' else role]=pack['rows']['pack']['symbol'] if role=='carry' else native['entries']['control' if role=='parent' else 'candidate']['metadata']['.name']
    images[role]=dict(sha256=image['sha256'],bytes=image['bytes'])
contract=dict(operator='q2-native-panel',target='gfx1151',m=2560,logical_k=640,physical_k=768,
    graph_grid=[640,1,2],actual_arguments=dict(parent=14,candidate=14,pack=2),
    images=images,fixture_binary_sha256=build['fixture']['sha256'])
plan={k:prior[k] for k in ('boot_id','registry_path','model_path','model_assets','authorization')}
plan['raw_array_collection']=old['raw_array_collection']
plan.update(schema='synapse-lie.q2-panel-native.v1',label=label,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    leases=[],lease_policy='owner-waived-five-fds',future_grant=False,cpu_limit_mc=100000,
    whole_seconds=2400,per_command_seconds=900,min_memory_available_kib=8*1024**2,
    runtime_min_memory_available_kib=4*1024**2,min_disk_free_bytes=8*1024**3,
    ports=[],cases=['fixture'],case_seconds=dict(fixture=900),fixture_argv=['./fixture','--qualify','arrays.bin.gz'],
    operation_contract=receipt['planned_GPU'],numerical_contract=contract,
    comparison_contract=dict(route='two complete48-bank captured consumer chains',warmup_pairs=2,
        measured_pairs=12,repeats=4,calls_per_sample=192,conditioning_graphs=2,
        minimum_gain_threshold=None,discard_slow_samples=False,mirror_bytes=330301440,
        pack_and_upload_in_consumer_timing=False,model_throughput_assessed=False),
    loaded_images=images,image_role_purpose=build['image_role_purpose'],graph_symbols=symbols,
    expected_image_sha256={k:v['sha256'] for k,v in images.items()},
    array_archive_uncompressed_bytes=receipt['planned_GPU']['raw_array_uncompressed_bytes'],
    local_inputs=local,staged_sha256={n:sha(R/p) for n,p in local.items()},
    staged_sizes={n:(R/p).stat().st_size for n,p in local.items()},installed_files=[],fixed_environment={},
    CPU_review_requires=['numpy'],model_inference=False,quality_assessed=False,performance_assessed=False,
    operator_performance_planned=True,production_default_changed=False,MTP_optimization_paused=True,
    source_sha256=receipt['source_sha256'],build_proof_sha256=sha(Q/'build-result.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-q2-panel-native-qualifier-2026-10-29.json'),
    hypothesis='Original scalar Q2/Q8 Rows4 body and arithmetic;only raw weight fields load from the existing lossless panel. Full physical768 output/graph refresh and matched native/panel consumer timing;no model/default/memory-saving claim.')
runner=(O/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');start=stage.index('    if set(expected) != ');end=stage.index(':\n',start)
stage=stage[:start]+'    if set(expected) != '+repr(set(local))+stage[end:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info):\n    if info != '+repr(build['masked_preflight'])+':\n        raise RuntimeError("fixture identity differs")')
scope_node=next(n for n in ast.parse(function(runner,'validate_scope')).body[0].body
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets))
expected={k:plan[k] for k in ast.literal_eval(scope_node.value)}
scope=function(runner,'validate_scope');a=scope.index('    expected=');z=scope.index('\n',a)
runner=replace(runner,'validate_scope',scope[:a]+'    expected='+repr(expected)+scope[z:])
runner=replace(runner,'main',function(runner,'main').replace('review-q2-weight-panel.py','review-q2-panel-native.py'))
put('window-runner.py',runner)
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r548-hc-native-chain-component'","P = H.parent / 'r559-q2-panel-short-model256k'")
fn=function(freeze,'closed_predecessor')
a=fn.index('        replay = read(');z=fn.index("    assert plan['predecessor_pending']",a)
fn=fn[:a]+'''        replay = read(P / 'independent-exact-CPU-replay.json')
        assert replay['passed'] and replay['saved_review_exactly_reproduced'] and replay['actual_CPU_replay']
        assert replay['strong_sha256'] == verified['strong_sha256']
        assert replay['plan_sha256'] == sha(P / 'window-plan.json')
        assert replay['artifact_hashes_verified'] == verified['artifact_hashes_verified'] == 148
'''+fn[z:]
freeze=replace(freeze,'closed_predecessor',fn);put('freeze-plan.py',freeze)
tests=(O/'test-method.py').read_text().replace("OLD = H.parent/'r548-hc-native-chain-component'","OLD = H.parent/'r551-q2-weight-panel-component'")
tests=tests.replace(".replace('review-q2-weight-panel.py','review-hc-native-chain.py')",".replace('review-q2-panel-native.py','review-q2-weight-panel.py')")
tests=tests.replace("{'parent':12,'candidate':12,'pack':1}","{'parent':14,'candidate':14,'pack':1}")
tests=tests.replace("('candidate-old-grid','graph_grid',[20,658,1])","('candidate-old-grid','graph_grid',[640,1,3])")
tests=tests.replace("for omitted in ['review-q2-weight-panel.py','review-q2-code-reuse.py','q2-array-oracle.py']:","for omitted in ['review-q2-panel-native.py','expected-carry.hsaco','core-case.py']:")
tests=tests.replace("('timing_repeats',64),('timing_conditioning_calls',0)","('banks',24),('stored_k',640)")
put('test-method.py',tests);put('test-freeze.py',(O/'test-freeze.py').read_text())
collector=(O/'collect.py').read_text().replace('review-q2-weight-panel.py','review-q2-panel-native.py')
a=collector.index("assert saved['full_array_pairs']");z=collector.index("for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name",a)
collector=collector[:a]+'''assert saved['full_array_pairs']==729 and saved['FP64_witnesses']==4560
assert saved['timed_full_array_pairs']==672 and saved['source_patches']==3
assert saved['full_loaded_storage_exact'] and saved['complete_loaded_images']==3
assert saved['nodes']==99 and saved['actual_arguments']==1374
assert len(saved['timing']['samples'])==14
'''+collector[z:]
collector=collector.replace("['arrays.bin.gz','cold-arrays.bin.gz','packed-weights.bin.gz']","['arrays.bin.gz']")
put('collect.py',collector)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py')]:plan[key]=sha(H/name)
put('method-draft.json',json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,staged_files=len(local),SSH_used=False,GPU_started=False)))
