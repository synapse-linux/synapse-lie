# SPDX-License-Identifier: MIT
"""Freeze-ready origin comparison; unchanged numerical/ownership helper bodies."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r683-output-fixed-component';P=E/'r685-output-complete-tile-model8k'
LABEL='lie-output-origin-20261031-r688'
CASES=['guarded-a','aligned-a','aligned-b','guarded-b']
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(source,name):
 n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
 return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,new):
 old=function(source,name);assert source.count(old)==1;return source.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
b=read(E/'r686-output-origin-preparation/build-result.json');a=read(E/'r682-output-fixed-preparation/ISA-audit.json')
assert b['passed']and not b['GPU_used']
for name in ['launch-window.py','drive-window.py']:(H/name).write_bytes((OLD/name).read_bytes())
case=(OLD/'core-case.py').read_text().replace("index in [0,1,2]and p['cases']==['native-full', 'shape-full', 'native-shape']","index in [0,1,2,3]and p['cases']=="+repr(CASES))
assert case!=(OLD/'core-case.py').read_text();(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R))}
for name in ['review-output-origin-window.py','review-output-fixed.py','review-output-q8-address.py']:local[name]='tools/qualification/'+name
images={role:dict(sha256=a['image']['sha256'],bytes=a['image']['bytes'])for role in['parent','candidate']}
for role in images:
 path=H/('expected-'+role+'.hsaco');path.write_bytes((R/a['image']['path']).read_bytes());local[path.name]=str(path.relative_to(R))
local['fixture']=b['original_fixture']['binary']['path'];local['fixture2']=b['binary']['path']
components=[]
for i,c in enumerate(CASES):
 binary='fixture2'if i in[1,2]else'fixture'
 copies={'fixture':binary,**{name:name for name in['review-output-fixed.py','review-output-q8-address.py']},
  **{'loaded-images/expected-'+role+'.hsaco':'expected-'+role+'.hsaco'for role in images}}
 child=dict(schema='synapse-lie.output-fixed-component.v1',kind='numerical',variant_pair=[0,2],
  function_symbols=b['function_symbols'],performance_assessed=True,model_inference=False,quality_assessed=False,
  normal_default_changed=False,future_grant=False,loaded_images=images,
  staged_sha256={d:sha(R/local[n])for d,n in copies.items()},staged_sizes={d:(R/local[n]).stat().st_size for d,n in copies.items()})
 path=H/('component-'+str(i+1)+'.json');path.write_text(json.dumps(child,sort_keys=True,indent=2)+'\n');local[path.name]=str(path.relative_to(R))
 components.append(dict(case=c,directory=c,comparison_id=i+1,binary=binary,plan_file=path.name,plan_sha256=sha(path),copies=copies,function_symbols=b['function_symbols']))
p=copy.deepcopy(read(OLD/'window-plan.json'));prior=read(P/'window-plan.json')
for key in['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256']:p.pop(key,None)
for key in['boot_id','registry_path','model_path','model_assets','authorization']:p[key]=prior[key]
p.update(schema='synapse-lie.output-origin-window.v1',label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 cases=CASES,case_seconds={c:900 for c in CASES},whole_seconds=4800,per_command_seconds=900,
 component_specs=components,loaded_images=images,build_proof_sha256=sha(E/'r686-output-origin-preparation/build-result.json'),
 prior_CPU_static_preparation_sha256=sha(E/'r682-output-fixed-preparation/ISA-audit.json'),
 operation_contract=dict(comparisons=4,complete_array_pairs=336,private_shape_array_pairs=216,
 native_fallback_array_pairs=120,FP64_witnesses=5376,actual_graphs=12,graph_kernel_nodes=32,actual_graph_arguments=240,
 graph_dependency_edges=20,private_rows=2048,M=2560,K=6144,threads=256,timing_pairs_per_comparison=14,
 warmup_pairs_per_comparison=2,measured_pairs_per_comparison=12,calls_per_event=48,distinct_timing_banks=3,
 prewarm_graph_replays_per_arm=64,prewarm_calls_per_arm=192,equal_idle_ms_per_arm=500),
 comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,pairs=[[0,2]]*4,
 timing_scope='Same native/full-tile operators in original guarded versus payload-aligned allocation views;ABBA allocation cases,balanced kernel pairs. Complete projection only;not model PP/TG.',
 logical_inputs_and_all84_output_sequences_must_be_identical=True,actual_model_alignment_observed=False),
 hypothesis=b['hypothesis'],local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()})
runner=(OLD/'window-runner.py').read_text();stage=function(runner,'stage_bundle');i=stage.index('    if set(expected) != ');j=stage.index(':\n',i)
stage=stage[:i]+'    if set(expected) != '+repr(set(local))+stage[j:];runner=replace(runner,'stage_bundle',stage)
expected_preflight={'fixture':b['original_fixture']['build_info'],'fixture2':b['build_info']}
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr(expected_preflight)+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope');n=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(n.value)};i=scope.index('    expected=');j=scope.index('\n',i);scope=scope[:i]+'    expected='+repr(expected)+scope[j:];runner=replace(runner,'validate_scope',scope)
main=function(runner,'main').replace('review-output-fixed-window.py','review-output-origin-window.py')
assert main.count("for name in ('fixture','fixture2','fixture3'):")==2
main=main.replace("for name in ('fixture','fixture2','fixture3'):","for name in sorted({spec['binary'] for spec in p['component_specs']}):")
runner=replace(runner,'main',main)
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace('lie-output-fixed-20261031-r683',LABEL))
test=(OLD/'test-method.py').read_text().replace('review-output-fixed-window.py','review-output-origin-window.py').replace("['fixture','fixture2','fixture3']","['fixture','fixture2']").replace('for index in [0,1,2]:','for index in [0,1,2,3]:')
test=test.replace("assert ast.dump(ast.parse(main).body[0])==new['main']",
 "main=main.replace(\"for name in ('fixture','fixture2','fixture3'):\",\"for name in sorted({spec['binary'] for spec in p['component_specs']}):\")\nassert ast.dump(ast.parse(main).body[0])==new['main']")
(H/'test-method.py').write_text(test)
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r680-hc-down-packed-component'","P = H.parent / 'r685-output-complete-tile-model8k'").replace("method-corrected-thermal/result.json","method-thermal/result.json")
closed=function(freeze,'closed_predecessor');start=closed.index('    replay=');end=closed.index('    for name,want in strong',start)
closed=closed[:start]+'''    replay=read(P/'independent-exact-CPU-replay.json')
    assert replay['passed'] and replay['saved_review_exactly_reproduced'] and replay['actual_CPU_replay']
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==147
'''+closed[end:]
closed=closed.replace("if name.endswith('/arrays.bin.gz'):continue","if name=='qwen-bench':\n            assert sha(R/prior['local_inputs'][name])==want;continue")
freeze=replace(freeze,'closed_predecessor',closed);(H/'freeze-plan.py').write_text(freeze)
for field,name in[('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
sources=copy.deepcopy(read(OLD/'window-plan.json')['source_sha256'])
for path,digest in b['source_sha256'].items():sources[path]=digest
for name in['review-output-origin-window.py','test-output-origin-review.py']:
 f=R/'tools/qualification'/name;sources[str(f.relative_to(R))]=sha(f)
for path in sources:assert sha(R/path)==sources[path],path
failure=E/'r687-output-origin-component/failure-verification.json'
assert read(failure)['passed']and read(failure)['GPU_commands']==0
p['unadmitted_prior_attempt']=dict(label='lie-output-origin-20261031-r687',plan_sha256=sha(E/'r687-output-origin-component/window-plan.json'),failure_receipt_sha256=sha(failure),registry_unchanged=True,GPU_commands=0)
sources[str(failure.relative_to(R))]=sha(failure)
p['source_sha256']=sources
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=CASES)))
