# SPDX-License-Identifier: MIT
"""Seal native/full, shape/full and native/shape complete output comparisons."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r497-hc-down-reuse-component';P=E/'r680-hc-down-packed-component'
LABEL='lie-output-fixed-20261031-r683'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def function(source,name):
 n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,new):
 old=function(source,name);assert source.count(old)==1
 return source.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');a=read(E/'r682-output-fixed-preparation/ISA-audit.json')
assert b['passed'] and a['passed'] and not b['GPU_used']
for name in ('launch-window.py','drive-window.py'):(H/name).write_bytes((OLD/name).read_bytes())
cases=['native-full','shape-full','native-shape']
case=(OLD/'core-case.py').read_text().replace("p['cases']==['selected-reuse','matched-reuse','selected-matched']","p['cases']=="+repr(cases))
(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R))}
for name in ['review-output-fixed-window.py','review-output-fixed.py','review-output-q8-address.py']:local[name]='tools/qualification/'+name
images={role:dict(sha256=a['image']['sha256'],bytes=a['image']['bytes']) for role in ('parent','candidate')}
for role in images:
 path=H/('expected-'+role+'.hsaco');path.write_bytes((R/a['image']['path']).read_bytes());local[path.name]=str(path.relative_to(R))
components=[]
for i,pair in enumerate(([0,2],[1,2],[0,1])):
 binary=['fixture','fixture2','fixture3'][i];row=b['binaries'][str(i)];local[binary]=row['binary']['path']
 copies={'fixture':binary,**{name:name for name in ['review-output-fixed.py','review-output-q8-address.py']},
  **{'loaded-images/expected-'+role+'.hsaco':'expected-'+role+'.hsaco' for role in images}}
 child=dict(schema='synapse-lie.output-fixed-component.v1',kind='numerical',variant_pair=pair,
  function_symbols=row['function_symbols'],performance_assessed=True,model_inference=False,quality_assessed=False,
  normal_default_changed=False,future_grant=False,loaded_images=images,
  staged_sha256={d:sha(R/local[n]) for d,n in copies.items()},staged_sizes={d:(R/local[n]).stat().st_size for d,n in copies.items()})
 path=H/('component-'+str(i+1)+'.json');path.write_text(json.dumps(child,sort_keys=True,indent=2)+'\n');local[path.name]=str(path.relative_to(R))
 components.append(dict(case=cases[i],directory=cases[i],comparison_id=i+1,binary=binary,plan_file=path.name,plan_sha256=sha(path),copies=copies,function_symbols=row['function_symbols']))
p=copy.deepcopy(read(OLD/'window-plan.json'));prior=read(P/'window-plan.json')
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope'):p.pop(key,None)
for key in ('boot_id','registry_path','model_path','model_assets','authorization'):p[key]=prior[key]
p.update(schema='synapse-lie.output-fixed-window.v1',label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 cases=cases,case_seconds={c:900 for c in cases},whole_seconds=4800,per_command_seconds=900,
 leases=[],ports=[],lease_policy='owner-waived-five-fds',cpu_limit_mc=100000,future_grant=False,
 min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
 component_specs=components,operation_contract=dict(comparisons=3,complete_array_pairs=252,private_shape_array_pairs=162,
 native_fallback_array_pairs=90,FP64_witnesses=4032,actual_graphs=9,graph_kernel_nodes=24,actual_graph_arguments=144,
 graph_dependency_edges=15,private_rows=2048,M=2560,K=6144,threads=256,timing_pairs_per_comparison=14,
 warmup_pairs_per_comparison=2,measured_pairs_per_comparison=12,calls_per_event=48,distinct_timing_banks=3,
 prewarm_graph_replays_per_arm=64,prewarm_calls_per_arm=192,equal_idle_ms_per_arm=500),loaded_images=images,
 local_inputs=local,staged_sha256={n:sha(R/f) for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,pairs=[[0,2],[1,2],[0,1]],
 timing_scope='Complete Q8_0 reconstruction/F16 operands/F32 output;three banks,equal500msidle+64conditioning replays outside events;48calls/event;not model PP/TG'),
 hypothesis='Exact2048/M2560/K6144 shape and full-tile proof remove generic predicates/frame;existing named B lookahead stays in registers at unchanged48KiBLDS. No payload,packing,K16-order,precision,grid or barrier change. Native/shape separates fixed-shape constants;shape/full tests complete-tile proof/register staging. No speed or physical bandwidth prediction.',
 build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(E/'r682-output-fixed-preparation/ISA-audit.json'))
runner=(OLD/'window-runner.py').read_text();stage=function(runner,'stage_bundle');i=stage.index('    if set(expected) != ');j=stage.index(':\n',i)
stage=stage[:i]+'    if set(expected) != '+repr(set(local))+stage[j:];runner=replace(runner,'stage_bundle',stage)
expected_preflight={['fixture','fixture2','fixture3'][i]:b['binaries'][str(i)]['build_info'] for i in range(3)}
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr(expected_preflight)+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope');n=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k] for k in ast.literal_eval(n.value)};i=scope.index('    expected=');j=scope.index('\n',i);scope=scope[:i]+'    expected='+repr(expected)+scope[j:]
runner=replace(runner,'validate_scope',scope)
main=function(runner,'main').replace('review-hc-down-reuse-window.py','review-output-fixed-window.py');runner=replace(runner,'main',main)
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((P/'external-check.py').read_text().replace(prior['label'],LABEL))
test=(P/'test-method.py').read_text()
i=test.index('main=source_function(');j=test.index('\nassert ast.dump',i)
test=test[:i]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace('review-hc-down-reuse-window.py','review-output-fixed-window.py')"+test[j:]
test=test.replace('review-hc-down-packed-window.py','review-output-fixed-window.py').replace("['fixture','fixture2']","['fixture','fixture2','fixture3']").replace('for index in [0,1]:','for index in [0,1,2]:')
(H/'test-method.py').write_text(test)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
sources={}
for pat in ('*output-fixed*','output-q8-address-gpu.cpp','output-q8-address-graph.h','output-q8-address.h','plain-output-gpu.cpp','capture-loaded-main.cpp','capture-loaded-hip-code.hpp','review-output-q8-address.py'):
 for f in (R/'tools/qualification').glob(pat):
  if f.is_file():sources[str(f.relative_to(R))]=sha(f)
for name in ['f16_projection_body.inc','attention_fixed_surface.hip','f16_projection.hip','f16_math.hpp','scalar.hpp']:
 f=R/'kernels/hip/qwen_flash'/name;sources[str(f.relative_to(R))]=sha(f)
for name in ['include/lie/qwen_f16_projection.h','include/lie/qwen_output_q8_address.h','src/models/qwen_f16_projection.c','tools/qualification/output_fixed/CMakeLists.txt','tools/qualification/output_fixed_component/CMakeLists.txt','tools/qualification/output_fixed_component/symbols.h.in']:sources[name]=sha(R/name)
p['source_sha256']=sources
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=cases,predecessor_pending=prior['label'])))
