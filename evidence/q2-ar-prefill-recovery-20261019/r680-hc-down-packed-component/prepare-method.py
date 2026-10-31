# SPDX-License-Identifier: MIT
"""Seal two complete HC comparisons with current-parent immutable objects."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r497-hc-down-reuse-component';P=E/'r677-iq2-header-reuse-model8k'
LABEL='lie-hc-down-packed-20261031-r680'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def function(source,name):
 n=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef)and x.name==name)
 return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,new):
 old=function(source,name);assert source.count(old)==1
 return source.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');a=read(E/'r679-hc-down-packed-preparation/ISA-audit.json')
assert b['passed']and a['passed']and not b['GPU_used']
for k in ('launch-window.py','drive-window.py'):(H/k).write_bytes((OLD/k).read_bytes())
case=(OLD/'core-case.py').read_text().replace("index in [0,1,2]and p['cases']==['selected-reuse','matched-reuse','selected-matched']","index in [0,1]and p['cases']==['native-wide','matched-wide']")
(H/'core-case.py').write_text(case)
local={'core-case.py':str((H/'core-case.py').relative_to(R)),
 'review-hc-down-packed-window.py':'tools/qualification/review-hc-down-packed-window.py',
 'review-hc-down-packed.py':b['independent_reader']['path'],
 'review-hc-down-packed-base.py':b['independent_base_reader']['path']}
images={role:dict(sha256=a['image']['sha256'],bytes=a['image']['bytes'])for role in ('parent','candidate')}
for role in images:
 f=H/('expected-'+role+'.hsaco');f.write_bytes((R/a['image']['path']).read_bytes());local[f.name]=str(f.relative_to(R))
components=[]
for ref,name in enumerate(['native-wide','matched-wide']):
 row=b['binaries'][str(ref)];binary='fixture'if ref==0 else'fixture2';local[binary]=row['binary']['path']
 copies={'fixture':binary,'review-hc-down-packed.py':'review-hc-down-packed.py','review-hc-down-packed-base.py':'review-hc-down-packed-base.py',
   **{'loaded-images/expected-'+role+'.hsaco':'expected-'+role+'.hsaco'for role in images}}
 child=dict(schema='synapse-lie.hc-down-packed-component.v1',cases=['fixture'],
  axis=['native-padded-BK256-vs-packed-wide-BK256','packed-token-reuse-BK256'][ref],variant_pair=[ref,2],
  function_symbols=row['function_symbols'],array_encoding='hc-chain-typed-v1',performance_assessed=True,
  model_inference=False,quality_assessed=False,normal_default_changed=False,future_grant=False,loaded_images=images,
  staged_sha256={d:sha(R/local[s])for d,s in copies.items()},staged_sizes={d:(R/local[s]).stat().st_size for d,s in copies.items()})
 f=H/('component'+str(ref)+'.json');f.write_text(json.dumps(child,sort_keys=True,indent=2)+'\n');local[f.name]=str(f.relative_to(R))
 components.append(dict(case=name,directory=name,comparison_id=ref+1,binary=binary,plan_file=f.name,plan_sha256=sha(f),copies=copies,function_symbols=row['function_symbols']))
p=copy.deepcopy(read(OLD/'window-plan.json'));prior=read(P/'window-plan.json')
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope'):p.pop(key,None)
for key in ('boot_id','registry_path','model_path','model_assets','authorization'):p[key]=prior[key]
p.update(schema='synapse-lie.hc-down-packed-window.v1',label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),cases=['native-wide','matched-wide'],
 case_seconds={'native-wide':900,'matched-wide':900},whole_seconds=2400,per_command_seconds=900,
 leases=[],ports=[],lease_policy='owner-waived-five-fds',cpu_limit_mc=100000,future_grant=False,
 min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
 component_specs=components,operation_contract=dict(comparisons=2,complete_array_pairs=240,explicit_selected_shape_array_pairs=208,
 separately_labelled_native_fallback_pairs=32,FP64_witnesses=432,timed_complete_arrays=336,changed_input_graph_replays=6,
 actual_graphs=6,graph_kernel_nodes=16,explicit_graph_arguments=64,graph_dependency_edges=10,private_rows=2048,M=320,K=10240,threads=256,
 timing_pairs_per_comparison=14,warmup_pairs_per_comparison=2,measured_pairs_per_comparison=12,calls_per_event=48,
 distinct_timing_banks=3,prewarm_graph_replays_per_arm=64,prewarm_calls_per_arm=192,equal_idle_ms_per_arm=500),
 loaded_images=images,local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,pairs=[[0,2],[1,2]],timing_scope='Complete down/SiLU/F32/RN-half,three operand banks,equal500msidle+64conditioning graph replays outside events,48calls per event,2warmup+12balanced pairs;not model PP/TG'),
 hypothesis='Original F16 packed LDS permits64x64/BK256 with40Kstages and81barriers/CTA;native-v-wide checks complete viability,packed32-v-wide isolates token reuse. All global values,K16/F32 chains,scale/SiLU/rounding and both output stores retained. No prediction of speed or physical bandwidth.',
 build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(E/'r679-hc-down-packed-preparation/ISA-audit.json'))
runner=(OLD/'window-runner.py').read_text();stage=function(runner,'stage_bundle');i=stage.index('    if set(expected) != ');j=stage.index(':\n',i)
stage=stage[:i]+'    if set(expected) != '+repr(set(local))+stage[j:];runner=replace(runner,'stage_bundle',stage)
expected_preflight={('fixture'if i==0 else'fixture2'):b['binaries'][str(i)]['build_info']for i in (0,1)}
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr(expected_preflight)+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope');n=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(n.value)};i=scope.index('    expected=');j=scope.index('\n',i);scope=scope[:i]+'    expected='+repr(expected)+scope[j:]
runner=replace(runner,'validate_scope',scope)
main=function(runner,'main').replace("('fixture','fixture2','fixture3')","('fixture','fixture2')").replace('review-hc-down-reuse-window.py','review-hc-down-packed-window.py')
runner=replace(runner,'main',main);(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r485-q8-local-owner-component'","OLD=H.parent/'r497-hc-down-reuse-component'")
i=test.index('main=source_function(');j=test.index('assert ast.dump',i)
test=test[:i]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace(\"('fixture','fixture2','fixture3')\",\"('fixture','fixture2')\").replace('review-hc-down-reuse-window.py','review-hc-down-packed-window.py')\n"+test[j:]
test=test.replace("['fixture','fixture2','fixture3']","['fixture','fixture2']").replace("target='review-hc-down-reuse-window.py'","target='review-hc-down-packed-window.py'").replace('for index in [0,1,2]:','for index in [0,1]:')
(H/'test-method.py').write_text(test)
freeze=(E/'r626-hc-down-buffer-component/freeze-plan.py').read_text().replace('r623-ssm-lds-colour-model256k','r677-iq2-header-reuse-model8k')
freeze=freeze.replace("read(P/'replay-thermal/result.json')","read(P/'exact-replay-thermal/result.json')").replace('==148','==147').replace("name in ['qwen-control','qwen-candidate']","name=='qwen-bench'")
(H/'freeze-plan.py').write_text(freeze)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
sources={}
for pat in ('*hc-down-packed*','capture-loaded-main.cpp','capture-loaded-hip-code.hpp','hc-down-chain-gpu.cpp','review-hc-down-chain.py','hc-down-graph-inspect.hpp','hc-down-fixed-surface-graph.h'):
 for f in (R/'tools/qualification').glob(pat):
  if f.is_file():sources[str(f.relative_to(R))]=sha(f)
for n in ['hc_down_f16.hip','hc_down_fixed_surface.hip','hc_down_f16_body.inc','f16_math.hpp','scalar.hpp']:
 f=R/'kernels/hip/qwen_flash'/n;sources[str(f.relative_to(R))]=sha(f)
for n in ['include/lie/qwen_hc.h','src/models/qwen_hc.c','src/models/qwen_hc_state.c','src/models/qwen_token_ops.c','tools/qualification/hc_down_packed/CMakeLists.txt','tools/qualification/hc_down_packed_component/CMakeLists.txt']:sources[n]=sha(R/n)
p['source_sha256']=sources
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=p['cases'],predecessor_pending=prior['label'])))
